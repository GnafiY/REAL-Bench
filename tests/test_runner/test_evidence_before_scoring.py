"""Persistence precedes every grader; individual grader failures preserve facts."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from threading import Event
from types import SimpleNamespace

import pytest

from realbench.data_model.diagnostics import DiagnosticEvidence
from realbench.data_model.message import AssistantMessage, ToolCall, ToolMessage
from realbench.data_model.simulation import RewardInfo, SimulationRun
from realbench.data_model.tasks import Task, UserScenario
from realbench.environment.environment import Environment
from realbench.runner.simulation import run_simulation


def prepared():
    simulation = SimulationRun(
        id="s",
        task_id="t",
        start_time="start",
        end_time="end",
        duration=1,
        termination_reason="user_stop",
        info={
            "active_metrics": {"metrics": {"persistent_task": {"status": "completed"}}},
            "scenario_mechanisms": {
                "mechanisms": {"interaction_variant": {"status": "completed"}}
            },
        },
    )
    orchestrator = SimpleNamespace(
        call_context=None,
        task=Task(id="t", user_scenario=UserScenario(instructions="work")),
        run=lambda: simulation,
        agent=SimpleNamespace(),
        user=SimpleNamespace(),
        environment=SimpleNamespace(
            get_policy=lambda: "policy", get_domain_name=lambda: "gaia2"
        ),
    )
    return orchestrator


@pytest.mark.parametrize(
    "failure", [None, "main", "active", "variant", "collection", "diagnostics"]
)
def test_saved_trajectory_and_evidence_precede_independent_graders(
    tmp_path, monkeypatch, failure
):
    events = []
    raw = tmp_path / "trajectory.json"

    class Recorder:
        def __init__(self, *args):
            pass

        def close(self):
            pass

    def save(simulation):
        events.append("save")
        assert simulation.trial == 2
        assert simulation.evaluation_status == "pending"
        assert "scores" not in simulation.info["active_metrics"]
        assert "scores" not in simulation.info["scenario_mechanisms"]
        raw.write_text(simulation.model_dump_json())

    def collect(orchestrator, simulation, recorder, directory):
        assert raw.exists()
        events.append("collection")
        if failure == "collection":
            raise ValueError("missing media")
        directory.mkdir(parents=True)
        evidence = DiagnosticEvidence(simulation_id="s", task_id="t", domain="gaia2")
        (directory / "evidence.json").write_text(evidence.model_dump_json())
        return evidence

    def grade(name):
        def evaluate(*args, **kwargs):
            assert raw.exists()
            if failure != "collection":
                assert (tmp_path / "diagnostics/evidence/evidence.json").exists()
            events.append(name)
            if failure == name:
                raise RuntimeError(name)
            return (
                RewardInfo(reward=1)
                if name == "main"
                else {"status": "measured", "completion_score": 1}
            )

        return evaluate

    def diagnostics(*args, **kwargs):
        events.append("diagnostics")
        assert raw.exists()
        if failure == "diagnostics":
            raise ValueError("judge failure")
        assert kwargs["precomputed"]["persistent_task"] is not None
        return {}

    monkeypatch.setattr("realbench.diagnostics.collect.EvidenceRecorder", Recorder)
    monkeypatch.setattr("realbench.diagnostics.collect.finalize_evidence", collect)
    monkeypatch.setattr("realbench.diagnostics.suite.evaluate_evidence", diagnostics)
    monkeypatch.setattr(
        "realbench.runner.simulation.evaluate_simulation", grade("main")
    )
    monkeypatch.setattr(
        "realbench.metrics.active.persistent_task.evaluator.score_persistent_task",
        grade("active"),
    )
    monkeypatch.setattr(
        "realbench.metrics.active.persistent_task.variant_evaluator.score_interaction_variant",
        grade("variant"),
    )
    result = run_simulation(
        prepared(),
        on_trajectory_ready=save,
        trial=2,
        diagnostics_dir=tmp_path / "diagnostics",
        metrics_config={"measures": [], "auto_score": True},
    )
    assert events[:5] == ["save", "collection", "main", "active", "variant"]
    assert ("diagnostics" in events) == (failure != "collection")
    saved = json.loads(raw.read_text())
    assert saved["evaluation_status"] == "pending"
    assert "scores" not in saved["info"]["active_metrics"]
    assert result.termination_reason.value == "user_stop"
    assert result.evaluation_status == ("failed" if failure == "main" else "completed")
    for name, field, metric in [
        ("active", "active_metrics", "persistent_task"),
        ("variant", "scenario_mechanisms", "interaction_variant"),
    ]:
        score = result.info[field]["scores"][metric]
        assert score["status"] == ("grader_error" if failure == name else "measured")
        assert score["completion_score"] == (None if failure == name else 1)
    if failure == "collection":
        assert result.diagnostics_ref["status"] == "collection_error"


def test_save_failure_never_starts_a_grader(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A grader cannot precede successful persistence")

    monkeypatch.setattr("realbench.runner.simulation.evaluate_simulation", forbidden)
    monkeypatch.setattr(
        "realbench.metrics.active.persistent_task.evaluator.score_persistent_task",
        forbidden,
    )
    monkeypatch.setattr(
        "realbench.metrics.active.persistent_task.variant_evaluator.score_interaction_variant",
        forbidden,
    )

    def save(_):
        raise OSError("disk failure")

    with pytest.raises(OSError, match="disk failure"):
        run_simulation(prepared(), on_trajectory_ready=save)


@pytest.mark.parametrize("concurrency", [1, 3])
@pytest.mark.parametrize("state_status", [None, "complete", "partial"])
@pytest.mark.parametrize("mode", ["event", "window_graph"])
def test_state_drain_overlaps_outcomes_and_independent_metrics(
    monkeypatch, tmp_path, concurrency, state_status, mode
):
    """Final evidence is fixed; only state waits, and persistent is graded once."""
    from realbench.diagnostics.intent.io import write_json
    from realbench.diagnostics.state.capture import CAPTURE_VERSION
    from realbench.diagnostics.state.projector import PROJECTOR_VERSION
    from realbench.diagnostics.state.semantic import INTERPRETATION_PROTOCOL_VERSION
    from realbench.diagnostics.state.window_graph import (
        GRAPH_METRIC_VERSION,
        GRAPH_VERSION,
    )

    projector_version, protocol_version, metric_version = {
        "event": (PROJECTOR_VERSION, INTERPRETATION_PROTOCOL_VERSION, None),
        "window_graph": (GRAPH_VERSION, GRAPH_VERSION, GRAPH_METRIC_VERSION),
    }[mode]

    sealed, release, independent, outcomes = (Event() for _ in range(4))
    context = ContextVar("test_grading_context")
    calls = []

    class Recorder:
        def __init__(self, *args):
            pass

    class Worker:
        def __init__(self, task, recorder, config, directory, *args, **kwargs):
            self.directory = directory

        def start(self):
            pass

        def close_and_drain(self):
            assert sealed.is_set()
            assert context.get() == "preserved"
            assert release.wait(3)
            if state_status is not None:
                write_json(
                    self.directory / "status.json",
                    {"status": state_status, "capture_version": CAPTURE_VERSION},
                )
                write_json(
                    self.directory / "state_interaction.json",
                    {
                        "status": state_status,
                        "projector_version": projector_version,
                        "interpretation_protocol_version": protocol_version,
                        "version": metric_version,
                        "initial_graph_key": None,
                    },
                )

    evidence = DiagnosticEvidence(simulation_id="s", task_id="t", domain="gaia2")
    before = evidence.model_dump(mode="json")

    def collect(*args):
        sealed.set()
        return evidence

    def formal(**kwargs):
        assert sealed.is_set() and not release.is_set()
        assert context.get() == "preserved"
        return RewardInfo(reward=1)

    def persistent(*args):
        calls.append("persistent")
        outcomes.set()
        return {"status": "measured", "completion_score": 1}

    def voice(received, directory):
        assert sealed.is_set() and not release.is_set()
        assert received.model_dump(mode="json") == before
        independent.set()
        return {"status": "measured"}

    def offline_state(*args, **kwargs):
        pytest.fail("An online State run must not start offline scoring")

    monkeypatch.setattr("realbench.diagnostics.collect.EvidenceRecorder", Recorder)
    monkeypatch.setattr("realbench.diagnostics.collect.finalize_evidence", collect)
    monkeypatch.setattr("realbench.diagnostics.state.sidecar.StateShadowWorker", Worker)
    monkeypatch.setattr(
        "realbench.diagnostics.state.window_worker.WindowGraphWorker", Worker
    )
    monkeypatch.setattr(
        "realbench.diagnostics.state.window_graph.tool_definitions", lambda _: {}
    )
    monkeypatch.setattr("realbench.runner.simulation.evaluate_simulation", formal)
    monkeypatch.setattr(
        "realbench.metrics.active.persistent_task.evaluator.score_persistent_task",
        persistent,
    )
    monkeypatch.setattr("realbench.diagnostics.voice.evaluate_voice", voice)
    monkeypatch.setattr(
        "realbench.diagnostics.state.metrics.evaluate_state_interaction", offline_state
    )
    orchestrator = prepared()
    orchestrator.environment.tools = SimpleNamespace(tools={})
    orchestrator.run().info.pop("scenario_mechanisms")

    def run():
        context.set("preserved")
        return run_simulation(
            orchestrator,
            diagnostics_dir=tmp_path / "diagnostics",
            metrics_config={
                "measures": ["state_interaction", "persistent_task", "voice"],
                "state_management": mode,
                "state_sidecar": "online_full",
                "metric_concurrency": concurrency,
            },
        )

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run)
        try:
            assert independent.wait(3), "Independent metrics were blocked by state"
            assert outcomes.wait(3), "Formal grading was blocked by state"
            assert not future.done()
        finally:
            release.set()
        result = future.result(timeout=3)

    assert result.reward_info.reward == 1
    assert result.evaluation_status == "completed"
    scores = result.diagnostics_ref["summary"]["measures"]
    assert scores["voice"]["status"] == "measured"
    assert scores["persistent_task"]["completion_score"] == 1
    assert calls.count("persistent") == 1
    assert evidence.model_dump(mode="json") == before
    assert scores["state_interaction"]["source"] == "online_full_sidecar"
    assert scores["state_interaction"]["status"] == (state_status or "unavailable")


def test_groundedness_uses_sealed_evidence_with_legacy_online_setting(
    monkeypatch, tmp_path
):
    orchestrator = prepared()
    simulation = orchestrator.run()
    simulation.info.pop("active_metrics")
    simulation.info.pop("scenario_mechanisms")
    orchestrator.environment.tools = SimpleNamespace(tools={})
    from realbench.diagnostics.intent.io import write_json
    from realbench.diagnostics.suite import summarize

    def seal(*args):
        directory = args[-1]
        evidence = DiagnosticEvidence(simulation_id="s", task_id="t", domain="gaia2")
        write_json(directory / "evidence.json", evidence.model_dump(mode="json"))
        return evidence

    def grade(task, evidence, output, **kwargs):
        assert (tmp_path / "diagnostics" / "evidence" / "evidence.json").is_file()
        assert kwargs["management"] == "grounding"
        return {
            "status": "partial",
            "grounding": {"consistent_rate": 1, "coverage": 0.5},
        }

    monkeypatch.setattr("realbench.diagnostics.collect.finalize_evidence", seal)
    monkeypatch.setattr(
        "realbench.diagnostics.state.metrics.evaluate_state_interaction", grade
    )
    monkeypatch.setattr(
        "realbench.runner.simulation.evaluate_simulation",
        lambda **kwargs: RewardInfo(reward=1),
    )
    result = run_simulation(
        orchestrator,
        diagnostics_dir=tmp_path / "diagnostics",
        metrics_config={
            "measures": ["state_interaction"],
            "state_management": "grounding",
            "state_sidecar": "online_full",
        },
    )
    summary = summarize([result.diagnostics_ref])
    assert summary["metrics"]["state_interaction"]["grounding"] == {
        "consistent_rate": 1,
        "coverage": 0.5,
    }
    assert "coverage" not in summary["metrics"]["execution"]
    assert not (tmp_path / "diagnostics" / "state_grounding").exists()


def test_online_state_exceeds_other_metrics_budget_without_exhaustion(
    monkeypatch, tmp_path
):
    """State processes every event without consuming the other metrics' budget."""
    from realbench.diagnostics.state.models import Interpretation

    state_processed = Event()
    state_budgets = []
    independent_budgets = []

    orchestrator = prepared()
    simulation = orchestrator.run()
    simulation.info.pop("scenario_mechanisms")
    simulation.messages = []
    orchestrator.environment.tools = SimpleNamespace(tools={})

    def run():
        for sequence in range(3):
            orchestrator.environment.diagnostic_recorder.message_event(
                "user_turn", "user", "Please continue", ["agent"], f"user:{sequence}"
            )
        assert state_processed.wait(3)
        return simulation

    def interpret(self, event, visible):
        self.model.budget.take()
        state_budgets.append(self.model.budget)
        if event.sequence == 2:
            state_processed.set()
        return Interpretation()

    async def intent(evidence, config, directory, budget):
        budget.take()
        independent_budgets.append(budget)
        return {"status": "complete"}

    def conciseness(evidence, config, directory, output, budget):
        budget.take()
        independent_budgets.append(budget)
        return {"status": "measured"}

    orchestrator.run = run
    monkeypatch.setattr(
        "realbench.diagnostics.state.semantic.SemanticInterpreter.interpret", interpret
    )
    monkeypatch.setattr("realbench.diagnostics.intent.call.evaluate_call", intent)
    monkeypatch.setattr(
        "realbench.diagnostics.conciseness.evaluator.evaluate_feedback", conciseness
    )
    monkeypatch.setattr(
        "realbench.runner.simulation.evaluate_simulation",
        lambda **kwargs: RewardInfo(reward=1),
    )
    monkeypatch.setattr(
        "realbench.metrics.active.persistent_task.evaluator.score_persistent_task",
        lambda *args: {"status": "measured", "completion_score": 1},
    )
    result = run_simulation(
        orchestrator,
        diagnostics_dir=tmp_path / "diagnostics",
        metrics_config={
            "measures": ["state_interaction", "intent", "conciseness"],
            "state_management": "event",
            "state_sidecar": "online_full",
            "state_sidecar_stability_seconds": 0,
            "max_requests": 2,
        },
    )
    summary = result.diagnostics_ref["summary"]
    assert summary["measures"]["intent"]["status"] == "complete"
    assert summary["measures"]["conciseness"]["status"] == "measured"
    assert summary["measures"]["state_interaction"]["status"] == "complete"
    assert summary["measures"]["state_interaction"]["source"] == "online_full_sidecar"
    state_budget = state_budgets[0]
    assert state_budget.maximum is None
    assert state_budget.used == 3 and state_budget.closed
    assert len(independent_budgets) == 2
    assert independent_budgets[0] is independent_budgets[1]
    assert state_budget is not independent_budgets[0]
    assert summary["requests_this_run"] == independent_budgets[0].used == 2


@pytest.mark.parametrize("mode", ["event", "window_graph"])
def test_state_worker_failure_does_not_interrupt_tool_results(
    monkeypatch, tmp_path, mode
):
    orchestrator = prepared()
    simulation = orchestrator.run()
    simulation.info = {}
    environment = orchestrator.environment
    environment.tools = SimpleNamespace(tools={})
    environment.get_tools = lambda: []
    environment._get_response = lambda call: ToolMessage(
        id=call.id, requestor=call.requestor, role="tool", content="42"
    )
    worker_failed = Event()

    def fail(*args, **kwargs):
        worker_failed.set()
        raise RuntimeError("State failure")

    target = (
        "sidecar.StateShadowWorker.submit"
        if mode == "event"
        else "window_graph.WindowGraphProjector.process"
    )
    monkeypatch.setattr(f"realbench.diagnostics.state.{target}", fail)
    monkeypatch.setattr(
        "realbench.runner.simulation.evaluate_simulation",
        lambda **kwargs: RewardInfo(reward=1),
    )

    def run():
        recorder = environment.diagnostic_recorder
        recorder.message_event("agent_turn", "agent", "Let me check.", ["agent"])
        assert worker_failed.wait(3)
        call = ToolCall(id="lookup", name="Contacts__find", arguments={})
        result = Environment.get_response(environment, call)
        assert result.content == "42"
        recorder.message_event("agent_turn", "agent", "It is 42.", ["agent"])
        simulation.messages = [
            AssistantMessage(role="assistant", content="Let me check."),
            AssistantMessage(role="assistant", tool_calls=[call]),
            result,
            AssistantMessage(role="assistant", content="It is 42."),
        ]
        return simulation

    orchestrator.run = run
    result = run_simulation(
        orchestrator,
        diagnostics_dir=tmp_path,
        metrics_config={
            "measures": ["state_interaction"],
            "state_management": mode,
            "state_sidecar": "online_full",
            "state_sidecar_stability_seconds": 0,
        },
    )

    assert result.evaluation_status == "completed"
    assert result.reward_info.reward == 1
    assert "summary" in result.diagnostics_ref, result.diagnostics_ref
    state = result.diagnostics_ref["summary"]["measures"]["state_interaction"]
    assert state["status"] == "partial"
    events = environment.diagnostic_recorder.state_events
    assert [event["kind"] for event in events] == [
        "agent_turn",
        "tool_requested",
        "tool_completed",
        "agent_turn",
    ]
