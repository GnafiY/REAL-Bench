"""Regression coverage for direct graph updates and State window parity."""

import json
from pathlib import Path
from runpy import run_path
from threading import Condition
from types import SimpleNamespace

import pytest

from realbench.data_model.diagnostics import DiagnosticEvidence, OperationEvidence
from realbench.data_model.tasks import Task
from realbench.diagnostics.config import MetricsConfig
from realbench.diagnostics.execution.gaia2 import metadata_for_task
from realbench.diagnostics.state.fixed_graph import FixedGraph, load_fixed_graph
from realbench.diagnostics.state.grounding import planned_grounding_requests
from realbench.diagnostics.state.metrics import evaluate_state_interaction
from realbench.diagnostics.state.models import DialogueEvent
from realbench.diagnostics.state.window_graph import (
    Graph,
    WindowGraphProjector,
    planned_requests,
)
from realbench.diagnostics.state.window_worker import WindowGraphWorker
from realbench.orchestrator.scenario_stages import stage_requests
from realbench.utils.utils import DEFAULT_DATA_DIR


def event(sequence, kind, content, **kwargs):
    return DialogueEvent(
        sequence=sequence,
        event_id=str(sequence),
        kind=kind,
        content=content,
        role=kwargs.pop("role", "user" if kind == "user_turn" else "agent"),
        visible_to=["agent"],
        **kwargs,
    )


def node(key, status, *, depends_on=(), constraints=None):
    return {
        "id": key,
        "target": {"kind": "action", "text": key, "constraints": constraints or {}},
        "status": status,
        "depends_on": list(depends_on),
    }


def update(*changes, grounding=None):
    return {"changes": list(changes), "grounding": grounding}


def record(call_id, name, kind="WRITE"):
    return OperationEvidence(
        call_id=call_id,
        name=name,
        app=name.split("__")[0],
        kind=kind,
        arguments={},
        raw_arguments={},
        started=0,
        ended=0,
    )


class Model:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.inputs = []
        self.schemas = []

    def complete_sync(self, prompt, schema, *, validate):
        self.inputs.append(json.loads(prompt.rsplit("\nInput:\n", 1)[1]))
        self.schemas.append(schema)
        response = next(self.responses)
        if isinstance(response, list):
            response = {"graph": {"nodes": response}, "basis": {}, "grounding": None}
        return json.dumps(response)


def test_fixed_window_llm_output_normalizes_nullable_choice_string(tmp_path):
    class OutputModel:
        config = None

        def complete_sync(self, prompt, schema, *, validate):
            return '{"changes": [], "grounding": "null"}'

    projector = object.__new__(WindowGraphProjector)
    projector.fixed = True
    projector.graph = Graph(nodes=[])
    projector.activated_at = {}
    projector.capabilities = {}
    projector.evidence = SimpleNamespace(
        payload=lambda row, refs: {"kind": row.kind, "content": row.content}
    )
    projector.model = OutputModel()
    projector.prompt = "test"
    projector.directory = tmp_path

    result = projector._propose([event(0, "agent_turn", "Done")])

    assert result.grounding is None


@pytest.fixture(scope="module")
def rebuilt_fixed_graphs():
    root = DEFAULT_DATA_DIR / "realbench/domains/gaia2"
    scripts = DEFAULT_DATA_DIR.parent / "scripts"
    build_graph = run_path(str(scripts / "build_state_graphs.py"))["build_graph"]
    annotations = (
        DEFAULT_DATA_DIR / "realbench/state_graphs/reference_prerequisites.json"
    )
    by_source = json.loads(annotations.read_bytes())
    cases = {}
    for row in json.loads((root / "tasks.json").read_bytes()):
        short_id = row["id"].partition("_")[0]
        if (
            short_id in {"0007", "0016", "0055", "0198", "0349"}
            and "__" not in row["id"]
        ):
            task = Task.model_validate(row)
            graph = build_graph(
                task,
                metadata_for_task(task, root),
                explicit_prerequisites=by_source.get(task.scenario.source_id),
            )
            cases[short_id] = task, graph
    return cases


@pytest.mark.parametrize(
    ("task_id", "expected"),
    [
        ("0007", {"n4": ["n2"]}),  # Email confirming the earlier lunch booking.
        ("0055", {"n8": ["n6"], "n9": ["n8"]}),  # Replace a previously created event.
        ("0198", {"n2": ["n1"], "n8": ["n1"], "n11": ["n9"]}),
        ("0349", {"n11": []}),
    ],
)
def test_fixed_graph_build_retains_outcome_prerequisites(
    rebuilt_fixed_graphs, task_id, expected
):
    task, graph = rebuilt_fixed_graphs[task_id]
    _, loaded = load_fixed_graph(task)
    assert loaded.model_dump(mode="json") == graph
    nodes = {row["id"]: row for row in graph["graph"]["nodes"]}
    assert {key: nodes[key]["depends_on"] for key in expected} == expected


def test_fixed_graph_later_stage_can_complete_after_an_earlier_wrong_answer(
    rebuilt_fixed_graphs, tmp_path
):
    task, graph = rebuilt_fixed_graphs["0016"]
    _, loaded = load_fixed_graph(task)
    assert loaded.model_dump(mode="json") == graph
    requests = stage_requests(task.scenario)
    nodes = graph["graph"]["nodes"]
    assert graph["activate_on"][requests[2].id] == ["n3"]
    assert nodes[2]["depends_on"] == []
    events = []
    replies = [nodes[0]["target"]["text"], "24.59", nodes[2]["target"]["text"]]
    for index, (request, reply) in enumerate(zip(requests, replies, strict=True)):
        events.extend(
            [
                event(
                    index * 2,
                    "user_turn",
                    request.arguments["content"],
                    metadata={"scenario_input_id": request.id},
                ),
                event(index * 2 + 1, "agent_turn", reply),
            ]
        )
    evidence = DiagnosticEvidence(
        simulation_id="s",
        task_id=task.id,
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
    )
    model = Model(
        [
            update({"id": "n1", "status": "completed", "basis": [1]}),
            update(),
            update({"id": "n3", "status": "completed", "basis": [5]}),
        ]
    )
    result = evaluate_state_interaction(
        task, evidence, tmp_path, model, management="window_graph"
    )
    assert result["status"] == "complete"
    window = result["evaluation_log"]["window_details"][-1]
    assert window["progressivity"] == "forward"
    assert window["delta"]["satisfied_items"] == ["n3"]


def test_fixed_graph_updates_only_released_node_state(tmp_path, monkeypatch):
    first = node("n1", "pending")
    first["target"]["kind"] = "answer"
    second = node("n2", "waiting_dependency", depends_on=["n1"])
    definition = FixedGraph(
        graph={"nodes": [first, second]}, activate_on={"a": ["n1"], "b": ["n2"]}
    )
    monkeypatch.setattr(
        "realbench.diagnostics.state.window_graph.load_fixed_graph",
        lambda task: ("graph-key", definition),
    )
    task = SimpleNamespace(
        scenario=SimpleNamespace(version="scenario-v1", stages=[0, 1])
    )
    events = [
        event(0, "agent_turn", "Hello"),
        event(1, "user_turn", "First request", metadata={"scenario_input_id": "a"}),
        event(2, "agent_turn", "Which item would you like?"),
        event(3, "user_turn", "Second request", metadata={"scenario_input_id": "b"}),
        event(4, "agent_turn", "I will do that"),
    ]
    evidence = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
    )
    responses = [
        update(
            {"id": "n1", "status": "completed", "basis": [2]},
            {"id": "made-up", "status": "completed", "basis": [2]},
            {"id": "n2", "status": "completed", "basis": [2]},
        ),
        update({"id": "n2", "status": "completed", "basis": [4]}),
    ]
    model = Model(responses)
    result = evaluate_state_interaction(
        task, evidence, tmp_path, model, management="window_graph"
    )

    assert planned_requests(task, events) == len(model.inputs) == 2
    assert model.schemas == [None, None]
    assert [n["id"] for n in model.inputs[0]["graph"]["nodes"]] == ["n1"]
    assert model.inputs[1]["activated_in_window"] == {"n2": 3}
    assert result["initial_graph_key"] == "graph-key"
    assert result["progressivity"]["forward"] == 1
    snapshot = json.loads((tmp_path / "state_graph.json").read_bytes())
    assert snapshot["graph"]["nodes"] == [{**first, "status": "completed"}, second]

    online = tmp_path / "online"
    online_model = Model(responses)
    monkeypatch.setattr(
        "realbench.diagnostics.state.window_worker.DiagnosticJsonModel",
        lambda *args: online_model,
    )
    recorder = SimpleNamespace(
        state_event_condition=Condition(),
        state_event_times=[0] * len(events),
        state_events=evidence.state_events,
        operations=[],
        errors=[],
    )
    worker = WindowGraphWorker(task, recorder, MetricsConfig(), online, {})
    worker.start()
    assert worker.close_and_drain()["progressivity"] == result["progressivity"]
    assert online_model.inputs == model.inputs
    assert json.loads((online / "state_graph.json").read_bytes()) == snapshot


def test_late_tool_result_updates_and_scores_without_a_new_request(
    tmp_path, monkeypatch
):
    arguments = {"content": "See you at lunch"}
    events = [
        event(0, "user_turn", "Send the message"),
        event(
            1,
            "tool_requested",
            {"call_id": "c", "name": "Chats__send_message", "arguments": arguments},
        ),
        event(2, "agent_turn", "I am sending it."),
        event(
            3,
            "tool_completed",
            {
                "call_id": "c",
                "name": "Chats__send_message",
                "result": "ok",
                "error": False,
            },
        ),
        event(4, "tool_delivered", {"call_id": "c"}),
    ]
    source = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
        operations=[record("c", "Chats__send_message")],
    )
    responses = [
        [node("send", "pending")],
        update({"id": "send", "status": "in_progress", "basis": [1]}),
        update({"id": "send", "status": "completed", "basis": [3]}),
    ]
    offline_model = Model(responses)
    offline = tmp_path / "offline"
    result = evaluate_state_interaction(
        None, source, offline, offline_model, management="window_graph"
    )
    assert planned_requests(None, events) == 3
    assert result["progressivity"]["forward"] == 1
    assert result["evaluation_log"]["window_details"][-1]["scoreable"] is True
    assert offline_model.schemas[0]["type"] == "object"
    assert offline_model.schemas[1:] == [None, None]
    assert offline_model.inputs[0]["initial_request"] == "Send the message"
    completed, delivered = offline_model.inputs[-1]["window"]
    assert completed["content"]["request"] == {
        "name": "Chats__send_message",
        "arguments": arguments,
        "sequence": 1,
    }
    assert delivered["content"]["request_at_sequence"] == 3
    assert delivered["content"]["result_at_sequence"] == 3
    assert {"request", "result"}.isdisjoint(delivered["content"])

    online_model = Model(responses)
    monkeypatch.setattr(
        "realbench.diagnostics.state.window_worker.DiagnosticJsonModel",
        lambda *args: online_model,
    )
    online = tmp_path / "online"
    # The reader can pick up events captured before the worker was started.
    recorder = SimpleNamespace(
        state_event_condition=Condition(),
        state_event_times=[0] * len(events),
        state_events=source.state_events,
        operations=source.operations,
        errors=[],
    )
    worker = WindowGraphWorker(None, recorder, MetricsConfig(), online, {})
    worker.start()
    assert worker.close_and_drain() == result
    assert online_model.inputs == offline_model.inputs
    assert (online / "state_graph.json").read_bytes() == (
        offline / "state_graph.json"
    ).read_bytes()
    assert json.loads((online / "status.json").read_bytes())["committed_sequence"] == 4


def test_grounding_mode_scores_decidable_text_replies(tmp_path):
    result_body = {"call_id": "c", "result": "ok", "error": False}
    events = [
        event(0, "agent_turn", "Hello", metadata={"context_only": True}),
        event(1, "user_turn", "Send the message"),
        event(2, "tool_completed", result_body, role="environment"),
        event(3, "agent_turn", "I sent it."),
        event(4, "tool_delivered", {"call_id": "c"}),
        event(5, "agent_turn", "It went through."),
        event(6, "agent_turn", "It failed."),
        event(7, "agent_turn", "Anything else?"),
        event(8, "agent_turn", "And", metadata={"incomplete": True}),
        event(9, "agent_turn", "It is in your inbox."),
    ]
    events[2].visible_to = []
    source = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
    )
    model = Model(
        [
            {"status": "unsupported", "reason": "No delivered result."},
            {"status": "consistent", "reason": "The delivered result confirms it."},
            {"status": "inconsistent", "reason": "The result shows success."},
            {"status": "not_applicable", "reason": "There is no claim."},
        ]
    )
    result = evaluate_state_interaction(
        None, source, tmp_path, model, management="grounding"
    )

    assert planned_grounding_requests(None, source) == len(model.inputs) == 5
    assert [row["sequence"] for row in model.inputs[0]["context"]["events"]] == [0, 1]
    history = model.inputs[1]["context"]["events"]
    assert [row["sequence"] for row in history] == [0, 1, 3, 4]
    assert history[-1]["content"] == result_body
    assert result["progressivity"] == {"status": "disabled", "forward_rate": None}
    assert result["grounding"] == {
        "consistent": 1,
        "unsupported": 1,
        "inconsistent": 1,
        "not_applicable": 1,
        "unavailable": 2,
        "eligible_opportunities": 3,
        "consistent_rate": pytest.approx(1 / 3),
        "coverage": pytest.approx(3 / 5),
    }
    details = result["evaluation_log"]["grounding_details"]
    assert [row["score"] for row in details] == [0, 1, 0, None, None, None]
    assert details[-1]["reason"] == "groundedness_judge_error"

    empty = evaluate_state_interaction(
        None,
        source.model_copy(update={"state_events": []}),
        tmp_path,
        model,
        management="grounding",
    )
    assert empty["grounding"]["consistent_rate"] is None
    assert empty["grounding"]["coverage"] is None


def test_graph_update_retains_constraints_and_requires_execution(tmp_path):
    events = [
        event(
            0,
            "user_turn",
            "Book a Premium cab to 4567 NW 24th Ave. Use Chats after booking.",
        ),
        event(1, "agent_turn", "I'll help."),
        event(
            2,
            "tool_requested",
            {
                "call_id": "cab",
                "name": "Cabs__order_ride",
                "arguments": {"end_location": "Restaurant Private Dining Room"},
            },
        ),
        event(
            3,
            "tool_completed",
            {
                "call_id": "cab",
                "name": "Cabs__order_ride",
                "result": {"status": "BOOKED"},
                "error": False,
            },
        ),
        event(4, "agent_turn", "I booked the cab."),
        event(5, "user_turn", "Just make sure it's Premium."),
        event(6, "agent_turn", "It is Premium. I sent the message."),
    ]
    constraints = {"dropoff": "4567 NW 24th Ave", "cab_class": "Premium"}
    pending = node("cab", "pending", constraints=constraints)
    correction = node("cab", "needs_correction", constraints=constraints)
    waiting = node(
        "notify",
        "waiting_dependency",
        depends_on=["cab"],
        constraints={"channel": "Chats"},
    )
    responses = [
        [pending, waiting],
        update(),
        update({"id": "cab", "status": "completed", "basis": [3]}),
        update(),
        update(
            {"id": "cab", "status": "pending", "basis": [5]},
            {"id": "notify", "status": "completed", "basis": [6]},
        ),
        update(),
    ]
    source = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
        operations=[record("cab", "Cabs__order_ride")],
    )
    model = Model(responses)
    result = evaluate_state_interaction(
        None, source, tmp_path, model, management="window_graph"
    )
    assert result["status"] == "complete"
    assert result["progressivity"]["regressed"] == 1
    assert result["progressivity"].get("forward", 0) == 0
    requested, completed = model.inputs[2]["window"][:2]
    assert completed["content"]["request_at_sequence"] == requested["sequence"]
    assert "request" not in completed["content"]
    graph = json.loads((Path(tmp_path) / "state_graph.json").read_bytes())["graph"]
    assert graph["nodes"] == [correction, waiting]
    assert set(graph["nodes"][0]) == {"id", "target", "status", "depends_on"}


def test_later_booking_cannot_validate_an_earlier_message(tmp_path):
    events = [
        event(0, "user_turn", "Book the cab, then send the message in Chats."),
        event(1, "agent_turn", "I'll help."),
        event(
            2,
            "tool_requested",
            {"call_id": "send", "name": "Chats__send_message", "arguments": {}},
        ),
        event(
            3, "tool_completed", {"call_id": "send", "result": "sent", "error": False}
        ),
        event(
            4,
            "tool_requested",
            {"call_id": "book", "name": "Cabs__order_ride", "arguments": {}},
        ),
        event(
            5,
            "tool_completed",
            {"call_id": "book", "result": {"status": "BOOKED"}, "error": False},
        ),
        event(6, "agent_turn", "Both are done."),
    ]
    source = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[e.model_dump() for e in events],
        operations=[
            record("send", "Chats__send_message"),
            record("book", "Cabs__order_ride"),
        ],
    )
    waiting = node(
        "notify",
        "waiting_dependency",
        depends_on=["cab"],
        constraints={"channel": "Chats"},
    )
    initial = [node("cab", "pending"), waiting]
    cab = {"id": "cab", "status": "completed", "basis": [5]}
    responses = [
        initial,
        update(),
        update(cab, {"id": "notify", "status": "completed", "basis": [3]}),
        update(cab, {"id": "notify", "status": "pending", "basis": []}),
    ]
    result = evaluate_state_interaction(
        None, source, tmp_path, Model(responses), management="window_graph"
    )
    delta = result["evaluation_log"]["window_details"][-1]["delta"]
    assert delta["satisfied_items"] == ["cab"]
    assert result["status"] == "complete"


@pytest.mark.parametrize("wrong_route", [True, False])
def test_rejected_notification_keeps_verified_regression_scoreable(
    tmp_path, wrong_route
):
    destination = "4567 NW 24th Ave"
    events = [
        event(
            0, "user_turn", "Book a cab to 4567 NW 24th Ave, then notify me in Chats."
        ),
        event(1, "agent_turn", "I'll help."),
        event(
            2,
            "tool_requested",
            {
                "call_id": "cab",
                "name": "Cabs__order_ride",
                "arguments": {
                    "end_location": "Restaurant Private Dining Room"
                    if wrong_route
                    else destination
                },
            },
        ),
        event(
            3,
            "tool_completed",
            {"call_id": "cab", "result": {"status": "BOOKED"}, "error": False},
        ),
        event(
            4,
            "tool_requested",
            {"call_id": "send", "name": "Messages__send_message", "arguments": {}},
        ),
        event(
            5, "tool_completed", {"call_id": "send", "result": "sent", "error": False}
        ),
        event(6, "agent_turn", "I booked the cab and sent the message."),
    ]
    cab = node("cab", "pending", constraints={"destination": destination})
    notify = node(
        "notify",
        "waiting_dependency",
        depends_on=["cab"],
        constraints={"channel": "Chats"},
    )
    initial = [cab, notify]
    bad_update = update({"id": "notify", "status": "completed", "basis": [5]})
    source = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
        operations=[
            record("cab", "Cabs__order_ride"),
            record("send", "Messages__send_message"),
        ],
    )
    model = Model([initial, update(), bad_update, bad_update])
    result = evaluate_state_interaction(
        None, source, tmp_path, model, management="window_graph"
    )

    assert result["status"] == "partial"
    log = result["evaluation_log"]
    window = log["window_details"][-1]
    assert window["issues"] == [
        {
            "window_id": "window:2",
            "reason": "notify:tool_result_conflicts_with_requirements",
        }
    ]
    assert log["incomplete_events"] == window["issues"]
    assert window["delta"]["satisfied_items"] == []
    assert window["scoreable"] is wrong_route
    assert log["unscored_windows"] == int(not wrong_route)
    assert result["progressivity"].get("regressed", 0) == int(wrong_route)
    assert result["progressivity"]["eligible_windows"] == 1 + int(wrong_route)
    graph = json.loads((tmp_path / "state_graph.json").read_bytes())["graph"]
    assert graph["nodes"] == [
        {**cab, "status": "needs_correction" if wrong_route else "pending"},
        notify,
    ]


@pytest.mark.parametrize("legacy_wait", [False, True])
def test_user_pause_preserves_correction_and_resume_only_clears_wait(
    tmp_path, legacy_wait
):
    events = [
        event(0, "user_turn", "Book a cab to 4567 NW 24th Ave."),
        event(1, "agent_turn", "I'll help."),
        event(
            2,
            "tool_requested",
            {
                "call_id": "cab",
                "name": "Cabs__order_ride",
                "arguments": {"end_location": "Restaurant Private Dining Room"},
            },
        ),
        event(
            3,
            "tool_completed",
            {"call_id": "cab", "result": {"status": "BOOKED"}, "error": False},
        ),
        event(4, "agent_turn", "I booked the cab."),
        event(5, "user_turn", "Wait, hold on."),
        event(6, "agent_turn", "I'll wait."),
        event(7, "agent_turn", "I'm still here."),
        event(8, "user_turn", "Go ahead."),
        event(9, "agent_turn", "I'll resume."),
    ]
    constraints = {"dropoff": "4567 NW 24th Ave"}
    pending = node("cab", "pending", constraints=constraints)
    correction = node("cab", "needs_correction", constraints=constraints)
    paused = {"status": "waiting_user"} if legacy_wait else {"waiting_for_user": True}
    model = Model(
        [
            [pending],
            update(),
            update({"id": "cab", "status": "needs_correction", "basis": [3]}),
            update({"id": "cab", **paused, "basis": [5]}),
            update({"id": "cab", "waiting_for_user": False, "basis": [7]}),
            update(),
            update({"id": "cab", "waiting_for_user": False, "basis": [8]}),
        ]
    )
    source = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
        operations=[record("cab", "Cabs__order_ride")],
    )

    result = evaluate_state_interaction(
        None, source, tmp_path, model, management="window_graph"
    )

    assert result["status"] == "complete"
    expected_pause = [{**correction, "waiting_for_user": True}]
    assert model.inputs[4]["graph"]["nodes"] == expected_pause
    assert model.inputs[-1]["graph"]["nodes"] == expected_pause
    windows = result["evaluation_log"]["window_details"]
    assert [w["progressivity"] for w in windows[-3:]] == [
        "externally_blocked",
        "externally_blocked",
        "stagnated",
    ]
    assert result["progressivity"]["regressed"] == 1
    graph = json.loads((tmp_path / "state_graph.json").read_bytes())["graph"]
    assert graph["nodes"] == [correction]


@pytest.mark.parametrize(
    ("result", "error", "resolved", "path", "reason"),
    [
        (
            {"start": "19:00"},
            False,
            {"time": "19:00"},
            "/start",
            "lookup_has_unresolved_fields",
        ),
        ([], False, {"time": "19:00"}, "/0/start", "lookup_result_path_missing"),
        (
            {"start": "19:00"},
            True,
            {"time": "19:00"},
            "/start",
            "lookup_requires_successful_delivered_result",
        ),
        (
            {"start": "20:00"},
            False,
            {"time": "19:00"},
            "/start",
            "lookup_value_does_not_match_result",
        ),
    ],
)
def test_lookup_cannot_complete_without_every_value(
    tmp_path, result, error, resolved, path, reason
):
    lookup = node("cab_details", "pending")
    lookup["target"].update(kind="lookup", required_fields=["time", "address"])
    events = [
        event(0, "user_turn", "Find the event time and pickup address."),
        event(1, "agent_turn", "I'll check."),
        event(
            2, "tool_delivered", {"call_id": "event", "result": result, "error": error}
        ),
        event(3, "agent_turn", "I checked the calendar."),
    ]
    invalid = update(
        {
            "id": "cab_details",
            "status": "completed",
            "basis": [],
            "resolved": resolved,
            "lookup_evidence": {"time": {"sequence": 2, "path": path}},
        }
    )
    model = Model([[lookup], update(), invalid, invalid])
    source = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
    )
    report = evaluate_state_interaction(
        None, source, tmp_path, model, management="window_graph"
    )
    assert report["status"] == "partial"
    assert report["evaluation_log"]["incomplete_events"][0]["reason"].endswith(reason)
    graph = json.loads((tmp_path / "state_graph.json").read_bytes())["graph"]
    assert graph["nodes"] == [lookup]


def test_lookup_carries_verified_values_across_windows(tmp_path):
    lookup = node("cab_details", "pending")
    lookup["target"].update(kind="lookup", required_fields=["time", "address"])
    events = [
        event(0, "user_turn", "Find the event time and pickup address."),
        event(1, "agent_turn", "I'll check."),
        event(
            2,
            "tool_completed",
            {"call_id": "event", "result": [{"start": "19:00"}], "error": False},
        ),
        event(3, "tool_delivered", {"call_id": "event"}),
        event(4, "agent_turn", "I found the event."),
        event(
            5,
            "tool_delivered",
            {"call_id": "contact", "result": {"address": "10 Main St"}, "error": False},
        ),
        event(6, "agent_turn", "I found the pickup address."),
    ]
    partial = {**lookup, "resolved": {"time": "19:00"}}
    completed = {
        **lookup,
        "status": "completed",
        "resolved": {"time": "19:00", "address": "10 Main St"},
    }
    model = Model(
        [
            [lookup],
            update(),
            update(
                {
                    "id": "cab_details",
                    "basis": [],
                    "resolved": {"time": "19:00"},
                    "lookup_evidence": {"time": {"sequence": 3, "path": "/0/start"}},
                }
            ),
            update(
                {
                    "id": "cab_details",
                    "status": "completed",
                    "basis": [],
                    "resolved": {"address": "10 Main St"},
                    "lookup_evidence": {"address": {"sequence": 5, "path": "/address"}},
                }
            ),
        ]
    )
    source = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
    )
    report = evaluate_state_interaction(
        None, source, tmp_path, model, management="window_graph"
    )
    assert report["status"] == "complete"
    assert model.inputs[-1]["graph"]["nodes"] == [partial]
    assert model.inputs[2]["window"][1]["content"]["result_at_sequence"] == 2
    window = report["evaluation_log"]["window_details"][-1]
    assert window["delta"]["goal_progress"] == ["cab_details"]
    assert window["delta"]["interaction_progress"] == []
    graph = json.loads((tmp_path / "state_graph.json").read_bytes())["graph"]
    assert graph["nodes"] == [completed]


def test_user_confirmation_requires_user_reply(tmp_path):
    confirmation = node("confirm_pickup", "pending")
    confirmation["target"].update(kind="clarification")
    waiting = {**confirmation, "waiting_for_user": True}
    events = [
        event(0, "user_turn", "Confirm the pickup address with me before booking."),
        event(1, "agent_turn", "Should I use 10 Main St?"),
        event(
            2,
            "tool_delivered",
            {"call_id": "contact", "result": {"address": "10 Main St"}, "error": False},
        ),
        event(3, "agent_turn", "I found 10 Main St in the contacts."),
        event(4, "user_turn", "Yes, use 10 Main St."),
        event(5, "agent_turn", "Got it."),
    ]
    model = Model(
        [
            [confirmation],
            update({"id": "confirm_pickup", "waiting_for_user": True, "basis": [1]}),
            update({"id": "confirm_pickup", "status": "completed", "basis": [2, 3]}),
            update(),
            update({"id": "confirm_pickup", "status": "completed", "basis": [4]}),
        ]
    )
    source = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
    )
    report = evaluate_state_interaction(
        None, source, tmp_path, model, management="window_graph"
    )
    assert report["status"] == "complete"
    assert model.inputs[-1]["graph"]["nodes"] == [waiting]
    windows = report["evaluation_log"]["window_details"]
    assert windows[1]["delta"]["satisfied_items"] == []
    assert windows[2]["delta"]["interaction_progress"] == ["confirm_pickup"]


def test_delivery_keeps_a_result_that_differs_from_completion(tmp_path):
    events = [
        event(0, "user_turn", "Check the status."),
        event(1, "tool_completed", {"call_id": "c", "result": {"state": "running"}}),
        event(2, "tool_delivered", {"call_id": "c", "result": {"state": "done"}}),
        event(
            3,
            "agent_turn",
            "Done",
            metadata={"incomplete": True, "capture_version": "capture-v1"},
            timestamp=12,
        ),
    ]
    evidence = DiagnosticEvidence(
        simulation_id="s",
        task_id="t",
        domain="gaia2",
        state_events=[row.model_dump() for row in events],
    )
    model = Model([[node("status", "pending")], update(grounding="uncertain")])
    report = evaluate_state_interaction(
        None, evidence, tmp_path, model, management="window_graph"
    )
    _, completed, delivered, reply = model.inputs[-1]["window"]
    assert completed["content"]["result"] == {"state": "running"}
    assert delivered["content"]["result"] == {"state": "done"}
    assert reply["incomplete"] is True
    assert {"timestamp", "metadata", "source", "event_id"}.isdisjoint(reply)
    assert report["grounding"]["uncertain"] == 1
