"""Focused offline checks for retired calls and task-equal summaries."""

import pytest

from realbench.data_model.scenario import ScenarioSpec
from realbench.data_model.semantic_communication import CommunicateScoring
from realbench.data_model.simulation import SimulationRun
from realbench.data_model.tasks import (
    EvaluationCriteria,
    RewardType,
    Task,
    UserScenario,
)
from realbench.diagnostics.suite import summarize
from realbench.evaluator.evaluator import EvaluationType, evaluate_simulation
from realbench.orchestrator.modes import CommunicationMode


@pytest.mark.parametrize("mode", list(CommunicationMode))
@pytest.mark.parametrize("selection", [EvaluationType.ALL, EvaluationType.ENV])
def test_gaia2_scores_environment_with_legacy_task_criteria(
    monkeypatch, mode, selection
):
    from types import SimpleNamespace

    import realbench.evaluator.evaluator as module

    task = Task(
        id="t",
        user_scenario=UserScenario(instructions="do"),
        scenario=ScenarioSpec(
            start_time=1000,
            source_id="t",
            source_sha256="0" * 64,
            snapshot="1" * 64,
            category="execution",
            events=[],
        ),
        evaluation_criteria=EvaluationCriteria(
            reward_basis=[
                RewardType.ENV_ASSERTION,
                RewardType.COMMUNICATE,
                RewardType.ACTION,
                RewardType.NL_ASSERTION,
            ],
            nl_assertions=["Do not score this historical constraint"],
        ),
    )
    original = task.model_dump()
    simulation = SimulationRun(
        id="s",
        task_id="t",
        start_time="a",
        end_time="b",
        duration=1,
        termination_reason="user_stop",
        messages=[],
        ticks=[],
        environment_trace=[],
    )

    calls = []

    def run_env_assertion(assertion, *, raise_assertion_error):
        assert not raise_assertion_error
        calls.append(assertion)
        return True

    environment = SimpleNamespace(
        close=lambda: None, run_env_assertion=run_env_assertion, tools=None
    )
    monkeypatch.setattr(
        module.registry, "get_env_constructor", lambda _: lambda **kw: environment
    )
    monkeypatch.setattr(module, "replay_environment", lambda *args, **kwargs: None)
    result = evaluate_simulation(
        simulation,
        task,
        selection,
        False,
        "gaia2",
        mode,
        communicate_scoring=CommunicateScoring(),
    )
    assert result.reward == 1
    assert result.reward_breakdown == {RewardType.ENV_ASSERTION: 1}
    assert result.reward_basis == [RewardType.ENV_ASSERTION]
    assert result.communicate_checks is None
    assert simulation.info["evaluation_log"]["effective_reward_basis"] == [
        "ENV_ASSERTION"
    ]
    assert task.model_dump() == original
    assert len(calls) == 1
    assert calls[0].func_name == "assert_scenario_goal"
    assert calls[0].arguments == {"source_id": "t"}


def test_task_means_ignore_trial_count_and_keep_datasets_separate():
    def row(task, value, dataset="main"):
        return {
            "task_id": task,
            "task_set_name": dataset,
            "summary": {
                "measures": {
                    "intent": {
                        "method": "bidirectional_text",
                        "status": "complete",
                        "precision": value,
                        "recall": value,
                        "f1": value,
                    },
                }
            },
        }

    rows = [row("a", 1)] * 9 + [row("b", 0)]
    report = summarize(rows)
    assert report["metrics"]["intent"] == {"macro_f1": 0.5}
    assert "interaction" not in report["metrics"]
    assert report["evaluation_log"]["metric_details"]["intent"] == {
        "precision": 0.5,
        "recall": 0.5,
    }
    assert report["evaluation_log"]["total_trials"] == 10
    assert "coverage" not in report["metrics"]["intent"]
    assert "micro" not in report["metrics"]["intent"]
    rows.append(row("a", 0, "hidden"))
    assert summarize(rows)["metrics"]["intent"]["macro_f1"] == pytest.approx(1 / 3)


def test_user_turns_average_only_successful_trials_with_counts():
    def trial(task_id, score, turns=None, *, diagnostic_only=False):
        counts = {} if turns is None else {"formal_turns": turns}
        return {
            "task_id": task_id,
            "env_assertion": score,
            "summary": {
                "measures": {
                    "voice": {
                        "diagnostic_only": diagnostic_only,
                        "evaluation_log": {"counts": counts},
                    }
                }
            },
        }

    missing = trial("a", 1)
    failed = trial("b", 0, 100)
    report = summarize(
        [
            trial("a", 1, 0),
            trial("a", 1, 4),
            trial("b", 1, 8),
            failed,
            missing,
            trial("b", 1, 100, diagnostic_only=True),
        ]
    )
    assert report["metrics"]["outcome"]["mean_user_turns_on_success"] == 5
    assert report["evaluation_log"]["user_turns"] == {
        "successful_trials": 5,
        "successful_trials_with_turn_count": 3,
    }
    assert (
        summarize([missing, failed])["metrics"]["outcome"]["mean_user_turns_on_success"]
        is None
    )


def test_backend_result_summary_reads_old_fields_without_overriding_new_zero():
    def row(identifier, result):
        return {"task_id": identifier, "persistent_tasks": {"grading": result}}

    report = summarize(
        [
            row("new", {"completion_score": 0.0, "reward": 1.0}),
            row("old", {"reward": 1.0}),
        ]
    )
    result = report["metrics"]["persistent_task"]
    assert result["completion_score"] == 0.5
    assert "state_result_reward" not in result
    # A present but unscored new field must not revive an old score either.
    result = summarize(
        [
            row(
                "null",
                {
                    "completion_score": None,
                    "reward": 1.0,
                },
            )
        ]
    )["metrics"]["persistent_task"]
    assert result["completion_score"] is None
