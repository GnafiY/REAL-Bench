"""Call-level EM reuses final matching without changing execution weighting."""

from copy import deepcopy
from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console

from realbench.data_model.simulation import SimulationRun
from realbench.diagnostics.execution.checks import canonical_tool, compare_args
from realbench.diagnostics.execution.llm_correspondence import constrain_matching
from realbench.diagnostics.execution.matching import match_operations
from realbench.diagnostics.execution.scoring import call_em_score, dimension
from realbench.diagnostics.suite import summarize
from realbench.utils.display import ConsoleDisplay


def operation(identity, args, tool="Contacts__add_new_contact"):
    return {"id": identity, "tool": canonical_tool(*tool.split("__")), "args": args}


def measured(reference, actual):
    matching = match_operations(reference, actual)
    original = deepcopy((reference, actual, matching))
    result = call_em_score(reference, actual, matching)
    assert (reference, actual, matching) == original
    return result


def test_partial_parameters_make_whole_call_incorrect():
    args = dict(
        first_name="Marie", last_name="Dubois", email="marie@gaia2mail.com", phone="123"
    )
    reference = [operation("r", args)]
    actual = [operation("a", args | {"email": "other@gaia2mail.com"})]
    checks = compare_args(reference[0]["tool"], actual[0]["args"], args)
    assert 0 < dimension(checks)["score"] < 1
    em = measured(reference, actual)
    assert em["score"] == 0
    assert em["failed_count"] == 1


def test_reordered_same_tool_calls_match_by_existing_parameter_evidence():
    reference = [
        operation("r-a", {"apartment_id": "a"}, "RentAFlat__save_apartment"),
        operation("r-b", {"apartment_id": "b"}, "RentAFlat__save_apartment"),
    ]
    actual = [
        operation("a-b", {"apartment_id": "b"}, "RentAFlat__save_apartment"),
        operation("a-a", {"apartment_id": "a"}, "RentAFlat__save_apartment"),
    ]
    em = measured(reference, actual)
    assert em["score"] == 1
    assert [row["actual_id"] for row in em["units"]] == ["a-a", "a-b"]
    missing = measured(reference, actual[:1])
    assert missing["score"] == 0.5
    assert missing["units"][0]["reason"] == "required_operation_not_performed"
    extra = measured(reference, actual + [actual[0] | {"id": "duplicate"}])
    assert extra["score"] == 1
    assert extra["reference_count"] == 2


@pytest.mark.parametrize(
    "checks,choices,expected",
    [
        ([True, True], [0], True),
        ([True, False], [0], False),
        ([True, None], [0], None),
        ([False, None], [0, 1], False),
        ([True, True], [0, 1], True),
        ([True, True], [0, None], None),
        ([], [0], True),  # An actually matched parameterless tool.
    ],
)
def test_unknowns_ambiguity_and_parameterless_calls(checks, choices, expected):
    reference = [operation("r", {}, "Cab__user_cancel_ride")]
    actual = [operation("a", {}, "Cab__user_cancel_ride")] * 2
    matching = {
        "objective": "unchanged",
        "pairs": {0: 0},
        "alternatives": {0: choices},
        "checks": {
            0: [
                {"parameter": str(i), "passed": value, "reason": "existing_check"}
                for i, value in enumerate(checks)
            ]
        },
    }
    result = call_em_score(reference, actual, matching)
    assert result["units"][0]["passed"] is expected
    assert result["unknown_count"] == int(expected is None)


def test_no_reference_is_not_applicable_and_lost_checks_are_not_full_credit():
    empty = measured([], [])
    assert empty["status"] == "not_applicable" and empty["score"] is None
    reference = [operation("r", {}, "Cab__user_cancel_ride")]
    actual = [operation("a", {}, "Cab__user_cancel_ride")]
    matching = {
        "objective": "unchanged",
        "pairs": {0: 0},
        "alternatives": {0: [0]},
        "checks": {},
    }
    assert call_em_score(reference, actual, matching)["score"] is None


def test_call_em_keeps_same_execution_equivalence_for_null_attachments():
    reference = operation(
        "r",
        {
            "email_id": "mail",
            "folder_name": "INBOX",
            "attachment_paths": [],
            "content": "Thanks.",
        },
        "Emails__reply_to_email",
    )
    actual = reference | {
        "id": "a",
        "args": reference["args"] | {"attachment_paths": None},
    }
    assert measured([reference], [actual])["score"] == 1


def test_call_em_reuses_final_correspondence_including_confirmed_omissions():
    reference = [
        operation("r0", {"apartment_id": "a"}, "RentAFlat__save_apartment"),
        operation("r1", {"apartment_id": "a"}, "RentAFlat__save_apartment"),
    ]
    actual = [operation("a0", {"apartment_id": "a"}, "RentAFlat__save_apartment")]
    original = match_operations(reference, actual)
    assert call_em_score(reference, actual, original)["score"] is None
    # The existing LLM reviewer has validated this correspondence. EM must use
    # that final result rather than start another matcher or judge request.
    reply = SimpleNamespace(
        confirmed_matches=[SimpleNamespace(reference_id="R1", actual_id="A0")]
    )
    final = constrain_matching(
        original,
        reply,
        lambda constraints: match_operations(
            reference, actual, constraints=constraints
        ),
    )
    em = call_em_score(reference, actual, final)
    assert em["score"] == 0.5 and em["coverage"] == 1
    assert [unit["passed"] for unit in em["units"]] == [False, True]
    assert em["units"][1]["actual_id"] == "a0"


def test_call_em_accepts_comparator_without_optional_reason_metadata():
    reference = [operation("r", {"apartment_id": "a"}, "RentAFlat__save_apartment")]
    actual = [reference[0] | {"id": "a"}]
    matching = match_operations(
        reference,
        actual,
        comparator=lambda *_: [{"parameter": "apartment_id", "passed": True}],
    )
    assert call_em_score(reference, actual, matching)["score"] == 1


def test_summary_displays_separate_task_equal_em_and_skips_old_invalid_results():
    def row(task_id, score, **extra):
        return {
            "task_id": task_id,
            "summary": {
                "measures": {
                    "execution": {
                        "call_em": dict(
                            score=score,
                            lower=score,
                            upper=score,
                            coverage=1,
                            status="measured",
                        ),
                        **extra,
                    }
                }
            },
        }

    rows = [row("a", 0), row("a", 1), row("b", 1)]
    rows += [row("bad", 0, diagnostic_only=True)]
    rows += [
        {
            "task_id": "old",
            "summary": {"measures": {"execution": {"status": "measured"}}},
        }
    ]
    report = summarize(rows)
    assert report["metrics"]["execution"]["call_em"]["score"] == 0.75
    assert report["metrics"]["execution"]["total"] == {}
    assert (
        report["evaluation_log"]["metric_details"]["execution_call_em"][
            "recorded_trials"
        ]
        == 3
    )
    assert summarize(rows[-1:])["metrics"]["execution"]["call_em"]["score"] is None


def test_console_includes_call_em_interval_without_expanding_details(monkeypatch):
    sim = SimulationRun(
        id="s",
        task_id="t",
        start_time="a",
        end_time="b",
        duration=1,
        termination_reason="user_stop",
        messages=[],
        diagnostics_ref={
            "summary": {
                "measures": {
                    "execution": {
                        "total": {"score": 50},
                        "call_em": {
                            "score": None,
                            "lower": 0.25,
                            "upper": 0.5,
                            "coverage": 0.75,
                        },
                    }
                }
            }
        },
    )
    stream = StringIO()
    monkeypatch.setattr(ConsoleDisplay, "console", Console(file=stream, width=160))
    ConsoleDisplay.display_simulation(sim, show_details=False)
    assert "call EM: 25.0%–50.0% (coverage 75.0%)" in stream.getvalue()
