"""Native field reports refine parameter metrics, leaving the joint verdict intact."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from realbench.diagnostics.execution.checks import compare_args
from realbench.diagnostics.execution.field_judgments import (
    attach_field_judgments,
    save_field_judgments,
)
from realbench.diagnostics.execution.native.constants import SoftCheckerType
from realbench.diagnostics.execution.native.llm_utils import LLMChecker
from realbench.diagnostics.execution.native.prompts import (
    EVENT_CHECKER_PROMPT_TEMPLATES,
)
from realbench.diagnostics.execution.native.soft_judge import SoftToolJudge
from realbench.diagnostics.execution.parameter_f1 import parameter_f1_score
from realbench.diagnostics.execution.scoring import parameter_score
from realbench.diagnostics.execution.semantic import native_compare


class Model:
    def __init__(self, response):
        self.repeat_single = not isinstance(response, list)
        self.responses = list(response) if isinstance(response, list) else [response]
        self.calls = []

    def text_engine(self, messages, **kwargs):
        self.calls.append(deepcopy(messages))
        if "Supplemental per-field input" in messages[-1]["content"]:
            response = (
                self.responses[0] if self.repeat_single else self.responses.pop(0)
            )
            if isinstance(response, Exception):
                raise response
            return response, None
        if "<subtask>" in messages[0]["content"]:
            return "<subtask>Schedule the requested call.</subtask>", None
        return "[[True]]", None


def response(fields, overall="Failure"):
    return (
        "Reasoning: Evaluate the fields independently.\n<field_judgments>\n"
        + json.dumps(fields)
        + f"\n</field_judgments>\n- Evaluation: [[{overall}]]"
    )


def judge(output, *, tool="CalendarApp__add_calendar_event", row=None):
    task = SimpleNamespace(
        scenario=SimpleNamespace(
            start_time=1728950400,
            stages=[SimpleNamespace(stage=1, request="Schedule the requested call.")],
        )
    )
    reference = {"id": "series_s1_calendar", "tool": tool, "stage": 1}
    row = (
        row
        if row is not None
        else {
            "fields": ["title", "description", "location"],
            "expected": {
                "title": "Call",
                "description": "Discuss the trip",
                "location": "A to B",
            },
            "actual": {
                "title": "Planning call",
                "description": "Discuss lunch",
                "location": "Pickup: A — Drop-off: B",
            },
        }
    )
    model = Model(output)
    result = native_compare(task, reference, row, model, {"address": "Home address"})
    return result, row, model


def test_calendar_reports_independent_fields_without_replacing_overall():
    fields = {
        "title": {"correct": True, "reason": "Same type of call."},
        "description": {"correct": False, "reason": "Lunch replaces the trip."},
        "location": {"correct": True, "reason": "Same route with explicit labels."},
    }
    result, row, model = judge(response(fields))
    assert result is False
    assert row["field_judgments"] == fields
    assert row["field_judgment_details"]["status"] == "complete"
    assert len(model.calls) == 2  # Existing subtask extraction and event judge.
    prompt = model.calls[-1]
    assert "independent judgment" in prompt[0]["content"]
    supplemental = json.loads(prompt[-1]["content"].split("(JSON data):\n")[1])
    assert supplemental["fields"] == row["fields"]
    assert supplemental["task"] == "Schedule the requested call."
    assert "actual" not in supplemental  # Existing prompt already has both inputs.
    assert row["field_judgment_details"]["input"]["actual"] == row["actual"]
    assert row["field_judgment_details"]["input"]["expected"] == row["expected"]
    assert (
        row["field_judgment_details"]["input"]["reference_id"] == "series_s1_calendar"
    )
    assert row["field_judgment_details"]["input"]["user_address"] == "Home address"

    ref = {
        "id": "reference",
        "tool": "CalendarApp__add_calendar_event",
        "args": row["expected"],
    }
    call = {**ref, "id": "actual", "args": row["actual"]}
    checks = compare_args(ref["tool"], call["args"], ref["args"])
    checks[-1].update(row, passed=result, reason="native_are_semantic_group")
    measured = parameter_score(
        [ref],
        [call],
        {"pairs": {0: 0}, "alternatives": {0: [0]}, "checks": {0: checks}},
    )
    semantic = {
        u["parameter"]: u["passed"]
        for u in measured["units"]
        if u.get("source_parameter")
    }
    assert semantic == {"title": True, "description": False, "location": True}
    assert len(model.calls) == 2  # Scoring does not make another model request.


def test_field_failure_refines_parameter_f1_without_changing_overall_verdict():
    fields = {
        name: {"correct": False, "reason": "Independent field report."}
        for name in ("title", "description", "location")
    }
    result, row, _ = judge(response(fields, "Success"))
    assert result is True
    ref = {
        "id": "r",
        "tool": "CalendarApp__add_calendar_event",
        "args": row["expected"],
    }
    call = {"id": "a", "tool": ref["tool"], "args": row["actual"]}
    baseline = compare_args(ref["tool"], call["args"], ref["args"])
    baseline[-1].update(passed=True, reason="native_are_semantic_group")
    matching = {
        "pairs": {0: 0},
        "alternatives": {0: [0]},
        "checks": {0: baseline},
        "objective": "test",
    }
    baseline[-1].update(row)
    baseline[-1]["field_judgments"] = fields
    after = parameter_f1_score([ref], [call], matching)
    assert result is True
    assert (
        baseline[-1]["passed"] is True
    )  # The execution semantic verdict is unchanged.
    assert after["status"] == "measured"
    assert after["coverage"] == 1
    assert after["f1"] == 0  # The independent false values feed parameter F1.


def test_field_reason_cannot_override_the_overall_marker():
    fields = {
        name: {"correct": True, "reason": "A quoted [[Success]] is not the verdict."}
        for name in ("title", "description", "location")
    }
    result, row, _ = judge(response(fields, "Failure"))
    assert result is False
    assert row["field_judgments"]["location"]["correct"] is True


@pytest.mark.parametrize(
    "block,issue",
    [
        ("", "missing_or_multiple_field_blocks"),
        ("<field_judgments>{</field_judgments>", "invalid_field_json"),
        (
            '<field_judgments>{"location":{"correct":"false","reason":"x"}}</field_judgments>',
            "invalid_field:location",
        ),
        (
            '<field_judgments>{"location":{"correct":true,"reason":"x"},"location":{"correct":false,"reason":"y"}}</field_judgments>',
            "invalid_field_json",
        ),
        (
            '<field_judgments>{"location":{"correct":1,"reason":"x"}}</field_judgments>',
            "invalid_field:location",
        ),
    ],
)
def test_invalid_supplement_gets_one_format_retry_without_changing_overall(
    block, issue
):
    result, row, model = judge(block + "\n- Evaluation: [[Success]]")
    assert result is True
    details = row["field_judgment_details"]
    assert details["status"] == "partial"
    assert details["checks"][0]["attempts"][0]["issues"]
    assert issue in details["checks"][0]["attempts"][0]["issues"]
    assert len(details["checks"][0]["attempts"]) == 2
    assert details["checks"][0]["attempts"][1]["issues"]
    assert row["field_judgments"]["location"]["correct"] is None
    assert len(model.calls) == 3  # Existing subtask extraction plus 2 judge calls.


def test_one_retry_repairs_a_partial_field_block_and_preserves_valid_fields():
    incomplete = response(
        {"title": {"correct": True, "reason": "The title is correct."}},
        "Failure",
    )
    repaired = response(
        {"description": {"correct": False, "reason": "Description misses a detail."}},
        "Success",  # Ignored: a format retry cannot revise the overall verdict.
    )
    result, row, model = judge([incomplete, repaired])
    assert result is False
    assert row["field_judgments"]["title"]["correct"] is True
    assert row["field_judgments"]["description"]["correct"] is False
    assert row["field_judgments"]["location"]["correct"] is None
    details = row["field_judgment_details"]
    assert details["status"] == "partial"
    check = details["checks"][0]
    assert check["attempts"][0]["requested_fields"] == [
        "title",
        "description",
        "location",
    ]
    assert check["attempts"][1]["requested_fields"] == ["description", "location"]
    assert len(model.calls) == 3  # Subtask extraction plus original and one retry.
    retry_prompt = model.calls[-1][-1]["content"]
    assert '"fields": ["description", "location"]' in retry_prompt
    assert '"retry": 1' in retry_prompt
    assert '"format_only": true' in retry_prompt


def test_one_retry_recovers_complete_fields_and_reasons():
    malformed = response({"location": {"correct": "true", "reason": "bad type"}})
    corrected_fields = {
        name: {"correct": True, "reason": "Valid corrected judgment."}
        for name in ("title", "description", "location")
    }
    corrected = response(corrected_fields, "Failure")
    result, row, model = judge([malformed, corrected])
    assert result is False  # The retry's overall marker is deliberately ignored.
    assert row["field_judgments"] == corrected_fields
    details = row["field_judgment_details"]
    assert details["status"] == "complete"
    assert details["checks"][0]["issues"] == []
    assert set(details["checks"][0]["attempts"][0]["issues"]) == {
        "invalid_field:location",
        "missing_field:title",
        "missing_field:description",
    }
    assert details["checks"][0]["attempts"][1]["issues"] == []
    assert len(model.calls) == 3


def test_one_retry_budget_covers_all_votes_for_a_checker():
    malformed = "- Evaluation: [[Failure]]"
    valid = response({"location": {"correct": True, "reason": "Valid."}}, "Success")
    calls = []

    def engine(messages, **kwargs):
        calls.append(deepcopy(messages))
        if len(calls) <= 2:
            return malformed, None
        return valid, None

    checker = LLMChecker(engine, EVENT_CHECKER_PROMPT_TEMPLATES, num_votes=2)
    context = {"fields": ["location"], "task": "Use the office."}
    recorders = attach_field_judgments(
        SimpleNamespace(llm_checkers={"event_checker": checker}), context
    )
    assert (
        checker(
            {
                "agent_action_call": "location: Office",
                "oracle_action_call": "location: Office",
                "user_address": "",
                "task": "Use the office.",
            }
        )
        is True
    )  # The existing LLMChecker tie rule is preserved.
    row = {}
    save_field_judgments(row, context, recorders)
    assert len(calls) == 3  # Two original votes, at most one format retry total.
    assert row["field_judgments"]["location"]["correct"] is None


def test_missing_field_response_gets_one_retry_and_recovery_preserves_overall():
    result, row, model = judge(
        [
            None,
            response(
                {
                    name: {"correct": True, "reason": "Valid recovery."}
                    for name in ("title", "description", "location")
                },
                "Success",
            ),
        ]
    )
    assert result is None  # Missing original overall verdict stays missing.
    assert row["field_judgments"]["location"]["correct"] is True
    attempts = row["field_judgment_details"]["checks"][0]["attempts"]
    assert attempts[0]["issues"] == ["missing_response"]
    assert attempts[1]["issues"] == []
    assert len(model.calls) == 3  # Subtask extraction, original and one retry.


def test_format_retry_transport_failure_preserves_original_overall_and_field_unknown():
    valid_overall_bad_fields = (
        '<field_judgments>{"location":{"correct":"false","reason":"bad"}}'
        "</field_judgments>\n- Evaluation: [[Failure]]"
    )
    retry_error = TimeoutError("retry-only timeout")
    result, row, _ = judge([valid_overall_bad_fields, retry_error])
    assert result is False
    assert row["field_judgments"]["location"]["correct"] is None
    check = row["field_judgment_details"]["checks"][0]
    assert check["retry_error"] == "TimeoutError"
    assert check["attempts"][1]["issues"] == ["format_retry_error"]
    assert "retry-only timeout" not in json.dumps(check)


def test_valid_false_and_null_judgments_do_not_use_retry_budget():
    fields = {
        "title": {"correct": False, "reason": "The title names another event."},
        "description": {"correct": None, "reason": "The request gives no wording."},
        "location": {
            "correct": True,
            "reason": "The requested video call mode is present.",
        },
    }
    _, row, model = judge(response(fields, "Failure"))
    check = row["field_judgment_details"]["checks"][0]
    assert check["attempts"] == [
        {
            "attempt": 1,
            "requested_fields": ["title", "description", "location"],
            "issues": [],
        }
    ]
    assert len(model.calls) == 2  # Subtask extraction and the single semantic call.


def test_format_retry_transport_error_keeps_original_verdict_and_unknown_fields():
    malformed = response(
        {"location": {"correct": "false", "reason": "Wrong value type."}},
        "Failure",
    )
    transport_error = TimeoutError("format-repair transport timeout")
    result, row, model = judge([malformed, transport_error])
    assert result is False
    assert row["field_judgments"]["location"]["correct"] is None
    check = row["field_judgment_details"]["checks"][0]
    assert check["overall"] is False
    assert check["retry_error"] == "TimeoutError"
    assert check["attempts"][1]["issues"] == ["format_retry_error"]
    assert len(model.calls) == 3  # Subtask, original semantic call, one retry.


def test_partial_fields_and_explicit_unknown_are_preserved():
    fields = {
        "title": {"correct": True, "reason": "Correct title."},
        "location": {"correct": None, "reason": "No address identity evidence."},
        "unrequested": {"correct": True, "reason": "Must not be accepted."},
    }
    result, row, _ = judge(response(fields, "Success"))
    assert result is True
    assert row["field_judgments"]["title"] == fields["title"]
    assert row["field_judgments"]["location"] == fields["location"]
    assert row["field_judgments"]["description"]["correct"] is None
    assert "unrequested" not in row["field_judgments"]
    issues = row["field_judgment_details"]["checks"][0]["issues"]
    assert set(issues) == {"unexpected_field_names", "missing_field:description"}


def test_missing_overall_is_not_inferred_from_fields():
    output = response({"location": {"correct": True, "reason": "Correct."}})
    result, row, _ = judge(output.rsplit("- Evaluation:", 1)[0])
    assert result is None
    assert row["field_judgments"]["location"]["correct"] is True
    assert (
        "missing_overall_verdict"
        in row["field_judgment_details"]["checks"][0]["issues"]
    )


def test_cab_retains_true_false_contract_and_one_request():
    row = {
        "fields": ["start_location", "end_location"],
        "expected": {"start_location": "Home", "end_location": "Library"},
        "actual": {"start_location": "Home address", "end_location": "Library"},
    }
    fields = {
        "start_location": {"correct": True, "reason": "User's recorded address."},
        "end_location": {"correct": True, "reason": "Same library."},
    }
    result, row, model = judge(
        response(fields, "True"), tool="CabApp__order_ride", row=row
    )
    assert result is True and row["field_judgments"] == fields
    assert len(model.calls) == 1


def test_email_supplement_checks_subject_and_body_with_same_native_requests():
    row = {
        "fields": ["subject", "content"],
        "expected": {"subject": "Visit", "content": "Please come on Monday."},
        "actual": {"subject": "Another topic", "content": "Join me on Monday."},
    }
    fields = {
        "subject": {"correct": False, "reason": "Different subject."},
        "content": {"correct": True, "reason": "Includes the invitation and day."},
    }
    result, row, model = judge(
        response(fields, "Success"), tool="EmailClientApp__send_email", row=row
    )
    assert result is True and row["field_judgments"] == fields
    assert len(model.calls) == 3  # Existing signature, tone and body checks.
    assert (
        sum("Additional per-field report" in c[0]["content"] for c in model.calls) == 1
    )


def test_disagreeing_field_votes_remain_unknown_without_changing_native_tie():
    outputs = iter(
        [
            response(
                {"location": {"correct": True, "reason": "Same place."}}, "Success"
            ),
            response(
                {"location": {"correct": False, "reason": "Wrong place."}}, "Failure"
            ),
        ]
    )
    calls = []

    def engine(messages, **kwargs):
        calls.append(messages)
        return next(outputs), None

    checker = LLMChecker(engine, EVENT_CHECKER_PROMPT_TEMPLATES, num_votes=2)
    context = {"fields": ["location"], "task": "Use the office."}
    recorders = attach_field_judgments(
        SimpleNamespace(llm_checkers={"event_checker": checker}), context
    )
    assert (
        checker(
            {
                "agent_action_call": "location: office",
                "oracle_action_call": "location: Office",
                "user_address": "",
                "task": "Use the office.",
            }
        )
        is True
    )  # Existing voting rule accepts a tie.
    row = {}
    save_field_judgments(row, context, recorders)
    assert len(calls) == 2
    assert row["field_judgments"]["location"] == {
        "correct": None,
        "reason": "independent_field_verdict_conflict",
    }


def test_provider_exception_still_propagates():
    failure = TimeoutError("provider deadline")
    with pytest.raises(TimeoutError, match="provider deadline") as caught:
        judge(failure)
    assert caught.value is failure


def test_equal_input_does_not_add_a_judge_call():
    row = {
        "fields": ["location"],
        "expected": {"location": "Office"},
        "actual": {"location": "Office"},
    }
    result, row, model = judge("unused", row=row)
    assert result is True and not model.calls
    assert row["field_judgment_details"]["status"] == "not_run"
    assert row["field_judgments"]["location"]["correct"] is None


def test_unaugmented_native_judge_remains_compatible():
    calls = []

    def engine(messages, **kwargs):
        calls.append(messages)
        return "[[True]]", None

    evaluator = SoftToolJudge(
        SimpleNamespace(
            tool_name="CabApp__order_ride",
            engine=engine,
            arg_to_checker_type={"end_location": "llm_checker"},
            soft_checker_types=[SoftCheckerType.cab_checker],
        )
    )

    def event(value):
        return SimpleNamespace(get_args=lambda: {"end_location": value}, event_time=0)

    assert (
        evaluator.compare(event("The library"), event("Library"), tasks=["Book a cab"])
        is True
    )
    assert len(calls) == 1
    assert "Additional per-field report" not in calls[0][0]["content"]
