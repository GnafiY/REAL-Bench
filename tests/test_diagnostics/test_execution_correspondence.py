"""Actual object links refine tied matching without new grading preferences."""

from copy import deepcopy

import pytest

from realbench.diagnostics.execution.matching import match_operations

CREATE = "CalendarApp__add_calendar_event"
DELETE = "CalendarApp__delete_calendar_event"


def case(target="B"):
    reference = [
        {"id": "first", "tool": CREATE, "args": {"title": "Meeting"}, "stage": 0},
        {"id": "second", "tool": CREATE, "args": {"title": "Meeting"}, "stage": 1},
        {"id": "remove", "tool": DELETE, "args": {"event_id": "{{first}}"}, "stage": 2},
    ]
    actual = [
        {
            "id": "add-A",
            "tool": CREATE,
            "args": {"title": "Meeting"},
            "return_value": "A",
            "succeeded": True,
            "time": 1,
            "stage": 0,
        },
        {
            "id": "add-B",
            "tool": CREATE,
            "args": {"title": "Meeting"},
            "return_value": "B",
            "succeeded": True,
            "time": 2,
            "stage": 2,
        },
        {
            "id": "remove-B",
            "tool": DELETE,
            "args": {"event_id": target},
            "return_value": "deleted",
            "succeeded": True,
            "time": 3,
            "stage": 2,
        },
    ]
    return reference, actual


def test_consumer_id_disambiguates_equal_producers_across_stages():
    refs, actual = case()
    original = deepcopy((refs, actual))
    result = match_operations(refs, actual)
    assert result["alternatives"] == {0: [1], 1: [0], 2: [2]}
    assert result["checks"][2][0]["passed"] is True
    assert result["correspondence"]["original_objective_preserved"]
    assert result["correspondence"]["stage_is_eligibility_constraint"] is False
    proof = next(r for r in result["correspondence"]["evidence"] if r["applied"])
    assert proof["producer_reference"] == "first"
    assert proof["object_id"] == "B"
    assert proof["retained_candidates"] == ["add-B"]
    assert (refs, actual) == original


def test_object_identity_cannot_turn_wrong_call_order_into_a_pass():
    refs, actual = case()
    actual[2]["time"] = 0
    result = match_operations(refs, actual)
    assert result["alternatives"][0] == [1]
    assert result["checks"][2][0]["passed"] is False
    assert result["checks"][2][0]["reason"] == "reference_prerequisite_not_earlier"


@pytest.mark.parametrize("issue", ["missing", "failed", "duplicate", "wrong_target"])
def test_unproven_identity_retains_ambiguous_producer_candidates(issue):
    refs, actual = case()
    if issue == "missing":
        actual[1]["return_value"] = None
    elif issue == "failed":
        actual[1]["succeeded"] = False
    elif issue == "duplicate":
        actual[0]["return_value"] = "B"
    else:
        actual[2]["args"]["event_id"] = "unknown"
    result = match_operations(refs, actual)
    assert result["alternatives"][0] == [0, 1]


def test_missing_receipt_candidate_cannot_be_assumed_not_to_produce_the_object():
    refs, actual = case()
    actual[0]["return_value"] = None
    result = match_operations(refs, actual)
    assert result["alternatives"][0] == [0, 1]


def test_producer_id_disambiguates_equal_consumer_parameter_scores():
    refs, actual = case()
    refs = [refs[0], refs[2]]
    actual = [
        actual[1],
        actual[2],
        actual[2] | {"id": "wrong", "args": {"event_id": "wrong"}},
    ]
    result = match_operations(refs, actual)
    assert result["alternatives"] == {0: [0], 1: [1]}
    assert result["checks"][1][0]["passed"] is True


def test_contradictory_consumers_do_not_choose_one_producer_arbitrarily():
    refs, actual = case()
    refs.append(
        {
            "id": "forward",
            "tool": "EmailClientApp__forward_email",
            "args": {"email_id": "{{first}}"},
        }
    )
    actual.append(
        {
            "id": "forward-A",
            "tool": "EmailClientApp__forward_email",
            "args": {"email_id": "A"},
            "succeeded": True,
            "return_value": "forwarded",
            "time": 4,
        }
    )
    result = match_operations(refs, actual)
    assert result["alternatives"][0] == [0, 1]
    assert any(r.get("applied") is False for r in result["correspondence"]["evidence"])


def test_global_one_to_one_assignment_survives_conflicting_identity_hints():
    refs, actual = case()
    refs.append(
        {
            "id": "also-remove",
            "tool": "ContactsApp__delete_contact",
            "args": {"contact_id": "{{second}}"},
        }
    )
    actual.append(
        {
            "id": "remove-again",
            "tool": "ContactsApp__delete_contact",
            "args": {"contact_id": "B"},
            "succeeded": True,
            "time": 4,
        }
    )
    result = match_operations(refs, actual)
    assert result["alternatives"][0] == result["alternatives"][1] == [0, 1]
    assert len(set(result["pairs"].values())) == len(result["pairs"])
    assert any(
        r.get("reason") == "object_evidence_conflicts_with_original_optimum"
        for r in result["correspondence"]["evidence"]
    )


def test_stage_labels_and_outcome_states_do_not_change_a_pairing():
    refs, actual = case()
    expected = match_operations(refs, actual)
    for call in actual:
        call.update(stage=999, before={"good": False}, after={"good": True})
    for ref in refs:
        ref["stage"] = -1
    result = match_operations(refs, actual)
    assert result == expected


def test_plain_equal_calls_without_object_evidence_remain_ambiguous():
    refs, actual = case()
    result = match_operations(refs[:2], actual[:2])
    assert result["alternatives"] == {0: [0, 1], 1: [0, 1]}
    assert result["correspondence"]["evidence"] == []


def test_object_hint_outside_best_parameter_assignment_is_reported_not_forced():
    refs, actual = case()
    refs.pop(1)
    actual[1]["args"]["title"] = "A different appointment"
    original = match_operations(refs, actual)
    assert original["alternatives"][0] == [0]
    assert original["checks"][1][0]["passed"] is False
    assert any(
        row.get("reason") == "object_evidence_outside_original_optimum"
        and row["applied"] is False
        for row in original["correspondence"]["evidence"]
    )
