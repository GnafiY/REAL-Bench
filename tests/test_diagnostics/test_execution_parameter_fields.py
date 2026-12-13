"""Parameter accuracy consumes field evidence without changing call matching."""

from copy import deepcopy

import pytest

from realbench.diagnostics.execution import VERSION
from realbench.diagnostics.execution.checks import compare_args
from realbench.diagnostics.execution.matching import match_operations
from realbench.diagnostics.execution.parameter_f1 import parameter_f1_score
from realbench.diagnostics.execution.scoring import (
    PARAMETER_POLICY_VERSION,
    aggregate,
    call_em_score,
    dimension,
    parameter_score,
)
from realbench.diagnostics.suite import summarize


def evidence():
    ref = {
        "id": "reference",
        "tool": "EmailClientApp__send_email",
        "args": {
            "recipients": ["a@example.test"],
            "cc": [],
            "attachment_paths": [],
            "subject": "Meeting",
            "content": "Come Tuesday",
        },
    }
    call = {
        **ref,
        "id": "actual",
        "args": {**ref["args"], "subject": "Planning", "content": "Join on Tuesday"},
    }
    matching = match_operations([ref], [call])
    group = next(
        check
        for check in matching["checks"][0]
        if check["parameter"] == "$semantic_group"
    )
    group.update(passed=False, reason="native_are_semantic_group")
    return ref, call, matching, group


@pytest.mark.parametrize(
    "reason", ["native_are_semantic_group", "native_bound_semantic_group"]
)
def test_partial_fields_refine_accuracy_without_mutating_other_scores(reason):
    ref, call, matching, group = evidence()
    group.update(
        reason=reason,
        field_judgments={
            "subject": {"correct": True, "reason": "Equivalent subject."},
            "content": {"correct": False, "reason": "Wrong day."},
        },
    )
    before = deepcopy((ref, call, matching))
    em_before = call_em_score([ref], [call], matching)
    f1_before = parameter_f1_score([ref], [call], matching)
    result = parameter_score([ref], [call], matching)
    assert result["score"] == pytest.approx(4 / 5)
    assert result["coverage"] == 1
    assert result["reference_check_count"] == 5
    assert result["policy"] == PARAMETER_POLICY_VERSION
    assert result["denominator"] == "all_reference_parameter_fields"
    units = {unit["parameter"]: unit for unit in result["units"]}
    assert "$semantic_group" not in units
    assert units["subject"]["passed"] is True
    assert units["content"]["passed"] is False
    assert units["subject"]["source_passed"] is False
    assert units["content"]["field_judgment"]["reason"] == "Wrong day."
    assert (ref, call, matching) == before
    assert call_em_score([ref], [call], matching) == em_before
    assert parameter_f1_score([ref], [call], matching) == f1_before
    assert em_before["score"] == 0
    total = aggregate(
        {
            "tools": dimension([{"passed": True}]),
            "parameters": result,
            "order": dimension([{"passed": True}]),
            "effects": dimension([{"passed": True}]),
        }
    )
    assert total["effective_weights"]["parameters"] == 0.35
    assert total["score"] == pytest.approx(93)


@pytest.mark.parametrize("judgment", [None, {"correct": None}, {"correct": "true"}])
def test_unavailable_field_keeps_weight_and_bounds(judgment):
    ref, call, matching, group = evidence()
    group["field_judgments"] = {"subject": {"correct": True}}
    if judgment is not None:
        group["field_judgments"]["content"] = judgment
    result = parameter_score([ref], [call], matching)
    assert result["score"] is None
    assert result["lower"] == pytest.approx(4 / 5)
    assert result["upper"] == 1
    assert result["coverage"] == pytest.approx(4 / 5)


@pytest.mark.parametrize("overall", [True, False, None])
def test_joint_verdict_is_not_copied_to_each_field(overall):
    ref, call, matching, group = evidence()
    group["passed"] = overall
    result = parameter_score([ref], [call], matching)
    assert result["reference_check_count"] == 5
    assert result["lower"] == pytest.approx(3 / 5)
    assert result["upper"] == 1
    assert result["coverage"] == pytest.approx(3 / 5)


def test_exact_soft_fields_still_pass_without_a_judge():
    ref, _, _, _ = evidence()
    call = {**ref, "id": "actual"}
    matching = match_operations([ref], [call])
    result = parameter_score([ref], [call], matching)
    assert result["reference_check_count"] == 5
    assert result["score"] == 1


def test_missing_operation_counts_each_semantic_field_as_failed():
    ref, _, _, _ = evidence()
    result = parameter_score([ref], [], match_operations([ref], []))
    assert result["score"] == 0
    assert result["coverage"] == 1
    assert result["reference_check_count"] == 5
    assert result["unmatched_operation_count"] == 1


def test_missing_text_overrides_candidate_field_claim():
    ref, call, matching, group = evidence()
    call["args"]["content"] = None
    group["actual"]["content"] = None
    group["field_judgments"] = {
        "subject": {"correct": True},
        "content": {"correct": True},
    }
    result = parameter_score([ref], [call], matching)
    content = next(u for u in result["units"] if u["parameter"] == "content")
    assert content["passed"] is False
    assert content["reason"] == "required_text_parameter_missing"


def test_ambiguous_pair_cannot_reuse_one_candidates_field_judgments():
    ref, call, _, _ = evidence()
    refs = [ref, {**ref, "id": "reference2"}]
    calls = [call, {**call, "id": "actual2"}]
    matching = match_operations(refs, calls)
    for checks in matching["checks"].values():
        group = next(c for c in checks if c["parameter"] == "$semantic_group")
        group.update(
            passed=True,
            reason="native_are_semantic_group",
            field_judgments={
                "subject": {"correct": True},
                "content": {"correct": True},
            },
        )
    assert matching["alternatives"][0] == [0, 1]
    result = parameter_score(refs, calls, matching)
    assert result["score"] is None
    assert result["coverage"] == pytest.approx(3 / 5)
    assert all(
        unit["passed"] is None and "field_judgment" not in unit
        for unit in result["units"]
        if unit.get("source_parameter") == "$semantic_group"
    )


@pytest.mark.parametrize(
    "verdicts,score,lower,upper",
    [
        ([True, True], 1, 1, 1),
        ([False, False], 0.8, 0.8, 0.8),
        ([True, False], None, 0.8, 1),
        ([True, None], None, 0.8, 1),
    ],
)
def test_candidate_field_consensus_uses_only_existing_evidence(
    verdicts, score, lower, upper
):
    ref, call, _, _ = evidence()
    calls = [call, {**call, "id": "actual2"}]
    matching = match_operations([ref], calls)
    cached = {}
    for choice, verdict in enumerate(verdicts):
        checks = compare_args(ref["tool"], calls[choice]["args"], ref["args"])
        checks[-1].update(
            passed=False,
            reason="native_are_semantic_group",
            field_judgments={
                "subject": {"correct": True},
                "content": {"correct": verdict},
            },
        )
        cached[0, choice] = checks
    before = deepcopy((matching, cached))
    result = parameter_score([ref], calls, matching, candidate_checks=cached)
    assert result["score"] == score
    assert result["lower"] == lower
    assert result["upper"] == upper
    assert (matching, cached) == before
    content = next(u for u in result["units"] if u["parameter"] == "content")
    assert [vote["passed"] for vote in content["candidates"]] == verdicts


def test_hard_fields_keep_existing_check_results():
    ref, call, _, _ = evidence()
    call["args"] = {**ref["args"], "recipients": ["wrong@example.test"]}
    matching = match_operations([ref], [call])
    result = parameter_score([ref], [call], matching)
    original = compare_args(ref["tool"], call["args"], ref["args"])
    hard = {r["parameter"]: r for r in original if "fields" not in r}
    for unit in result["units"]:
        if unit["parameter"] in hard:
            for key, value in hard[unit["parameter"]].items():
                assert unit[key] == value
    assert result["score"] == pytest.approx(4 / 5)


def test_old_and_new_parameter_policies_are_not_pooled():
    ref, call, matching, _ = evidence()
    parameters = parameter_score([ref], [call], matching)
    old = deepcopy(parameters)
    old.pop("policy")

    def row(version, params):
        return {
            "task_id": "task_0321",
            "summary": {
                "measures": {
                    "execution": {
                        "version": version,
                        "dimensions": {"parameters": params},
                        "total": {"score": None, "lower": 60, "upper": 100},
                    }
                }
            },
        }

    result = summarize(
        [row("realbench-real-execution/1", old), row(VERSION, parameters)]
    )
    profiles = result["evaluation_log"]["execution_profiles"]
    assert len(profiles) == 2
    assert {p["parameters"].get("policy") for p in profiles.values()} == {
        None,
        PARAMETER_POLICY_VERSION,
    }
