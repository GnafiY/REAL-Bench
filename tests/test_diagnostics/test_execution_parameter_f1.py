"""Parameter-pair counts reuse execution evidence without adding judge requests."""

from copy import deepcopy
from io import StringIO

import pytest
from rich.console import Console

from realbench.data_model.simulation import SimulationRun
from realbench.diagnostics.execution.checks import canonical_tool, compare_args
from realbench.diagnostics.execution.matching import match_operations
from realbench.diagnostics.execution.parameter_f1 import (
    aggregate_parameter_f1,
    parameter_f1_score,
)
from realbench.diagnostics.suite import summarize
from realbench.utils.display import ConsoleDisplay


def operation(identity, args, tool="Shopping__add_to_cart"):
    return dict(id=identity, tool=canonical_tool(*tool.split("__")), args=args)


def measure(reference, actual, **kwargs):
    matching = match_operations(reference, actual)
    before = deepcopy((reference, actual, matching))
    result = parameter_f1_score(reference, actual, matching, **kwargs)
    assert (reference, actual, matching) == before
    assert result["additional_llm_requests"] == 0
    return result


def test_wrong_missing_and_invalid_extra_parameter_counts():
    ref = operation("r", dict(item_id="a", quantity=2))
    call = operation("a", dict(item_id="a", quantity=3, debug=True))
    schema = {
        (ref["tool"], None): dict(parameters=["item_id", "quantity"], defaults={})
    }
    result = measure([ref], [call], tool_metadata=schema)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 1)
    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall"] == 0.5
    assert result["f1"] == 0.4
    missing = measure([ref], [operation("a", dict(item_id="a"))])
    assert (missing["tp"], missing["fp"], missing["fn"]) == (1, 0, 1)
    assert missing["f1"] == pytest.approx(2 / 3)


def test_missed_and_extra_calls_keep_all_parameter_instances():
    refs = [
        operation("r0", dict(item_id="a", quantity=2)),
        operation("r1", dict(item_id="b", quantity=3)),
    ]
    one = [operation("a0", refs[0]["args"])]
    result = measure(refs, one)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 2)
    assert result["f1"] == pytest.approx(2 / 3)
    duplicate = measure(refs[:1], one + [operation("a1", refs[0]["args"])])
    assert (duplicate["tp"], duplicate["fp"], duplicate["fn"]) == (2, 2, 0)
    assert duplicate["f1"] == pytest.approx(2 / 3)
    wrong_tool = measure(
        refs[:1], [operation("a", dict(apartment_id="a"), "RentAFlat__save_apartment")]
    )
    assert (wrong_tool["tp"], wrong_tool["fp"], wrong_tool["fn"]) == (0, 1, 2)


def test_equal_missing_candidates_do_not_double_count_the_actual_call():
    ref = operation("r0", dict(apartment_id="a"), "RentAFlat__save_apartment")
    result = measure([ref, ref | {"id": "r1"}], [ref | {"id": "a"}])
    assert result["tp"] is None  # conservative when only merged checks survive
    matching = match_operations([ref, ref | {"id": "r1"}], [ref | {"id": "a"}])
    checks = compare_args(ref["tool"], ref["args"], ref["args"])
    exact = parameter_f1_score(
        [ref, ref | {"id": "r1"}],
        [ref | {"id": "a"}],
        matching,
        candidate_checks={(0, 0): checks, (1, 0): checks},
    )
    assert (exact["tp"], exact["fp"], exact["fn"]) == (1, 0, 1)
    assert exact["f1"] == pytest.approx(2 / 3)


def test_unrequested_optional_parameters_and_injected_defaults_do_not_add_weight():
    ref = operation("r", dict(item_id="a", quantity=2))
    call = operation("a", dict(item_id="a", quantity=2, note="optional", debug=True))
    metadata = {
        (ref["tool"], None): dict(
            parameters=["item_id", "quantity", "note"], defaults={"note": None}
        )
    }
    result = measure([ref], [call], tool_metadata=metadata)
    assert result["reference_count"] == 2
    assert result["predicted_count"] == 3
    assert result["units"][0]["candidates"][0]["ignored_parameters"] == ["note"]
    no_extras = measure(
        [ref],
        [operation("a", dict(item_id="a", quantity=2, note=None))],
        tool_metadata=metadata,
    )
    assert no_extras["f1"] == 1


def test_null_attachment_equivalence_and_raw_omission_keep_same_counts():
    args = dict(
        email_id="mail", content="Thanks", attachment_paths=[], folder_name="INBOX"
    )
    ref = operation("r", args, "Emails__reply_to_email")
    nullable = operation(
        "a", args | {"attachment_paths": None}, "Emails__reply_to_email"
    )
    omitted = operation(
        "a",
        {k: v for k, v in args.items() if k not in {"attachment_paths", "folder_name"}},
        "Emails__reply_to_email",
    )
    for call in (nullable, omitted):
        assert measure([ref], [call])["f1"] == 1


def test_group_semantic_success_and_failure_are_not_invented_field_verdicts():
    args = dict(recipients=["a@x"], subject="Meeting", content="Come Tuesday")
    ref = operation("r", args, "Emails__send_email")
    call = operation(
        "a", args | {"content": "Please join on Tuesday"}, "Emails__send_email"
    )
    original = match_operations([ref], [call])
    for passed in (True, False, None):
        matching = deepcopy(original)
        matching["checks"][0][-1].update(
            passed=passed, reason="native_are_semantic_group"
        )
        result = parameter_f1_score([ref], [call], matching)
        assert result["tp"] is None
        assert result["count_bounds"]["tp_lower"] == 2  # recipient and exact subject
        assert result["count_bounds"]["tp_upper"] == 3
        assert result["bounds"]["f1"]["lower"] == pytest.approx(2 / 3)
        assert result["coverage"] == pytest.approx(2 / 3)
    null = measure([ref], [call | {"args": args | {"content": None}}])
    assert (null["tp"], null["fp"], null["fn"]) == (2, 1, 1)


def test_single_semantic_field_reuses_judge_and_ambiguous_fields_stay_unknown():
    ref = operation(
        "r", dict(email_id="mail", content="Thanks"), "Emails__reply_to_email"
    )
    call = operation(
        "a", dict(email_id="mail", content="Thank you"), "Emails__reply_to_email"
    )
    matching = match_operations([ref], [call])
    matching["checks"][0][-1].update(passed=True, reason="native_are_semantic_group")
    assert parameter_f1_score([ref], [call], matching)["f1"] == 1


@pytest.mark.parametrize(
    "field_verdict,expected_f1,coverage,status",
    [
        (True, 1.0, 1.0, "measured"),
        (False, pytest.approx(2 / 3), 1.0, "measured"),
        (None, None, pytest.approx(2 / 3), "evidence_incomplete"),
    ],
)
@pytest.mark.parametrize(
    "group_reason",
    ["native_are_semantic_group", "native_bound_semantic_group"],
)
def test_independent_semantic_field_verdicts_feed_parameter_f1_without_new_judges(
    field_verdict, expected_f1, coverage, status, group_reason
):
    args = dict(recipients=["a@x"], subject="Meeting", content="Come Tuesday")
    ref = operation("r", args, "Emails__send_email")
    call = operation(
        "a", args | {"content": "Please join on Tuesday"}, "Emails__send_email"
    )
    matching = match_operations([ref], [call])
    group = next(
        row for row in matching["checks"][0] if row["parameter"] == "$semantic_group"
    )
    # The old joint checker fails, while its independent content assessment
    # supplies the field-level evidence used by this metric only.
    group.update(passed=False, reason=group_reason)
    group["field_judgments"] = {
        "subject": {"correct": True, "reason": "The requested subject is present."},
        "content": {
            "correct": field_verdict,
            "reason": "Independent content judgment.",
        },
    }
    result = parameter_f1_score([ref], [call], matching)
    assert result["policy"] == "realbench-parameter-pair-f1/2"
    assert result["additional_llm_requests"] == 0
    assert result["coverage"] == pytest.approx(coverage)
    assert result["status"] == status
    assert result["f1"] == expected_f1
    content = next(
        unit
        for candidate in result["units"][0]["candidates"]
        for unit in candidate["units"]
        if unit["parameter"] == "content"
    )
    assert content["passed"] is field_verdict
    if field_verdict is not None:
        assert content["reason"] == "execution_independent_field_judgment"
    versioned = aggregate_parameter_f1(
        [
            {"parameter_f1": result},
            {"parameter_f1": result | {"policy": "realbench-parameter-pair-f1/1"}},
        ]
    )
    assert set(versioned["groups"]) == {
        "realbench-parameter-pair-f1/1",
        "realbench-parameter-pair-f1/2",
    }


def test_independent_field_verdict_is_not_reused_for_ambiguous_correspondence():
    args = dict(email_id="mail", content="Thanks")
    refs = [
        operation("r1", args, "Emails__reply_to_email"),
        operation("r2", args, "Emails__reply_to_email"),
    ]
    calls = [
        operation("a1", args | {"content": "Thank you"}, "Emails__reply_to_email"),
        operation("a2", args | {"content": "Many thanks"}, "Emails__reply_to_email"),
    ]
    matching = match_operations(refs, calls)
    assert len(matching["alternatives"][0]) == 2
    for rows in matching["checks"].values():
        group = next(row for row in rows if row["parameter"] == "$semantic_group")
        group["field_judgments"] = {
            "content": {"correct": True, "reason": "A candidate-specific judgment."}
        }
    result = parameter_f1_score(refs, calls, matching)
    assert result["coverage"] < 1
    assert result["f1"] is None
    assert result["bounds"]["f1"]["upper"] > result["bounds"]["f1"]["lower"]


def test_unsupported_explicit_gt_parameter_retains_unknown_weight():
    ref = operation("r", dict(item_id="a", quantity=2, extra_requirement="x"))
    call = operation("a", ref["args"])
    result = measure([ref], [call])
    assert result["reference_count"] == 3
    assert result["coverage"] == pytest.approx(2 / 3)


def test_original_gt_scope_excludes_hydrated_optional_defaults():
    explicit = dict(item_id="a", quantity=2)
    ref = operation("r", explicit | dict(note="default"))
    actual = operation("a", explicit | dict(note="default"))
    actual["raw_args"] = explicit
    metadata = {
        (ref["tool"], None): dict(
            parameters=["item_id", "quantity", "note"], defaults=dict(note="default")
        )
    }
    result = measure(
        [ref], [actual], reference_arguments={"r": explicit}, tool_metadata=metadata
    )
    assert result["reference_count"] == result["predicted_count"] == 2
    assert result["f1"] == 1


def test_field_names_alone_cannot_substitute_for_value_accuracy():
    refs = [
        operation("ra", dict(item_id="a", quantity=2)),
        operation("rb", dict(item_id="b", quantity=3)),
    ]
    actual = [
        operation("aa", dict(item_id="a", quantity=3)),
        operation("ab", dict(item_id="b", quantity=2)),
    ]
    # Pooled name/value sets would incorrectly see identical elements. The
    # existing tied one-to-one assignments each have only two correct pairs.
    matching = match_operations(refs, actual)
    evidence = {
        (i, j): compare_args(ref["tool"], call["args"], ref["args"])
        for i, ref in enumerate(refs)
        for j, call in enumerate(actual)
    }
    result = parameter_f1_score(refs, actual, matching, candidate_checks=evidence)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 2, 2)
    assert result["f1"] == 0.5


def test_aggregate_reports_unknown_interval_and_separates_policy_versions():
    ref = operation("r", dict(item_id="a", quantity=2, custom="x"))
    value = measure([ref], [operation("a", ref["args"])])
    pooled = aggregate_parameter_f1([dict(parameter_f1=value)])
    assert pooled["f1"] is None
    assert pooled["bounds"]["f1"]["lower"] == pytest.approx(2 / 3)
    assert pooled["bounds"]["f1"]["upper"] == 1
    assert pooled["coverage"] == pytest.approx(2 / 3)
    mixed = aggregate_parameter_f1(
        [dict(parameter_f1=value), dict(parameter_f1=value | {"policy": "other"})]
    )
    assert len(mixed["groups"]) == 2


def test_parameterless_is_na_but_nonempty_extra_call_is_zero():
    ref = operation("r", {}, "Cabs__user_cancel_ride")
    assert measure([ref], [ref | {"id": "a"}])["status"] == "not_applicable"
    assert measure([], [operation("a", dict(item_id="a", quantity=2))])["f1"] == 0


def test_bound_id_and_final_correspondence_use_existing_checks():
    refs = [
        operation(
            "create", dict(participants=["a", "b"]), "MessagingApp__create_conversation"
        ),
        operation(
            "send",
            dict(conversation_id="{{create}}", content="Hi"),
            "MessagingApp__send_message",
        ),
    ]
    calls = [
        refs[0] | dict(id="a-create", succeeded=True, return_value="actual-id", time=1),
        operation(
            "a-send",
            dict(conversation_id="actual-id", content="Hi"),
            "MessagingApp__send_message",
        )
        | dict(succeeded=True, return_value="ok", time=2),
    ]
    assert measure(refs, calls)["f1"] == 1


def test_summary_micro_pools_counts_not_task_f1_and_skips_invalid_or_legacy():
    def result(n, missing=0):
        refs = [
            operation(f"r{i}", dict(apartment_id=str(i)), "RentAFlat__save_apartment")
            for i in range(n)
        ]
        return measure(
            refs, [ref | {"id": f"a{i}"} for i, ref in enumerate(refs[: n - missing])]
        )

    results = [
        dict(parameter_f1=result(1)),
        dict(parameter_f1=result(3, 3)),
        dict(parameter_f1=result(100, 100), diagnostic_only=True),
        {},
    ]
    summary = aggregate_parameter_f1(results)
    assert summary["recorded_trials"] == 2
    assert summary["precision"] == 1
    assert summary["recall"] == 0.25
    assert summary["f1"] == 0.4  # average of per-task F1 would be 0.5
    rows = [
        dict(task_id=str(i), summary=dict(measures=dict(execution=value)))
        for i, value in enumerate(results)
    ]
    assert summarize(rows)["metrics"]["execution"]["parameter_f1"] == summary
    assert aggregate_parameter_f1([{}]) == {}


def test_console_shows_separate_parameter_metrics(monkeypatch):
    ref = operation("r", dict(item_id="a", quantity=2))
    metrics = measure([ref], [operation("a", dict(item_id="a", quantity=3))])
    simulation = SimulationRun(
        id="s",
        task_id="t",
        start_time="a",
        end_time="b",
        duration=1,
        termination_reason="user_stop",
        messages=[],
        diagnostics_ref=dict(
            summary=dict(measures=dict(execution=dict(parameter_f1=metrics)))
        ),
    )
    stream = StringIO()
    monkeypatch.setattr(ConsoleDisplay, "console", Console(file=stream, width=160))
    ConsoleDisplay.display_simulation(simulation, show_details=False)
    assert (
        "parameter pairs: P=50.0% R=50.0% F1=50.0% (coverage 100.0%)"
        in stream.getvalue()
    )
