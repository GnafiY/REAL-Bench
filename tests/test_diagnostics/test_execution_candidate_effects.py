"""Ambiguous identities can still have unanimous, evidence-backed outcomes."""

import copy
from types import SimpleNamespace

import pytest

from realbench.diagnostics.execution.gaia2 import Gaia2ExecutionAdapter

TASK_ID = "0140_7x1ftu4qbqrhebu7off9sgzd4dhlbyyr"
RECIPIENT = "marie.dubois@gaia2mail.com"


def evaluate(cases, *, references=1, semantic=None):
    """Use the Gaia2 adapter with small native email snapshots; no API calls."""
    args = {
        "recipients": [RECIPIENT],
        "cc": [],
        "attachment_paths": [],
        "subject": "Agenda",
        "content": "Please send one topic.",
    }
    events = [
        SimpleNamespace(
            id=f"series_s1_send_marie_{i}",
            kind="reference",
            channel="tool",
            tool="Emails__send_email",
            arguments=copy.deepcopy(args),
            dependencies=[],
        )
        for i in range(references)
    ]
    task = SimpleNamespace(
        id=TASK_ID,
        scenario=SimpleNamespace(
            events=events,
            stages=[
                SimpleNamespace(
                    stage=0,
                    event_ids=[event.id for event in events],
                    request="Send agenda requests.",
                )
            ],
        ),
    )
    folders = {"SENT": {}}
    frames = {"initial": {"Emails": {"folders": copy.deepcopy(folders)}}}
    operations = []
    for i, case in enumerate(cases):
        before, after = f"before-{i}", f"after-{i}"
        frames[before] = {"Emails": {"folders": copy.deepcopy(folders)}}
        actual_args = args | case.get("args", {})
        receipt = case.get("receipt", f"mail-{i}")
        if not case.get("error"):
            folders["SENT"][f"mail-{i}"] = actual_args | case.get("stored", {})
        if not case.get("missing_frame"):
            frames[after] = {"Emails": {"folders": copy.deepcopy(folders)}}
        operations.append(
            SimpleNamespace(
                call_id=f"call-{i}",
                name="Emails__send_email",
                app="Emails",
                kind="WRITE",
                requestor="assistant",
                arguments=actual_args,
                raw_arguments=copy.deepcopy(actual_args),
                started=i + 1,
                ended=i + 1.1,
                error=case.get("error", False),
                result=receipt,
                before_frame=before,
                after_frame=after,
            )
        )
    evidence = SimpleNamespace(
        operations=operations,
        frames=frames,
        stages={"stages": [{"stage": 0, "started": {"time": 0}}]},
        source={"initial_frame": "initial", "termination_reason": "user_stop"},
    )
    adapter = Gaia2ExecutionAdapter(
        {
            "Emails__send_email": {
                "write": True,
                "app": "Emails",
                "defaults": {},
            }
        }
    )
    comparisons = []

    def compare(_task, reference, row, _judge, _user):
        comparisons.append((reference["id"], row["actual"]["content"]))
        if semantic is None:
            raise AssertionError("Unexpected semantic request")
        return semantic(row)

    adapter.semantic = compare
    result = adapter.evaluate(task, evidence, None)
    return result, comparisons


@pytest.mark.parametrize("count", [2, 3])
def test_all_candidates_with_wrong_recipients_are_definite_failures(count):
    cases = [
        {"args": {"recipients": [f"wrong-{i}@gaia2mail.com"]}} for i in range(count)
    ]
    result, calls = evaluate(cases)
    assert len(result["matching"]["alternatives"][0]) == count
    effects = result["dimensions"]["effects"]
    assert effects["status"] == "measured" and effects["score"] == 0
    unit = effects["units"][0]
    assert unit["reason"] == "all_candidate_effects_agree"
    assert [candidate["passed"] for candidate in unit["candidates"]] == [False] * count
    assert all(
        any(
            check["field"] == "recipients" and check["passed"] is False
            for check in candidate["checks"]
        )
        for candidate in unit["candidates"]
    )
    assert calls == []


def test_all_correct_duplicate_calls_have_a_definite_effect_without_hiding_extra_calls():
    result, _ = evaluate([{}, {}])
    assert result["dimensions"]["effects"]["score"] == 1
    assert len(result["dimensions"]["effects"]["units"][0]["candidates"]) == 2
    assert result["dimensions"]["tools"]["precision"] == 0.5
    assert result["dimensions"]["parameters"]["score"] == 1
    assert result["matching"]["alternatives"][0] == [0, 1]
    assert result["call_em"]["score"] == 1
    assert result["call_em"]["reference_count"] == 1
    assert result["parameter_f1"]["precision"] == 0.5
    assert result["parameter_f1"]["recall"] == 1
    assert result["parameter_f1"]["f1"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "cases,expected",
    [
        ([{}, {"stored": {"recipients": ["wrong@gaia2mail.com"]}}], [True, False]),
        ([{}, {"missing_frame": True}], [True, None]),
        (
            [
                {"stored": {"recipients": ["wrong@gaia2mail.com"]}},
                {"missing_frame": True},
            ],
            [False, None],
        ),
        ([{"missing_frame": True}, {"missing_frame": True}], [None, None]),
        ([{}, {"error": True}], [True, False]),
    ],
)
def test_disagreement_and_missing_evidence_remain_unknown(cases, expected):
    result, _ = evaluate(cases)
    effects = result["dimensions"]["effects"]
    assert effects["status"] == "evidence_incomplete" and effects["score"] is None
    assert [
        candidate["passed"] for candidate in effects["units"][0]["candidates"]
    ] == expected


def test_candidate_semantic_verdicts_are_not_copied_from_the_representative():
    # The two globally optimal assignments both use one semantically correct
    # call and one incorrect call. Each reference must keep both outcomes.
    result, calls = evaluate(
        [
            {"args": {"content": "Good paraphrase."}},
            {"args": {"content": "Wrong message."}},
        ],
        references=2,
        semantic=lambda row: row["actual"]["content"] == "Good paraphrase.",
    )
    for unit in result["dimensions"]["effects"]["units"]:
        assert unit["passed"] is None
        assert [candidate["passed"] for candidate in unit["candidates"]] == [
            True,
            False,
        ]
    assert len(calls) == 4  # Matching did these once; effects reused its cache.
    assert result["call_em"]["score"] is None
    assert result["call_em"]["unknown_count"] == 2


def test_candidate_semantic_success_can_resolve_all_outcomes_without_new_requests():
    result, calls = evaluate(
        [
            {"args": {"content": "Paraphrase A."}},
            {"args": {"content": "Paraphrase B."}},
        ],
        semantic=lambda row: True,
    )
    assert result["dimensions"]["effects"]["score"] == 1
    assert len(calls) == 2
    assert result["parameter_f1"]["additional_llm_requests"] == 0
    assert result["parameter_f1"]["coverage"] == 0.8


def test_parameter_f1_does_not_change_prior_scores_or_semantic_requests(monkeypatch):
    cases = [
        {"args": {"content": "Paraphrase A."}},
        {"args": {"content": "Paraphrase B."}},
    ]
    measured, calls = evaluate(cases, semantic=lambda row: True)
    monkeypatch.setattr(
        "realbench.diagnostics.execution.gaia2.parameter_f1_score", lambda *_a, **_k: {}
    )
    original, original_calls = evaluate(cases, semantic=lambda row: True)
    assert measured.pop("parameter_f1")
    original.pop("parameter_f1")
    assert measured == original
    assert calls == original_calls


@pytest.mark.parametrize("failed,expected", [(False, None), (True, 0)])
def test_possible_unmatched_reference_is_checked_as_a_missing_operation(
    failed, expected
):
    result, _ = evaluate([{"error": failed}], references=2)
    effects = result["dimensions"]["effects"]
    assert effects["score"] == expected
    for unit in effects["units"]:
        assert len(unit["candidates"]) == 2
        missing = next(
            candidate
            for candidate in unit["candidates"]
            if candidate["actual_id"] is None
        )
        assert missing["passed"] is False


def test_unique_matching_keeps_the_original_effect_record_shape():
    result, _ = evaluate([{}])
    unit = result["dimensions"]["effects"]["units"][0]
    assert unit["passed"] is True and unit["reason"] == "executing_app_postconditions"
    assert unit["actual_id"] == "call-0" and "candidates" not in unit
    assert unit["state_frames"] == ["before-0", "after-0"]
    assert result["call_em"]["score"] == 1
    assert result["total"]["score"] == 100
    assert set(result["dimensions"]) == {"tools", "parameters", "order", "effects"}
