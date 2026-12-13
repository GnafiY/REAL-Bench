"""Opt-in review preserves scoring and fails open under provider faults."""

import copy
import json
import threading
import time
from types import SimpleNamespace

import pytest

from realbench.diagnostics.config import MetricsConfig, ModelProfile
from realbench.diagnostics.execution.llm_correspondence import (
    constrain_matching,
    review_correspondence,
    validate_reply,
)
from realbench.diagnostics.execution.matching import match_operations
from realbench.diagnostics.model import DiagnosticJsonModel, RequestBudget
from realbench.utils.errors import ProviderRequestError


def sample():
    return {
        "references": [
            {
                "id": "R0",
                "source_event_id": "create",
                "tool": "Files__delete",
                "arguments": {},
                "program_candidates": ["A0", "A1"],
            }
        ],
        "target_reference_ids": ["R0"],
        "fixed_anchors": {},
        "actual_operations": [
            {
                "id": "A0",
                "tool": "Files__delete",
                "arguments": {"path": "x"},
                "result": None,
                "error": True,
            },
            {
                "id": "A1",
                "tool": "Files__delete",
                "arguments": {"path": "x"},
                "result": "ok",
                "error": False,
            },
        ],
        "dialogue": [{"id": "U0", "text": "Delete x once."}],
        "delegations": [],
        "stages": [],
        "literal_identity_context": [],
        "operation_context": [],
        "transaction_groups": [],
    }


def reply():
    return {
        "confirmed_matches": [
            {
                "reference_id": "R0",
                "actual_id": "A1",
                "evidence_ids": ["A0", "A1", "U0"],
                "reason": "The successful retry performed the requested deletion.",
                "purpose_link": {
                    "source_id": "U0",
                    "quote": "Delete x once.",
                    "link": "Both attempts delete x.",
                },
                "repeat_preference": {
                    "other_actual_ids": ["A0"],
                    "required_criterion": "Delete x",
                    "observed_improvement": "A0 failed; A1 succeeded.",
                    "evidence_ids": ["A0", "A1"],
                },
            }
        ],
        "unresolved": [],
        "joint_alternatives": [],
        "notes": [],
    }


def model(tmp_path, **options):
    config = MetricsConfig(
        model=ModelProfile(model="test-model", args={}),
        execution_correspondence={"enabled": True, "retry_delay_seconds": 0, **options},
    )
    return DiagnosticJsonModel(config, "execution", tmp_path, RequestBudget(8))


def test_disabled_never_builds_prompt_or_calls_provider(monkeypatch, tmp_path):
    judge = model(tmp_path, enabled=False)
    original = {"alternatives": {0: [0, 1]}}
    result, audit = review_correspondence(None, None, None, None, original, judge, None)
    assert result is original and audit["status"] == "disabled"
    assert judge.budget.used == 0


@pytest.mark.parametrize(
    "fault", ["quote", "candidate", "same", "extra", "tool", "reference"]
)
def test_invalid_confirmations_rejected(fault):
    case, output = sample(), reply()
    row = output["confirmed_matches"][0]
    if fault == "quote":
        row["purpose_link"]["quote"] = "invented quote"
    elif fault == "candidate":
        row["actual_id"] = "A9"
    elif fault == "same":
        case["actual_operations"][0]["error"] = False
    elif fault == "extra":
        row["pass_score"] = 100
    elif fault == "tool":
        case["actual_operations"][1]["tool"] = "Other__delete"
    elif fault == "reference":
        row["reference_id"] = "R99"
    with pytest.raises(ValueError):
        validate_reply(case, output)


def test_partial_match_keeps_global_one_to_one_assignment():
    refs = [
        {"id": "r0", "tool": "Files__delete", "args": {"path": "x"}},
        {"id": "r1", "tool": "Files__delete", "args": {"path": "x"}},
    ]
    calls = [
        {"id": "a0", "tool": "Files__delete", "args": {"path": "x"}},
        {"id": "a1", "tool": "Files__delete", "args": {"path": "x"}},
    ]
    original = match_operations(refs, calls)
    output = validate_reply(sample(), reply())
    result = constrain_matching(
        original, output, lambda c: match_operations(refs, calls, constraints=c)
    )
    assert result["alternatives"] == {0: [1], 1: [0]}
    assert original["alternatives"] == {0: [0, 1], 1: [0, 1]}


def test_constraint_that_changes_optimum_is_rejected():
    refs = [{"id": "r0", "tool": "Files__delete", "args": {"path": "right"}}]
    calls = [
        {"id": "a0", "tool": "Files__delete", "args": {"path": "right"}},
        {"id": "a1", "tool": "Files__delete", "args": {"path": "wrong"}},
    ]
    result = match_operations(
        refs,
        calls,
        constraints={0: {1}},
        comparator=lambda ref, call, _: [
            {"parameter": "path", "passed": ref["args"]["path"] == call["args"]["path"]}
        ],
    )
    assert result["alternatives"] == {0: [0]}


def test_outer_deadline_fences_late_cache_and_disables_nested_retries(
    monkeypatch, tmp_path
):
    judge = model(tmp_path)
    release, finished = threading.Event(), threading.Event()
    received = []

    def generate(**kwargs):
        received.append(kwargs)
        try:
            release.wait(2)
            return SimpleNamespace(content="{}", usage={}, cost=0)
        finally:
            finished.set()

    monkeypatch.setattr("realbench.utils.llm_utils.generate", generate)
    began = time.monotonic()
    try:
        with pytest.raises(TimeoutError) as error:
            judge.complete_bounded_sync(
                "prompt", {}, timeout_seconds=0.1, max_output_tokens=1000
            )
        assert error.value.transport_still_running
        assert time.monotonic() - began < 1
        assert (
            received[0]["num_retries"]
            == received[0]["response_validation_retries"]
            == 0
        )
        assert received[0]["timeout"] == pytest.approx(0.095)
    finally:
        release.set()
        assert finished.wait(2)
    assert not judge.cache_exists("prompt", {})


@pytest.mark.parametrize(
    "fault,expected_attempts,status",
    [
        ("timeout", 2, "applied"),
        ("provider_transient", 2, "applied"),
        ("invalid", 2, "applied"),
        ("persistent", 2, "fallback"),
        ("auth", 1, "fallback"),
        ("provider_permanent", 1, "fallback"),
        ("running", 1, "fallback"),
    ],
)
def test_review_retry_budget_and_fallback(
    monkeypatch, tmp_path, fault, expected_attempts, status
):
    judge = model(tmp_path)
    case = sample()
    monkeypatch.setattr(
        "realbench.diagnostics.execution.llm_correspondence.build_case", lambda *_: case
    )
    original = {"pairs": {0: 0}, "alternatives": {0: [0, 1]}}
    before = copy.deepcopy(original)
    calls = []

    def complete(self, prompt, schema, **kwargs):
        calls.append(prompt)
        if fault == "running":
            error = TimeoutError("still running")
            error.transport_still_running = True
            raise error
        if fault == "auth":
            raise RuntimeError("authentication failure")
        if fault == "provider_transient" and len(calls) == 1:
            cause = ProviderRequestError(
                "DeepSeek failed (HTTP 503)",
                provider="DeepSeek",
                operation="execution_correspondence",
                category="http",
                status_code=503,
                code="overloaded",
                request_id="req-503",
                retry_after_seconds=0.2,
                retryable=True,
            )
            raise RuntimeError("judge request failed") from cause
        if fault == "provider_permanent":
            raise ProviderRequestError(
                "DeepSeek failed (HTTP 403)",
                provider="DeepSeek",
                operation="execution_correspondence",
                category="http",
                status_code=403,
                code="forbidden",
                request_id="req-403",
                retryable=False,
            )
        if fault == "persistent" or len(calls) == 1:
            if fault == "invalid" or fault == "persistent":
                raise ValueError("unknown evidence ID")
            raise TimeoutError("completed transport timeout")
        raw = json.dumps(reply())
        kwargs["validate"](raw)
        return raw

    delays = []
    monkeypatch.setattr(
        "realbench.diagnostics.execution.llm_correspondence.time.sleep",
        delays.append,
    )
    monkeypatch.setattr(DiagnosticJsonModel, "complete_bounded_sync", complete)
    result, audit = review_correspondence(
        None,
        None,
        None,
        None,
        original,
        judge,
        lambda _: {"pairs": {0: 1}, "alternatives": {0: [1]}},
    )
    assert len(calls) == expected_attempts
    assert audit["status"] == status
    assert original == before
    if fault == "provider_transient":
        first = audit["attempts"][0]
        assert first["retry_decision"] == "retry"
        assert first["error_detail"]["causes"][0]["status_code"] == 503
        assert first["error_detail"]["causes"][0]["request_id"] == "req-503"
        assert delays == [0.2]
    if fault == "provider_permanent":
        first = audit["attempts"][0]
        assert first["retry_decision"] == "fallback"
        assert first["error_detail"]["primary"]["status_code"] == 403
    if status == "fallback":
        assert result == before
    else:
        assert result["alternatives"] == {0: [1]}
    assert (tmp_path / "execution_correspondence/audit.json").exists()


def test_input_limit_preserves_full_history_without_request(monkeypatch, tmp_path):
    judge = model(tmp_path, max_characters=10)
    monkeypatch.setattr(
        "realbench.diagnostics.execution.llm_correspondence.build_case",
        lambda *_: sample(),
    )
    original = {"alternatives": {0: [0, 1]}}
    result, audit = review_correspondence(None, None, None, None, original, judge, None)
    assert result == original
    assert audit["reason"] == "input_too_long_full_history_retained"
    assert judge.budget.used == 0


def test_provider_retry_after_exceeding_total_budget_falls_back(monkeypatch, tmp_path):
    judge = model(tmp_path, total_timeout_seconds=1, max_retries=2)
    case = sample()
    monkeypatch.setattr(
        "realbench.diagnostics.execution.llm_correspondence.build_case",
        lambda *_: case,
    )
    original = {"pairs": {0: 0}, "alternatives": {0: [0, 1]}}
    failure = ProviderRequestError(
        "DeepSeek rate limited",
        provider="DeepSeek",
        operation="execution_correspondence",
        category="http",
        status_code=429,
        retry_after_seconds=20,
        retryable=True,
    )
    calls = []

    def bounded(self, prompt, schema, **kwargs):
        calls.append(prompt)
        raise failure

    monkeypatch.setattr(DiagnosticJsonModel, "complete_bounded_sync", bounded)
    result, audit = review_correspondence(
        None, None, None, None, original, judge, lambda _: pytest.fail("fallback only")
    )
    assert result == original
    assert len(calls) == 1
    assert (
        audit["attempts"][0]["retry_decision"]
        == "fallback_total_budget_insufficient_for_retry_after"
    )
    assert audit["last_error"]["primary"]["status_code"] == 429


def test_production_model_retries_transient_provider_error_and_preserves_details(
    monkeypatch, tmp_path
):
    secret = "test-private-diagnostic-key"
    monkeypatch.setenv("REALBENCH_TEST_EXECUTION_KEY", secret)
    judge = DiagnosticJsonModel(
        MetricsConfig(
            model=ModelProfile(
                model="test-model", api_key_env="REALBENCH_TEST_EXECUTION_KEY", args={}
            ),
            execution_correspondence={"enabled": True, "retry_delay_seconds": 0},
        ),
        "execution",
        tmp_path,
        RequestBudget(4),
    )
    case = sample()
    monkeypatch.setattr(
        "realbench.diagnostics.execution.llm_correspondence.build_case",
        lambda *_: case,
    )
    attempts = []

    def generate(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise ProviderRequestError(
                "DeepSeek failed (HTTP 503)",
                provider="DeepSeek",
                operation="execution_correspondence",
                category="http",
                status_code=503,
                code="overloaded",
                request_id="req-transient-503",
                retry_after_seconds=0,
                provider_message="temporary overload; key=" + secret,
                retryable=True,
            )
        return SimpleNamespace(content=json.dumps(reply()), usage={}, cost=0)

    monkeypatch.setattr("realbench.utils.llm_utils.generate", generate)
    original = {"pairs": {0: 0}, "alternatives": {0: [0, 1]}}
    result, audit = review_correspondence(
        None,
        None,
        None,
        None,
        original,
        judge,
        lambda _: {"pairs": {0: 1}, "alternatives": {0: [1]}},
    )
    assert len(attempts) == judge.budget.used == 2
    assert audit["status"] == "applied"
    assert audit["confirmed_count"] == 1
    assert audit["attempts"][0]["retry_decision"] == "retry"
    detail = audit["attempts"][0]["error_detail"]["primary"]
    assert detail["status_code"] == 503
    assert detail["request_id"] == "req-transient-503"
    assert secret not in json.dumps(audit)
    failures = [
        json.loads(p.read_text())
        for p in (tmp_path / "execution_correspondence/requests/attempts").glob(
            "*.json"
        )
        if json.loads(p.read_text()).get("status") == "provider_error"
    ]
    assert len(failures) == 1 and failures[0]["error_detail"]["status_code"] == 503
    assert secret not in json.dumps(failures)
    assert result["alternatives"] == {0: [1]}


def test_production_model_permanent_provider_error_falls_back_with_details(
    monkeypatch, tmp_path
):
    judge = model(tmp_path)
    case = sample()
    monkeypatch.setattr(
        "realbench.diagnostics.execution.llm_correspondence.build_case",
        lambda *_: case,
    )
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        raise ProviderRequestError(
            "DeepSeek failed (HTTP 403)",
            provider="DeepSeek",
            operation="execution_correspondence",
            category="http",
            status_code=403,
            code="forbidden",
            request_id="req-forbidden-403",
            retryable=False,
        )

    monkeypatch.setattr("realbench.utils.llm_utils.generate", generate)
    original = {"pairs": {0: 0}, "alternatives": {0: [0, 1]}}
    result, audit = review_correspondence(
        None,
        None,
        None,
        None,
        original,
        judge,
        lambda _: pytest.fail("permanent failure must fall back"),
    )
    assert len(calls) == judge.budget.used == 1
    assert result == original and audit["status"] == "fallback"
    assert audit["attempts"][0]["retryable"] is False
    assert audit["last_error"]["primary"]["status_code"] == 403
    assert audit["last_error"]["primary"]["request_id"] == "req-forbidden-403"
    rows = [
        json.loads(p.read_text())
        for p in (tmp_path / "execution_correspondence/requests/attempts").glob(
            "*.json"
        )
    ]
    assert len(rows) == 1 and rows[0]["status"] == "provider_error"


def test_valid_cache_does_not_consume_another_request(monkeypatch, tmp_path):
    judge = model(tmp_path)
    received = []

    def generate(**kwargs):
        received.append(kwargs)
        return SimpleNamespace(content=json.dumps(reply()), usage={}, cost=0)

    monkeypatch.setattr("realbench.utils.llm_utils.generate", generate)
    for _ in range(2):
        judge.complete_bounded_sync(
            "prompt",
            {},
            timeout_seconds=2,
            max_output_tokens=1000,
            validate=lambda raw: validate_reply(sample(), raw),
        )
    assert len(received) == judge.budget.used == 1


def test_exhausted_shared_budget_falls_back_without_transport(monkeypatch, tmp_path):
    judge = model(tmp_path)
    judge.budget = RequestBudget(0)
    monkeypatch.setattr(
        "realbench.diagnostics.execution.llm_correspondence.build_case",
        lambda *_: sample(),
    )
    monkeypatch.setattr(
        "realbench.utils.llm_utils.generate",
        lambda **_: pytest.fail("budget must prevent transport"),
    )
    original = {"pairs": {0: 0}, "alternatives": {0: [0, 1]}}
    result, audit = review_correspondence(None, None, None, None, original, judge, None)
    assert result == original
    assert audit["status"] == "fallback"
    assert len(audit["attempts"]) == 1


def test_infeasible_partial_matches_rejected():
    case = sample()
    case["references"].append(
        {
            "id": "R1",
            "source_event_id": "other",
            "tool": "Files__delete",
            "arguments": {},
            "program_candidates": ["A1"],
        }
    )
    case["fixed_anchors"]["R1"] = "A1"
    with pytest.raises(ValueError, match="reused"):
        validate_reply(case, reply())


def test_whole_graph_alternatives_are_kept_as_audit_only():
    case = sample()
    case["references"].append(
        {
            "id": "R1",
            "source_event_id": "consume",
            "tool": "Files__delete",
            "arguments": {"id": "{{create}}"},
            "program_candidates": ["A2", "A3"],
        }
    )
    case["target_reference_ids"].append("R1")
    case["actual_operations"][0].update(result="x", error=False)
    case["actual_operations"][1].update(result="y", error=False)
    case["actual_operations"].extend(
        [
            {
                "id": "A2",
                "tool": "Files__delete",
                "arguments": {"id": "x"},
                "result": "ok",
                "error": False,
            },
            {
                "id": "A3",
                "tool": "Files__delete",
                "arguments": {"id": "y"},
                "result": "ok",
                "error": False,
            },
        ]
    )
    output = {
        "confirmed_matches": [],
        "unresolved": [],
        "joint_alternatives": [
            {
                "reference_ids": ["R0", "R1"],
                "options": [{"R0": "A0", "R1": "A2"}, {"R0": "A1", "R1": "A3"}],
                "evidence_ids": ["A0", "A1", "A2", "A3"],
                "reason": "Two whole equivalent chains.",
            }
        ],
        "notes": [],
    }
    checked = validate_reply(case, output)
    original = {"pairs": {0: 0, 1: 2}, "alternatives": {0: [0, 1], 1: [2, 3]}}
    assert (
        constrain_matching(
            original, checked, lambda _: pytest.fail("no confirmation to apply")
        )
        is original
    )
    output["joint_alternatives"][0]["options"][1]["R1"] = "A2"
    with pytest.raises(ValueError, match="producer/consumer"):
        validate_reply(case, output)


def test_equal_checkout_arguments_with_distinct_cart_contents_are_not_repeats():
    case, output = sample(), reply()
    for call in case["actual_operations"]:
        call.update(tool="Shopping__checkout", arguments={}, error=False)
    case["references"][0]["tool"] = "Shopping__checkout"
    case["transaction_groups"] = [
        {"id": "T0", "checkout": "A0", "cart_mutations_since_previous_checkout": []},
        {"id": "T1", "checkout": "A1", "cart_mutations_since_previous_checkout": []},
    ]
    case["operation_context"] = [
        {"id": "E0", "actual_id": "A0", "before_cart": {"necklace": {"quantity": 1}}},
        {"id": "E1", "actual_id": "A1", "before_cart": {"necklace": {"quantity": 2}}},
    ]
    output["confirmed_matches"][0]["repeat_preference"] = None
    assert validate_reply(case, output).confirmed_matches[0].actual_id == "A1"
    case["operation_context"][1]["before_cart"] = case["operation_context"][0][
        "before_cart"
    ]
    with pytest.raises(ValueError, match="indistinguishable"):
        validate_reply(case, output)
