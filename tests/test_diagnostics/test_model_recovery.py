"""Fault injection for request evidence and async deadline publication."""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from realbench.diagnostics import model as model_module
from realbench.diagnostics.config import MetricsConfig, ModelProfile
from realbench.diagnostics.model import DiagnosticJsonModel, RequestBudget
from realbench.utils import llm_utils
from realbench.utils.errors import ProviderRequestError


def response(text='{"ok":true}'):
    return SimpleNamespace(content=text, usage={}, cost=0)


@pytest.mark.parametrize("fallback_succeeds", [False, True])
def test_schema_fallback_records_both_requests_and_preserves_input(
    monkeypatch, tmp_path, fallback_succeeds
):
    key = "private-test-credential"
    monkeypatch.setenv("TAU_TEST_DIAGNOSTIC_KEY", key)
    config = MetricsConfig(
        model=ModelProfile(api_key_env="TAU_TEST_DIAGNOSTIC_KEY", args={})
    )
    budget = RequestBudget(2)
    model = DiagnosticJsonModel(config, "state_interaction", tmp_path, budget)
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ValueError("response_format json_schema is unsupported")
        if not fallback_succeeds:
            error = RuntimeError("provider rejected " + key)
            error.status_code = 403
            error.request_id = "req-42"
            raise error
        return response()

    monkeypatch.setattr(llm_utils, "generate", generate)
    schema = {"type": "object"}
    if fallback_succeeds:
        assert model.complete_sync("original", schema) == '{"ok":true}'
        assert model.complete_sync("original", schema) == '{"ok":true}'
    else:
        with pytest.raises(RuntimeError, match="provider rejected"):
            model.complete_sync("original", schema)
        assert not model.cache_exists("original", schema)
    assert budget.used == len(calls) == 2
    assert calls[0]["messages"] == calls[1]["messages"]
    assert [c["response_format"]["type"] for c in calls] == [
        "json_schema",
        "json_object",
    ]
    rows = sorted(
        (json.loads(p.read_text()) for p in (tmp_path / "attempts").glob("*.json")),
        key=lambda row: row["transport_attempt"],
    )
    assert rows[0]["status"] == "provider_error"
    assert rows[1]["status"] == ("completed" if fallback_succeeds else "provider_error")
    assert key not in json.dumps(rows)
    if not fallback_succeeds:
        assert rows[1]["error_detail"]["status_code"] == 403
        assert rows[1]["error_detail"]["request_id"] == "req-42"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_expired_call_cannot_overlap_or_publish_late_cache(
    monkeypatch, tmp_path, cancel
):
    config = MetricsConfig(timeout_seconds=0.1, model=ModelProfile(args={}))
    model = DiagnosticJsonModel(config, "prediction", tmp_path, RequestBudget(4))
    model.OUTER_TIMEOUT_GRACE_SECONDS = 0
    entered, release = threading.Event(), threading.Event()
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5), "test failed to release provider"
        return response()

    monkeypatch.setattr(llm_utils, "generate", generate)
    pending = asyncio.create_task(model.complete("original", {}))
    try:
        async with asyncio.timeout(2):
            while not entered.is_set():
                await asyncio.sleep(0.001)
        if cancel:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            with pytest.raises(TimeoutError, match="no overlapping retry"):
                await pending
        with pytest.raises(TimeoutError, match="still running"):
            await model.complete("original", {})
        assert len(calls) == 1
        assert not model.cache_exists("original", {})
    finally:
        release.set()
        await asyncio.gather(
            pending, *list(model._background_tasks), return_exceptions=True
        )
    assert not model.cache_exists("original", {})
    row = json.loads(next((tmp_path / "attempts").glob("*.json")).read_text())
    assert row["status"] == "expired"
    assert await model.complete("original", {}) == '{"ok":true}'
    assert await model.complete("original", {}) == '{"ok":true}'
    assert len(calls) == model.budget.used == 2


@pytest.mark.asyncio
async def test_completed_provider_timeout_still_retries_once(monkeypatch, tmp_path):
    model = DiagnosticJsonModel(
        MetricsConfig(), "prediction", tmp_path, RequestBudget(2)
    )
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise TimeoutError("provider finished with timeout")
        return response()

    monkeypatch.setattr(llm_utils, "generate", generate)
    assert await model.complete("original", {}) == '{"ok":true}'
    assert len(calls) == model.budget.used == 2
    statuses = [
        json.loads(p.read_text())["status"]
        for p in (tmp_path / "attempts").glob("*.json")
    ]
    assert sorted(statuses) == ["completed", "provider_error"]


@pytest.mark.asyncio
async def test_cancellation_after_parsing_still_cannot_publish_cache(
    monkeypatch, tmp_path
):
    model = DiagnosticJsonModel(
        MetricsConfig(), "prediction", tmp_path, RequestBudget(1)
    )
    prepared, release = threading.Event(), threading.Event()
    once = model._complete_once

    def complete_once(prompt, schema):
        value = once(prompt, schema)
        prepared.set()
        assert release.wait(5)
        return value

    monkeypatch.setattr(llm_utils, "generate", lambda **kw: response())
    monkeypatch.setattr(model, "_complete_once", complete_once)
    pending = asyncio.create_task(model.complete("original", {}))
    try:
        async with asyncio.timeout(2):
            while not prepared.is_set():
                await asyncio.sleep(0.001)
        assert not model.cache_exists("original", {})
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    finally:
        release.set()
        await asyncio.gather(
            pending, *list(model._background_tasks), return_exceptions=True
        )
    assert not model.cache_exists("original", {})


def test_native_checker_empty_response_is_audited_without_cache(monkeypatch, tmp_path):
    model = DiagnosticJsonModel(
        MetricsConfig(), "execution", tmp_path, RequestBudget(1)
    )
    monkeypatch.setattr(llm_utils, "generate", lambda **kw: response(""))
    with pytest.raises(ValueError, match="empty_native_checker_response"):
        model.text_engine([{"role": "user", "content": "original"}])
    assert not list(tmp_path.glob("*.json"))
    row = json.loads(next((tmp_path / "attempts").glob("*.json")).read_text())
    assert row["status"] == "invalid_response"
    assert row["error_detail"]["message"] == "empty_native_checker_response"


def test_failed_error_record_write_preserves_provider_failure(monkeypatch, tmp_path):
    original = RuntimeError("provider failure")
    model = DiagnosticJsonModel(
        MetricsConfig(), "state_interaction", tmp_path, RequestBudget(1)
    )
    write = model_module.write_json

    def write_json(path, row):
        if row.get("status") == "provider_error":
            raise PermissionError("cannot write audit file")
        write(path, row)

    def generate(**kw):
        raise original

    monkeypatch.setattr(model_module, "write_json", write_json)
    monkeypatch.setattr(llm_utils, "generate", generate)
    with pytest.raises(RuntimeError) as caught:
        model.complete_sync("original", {})
    assert caught.value is original
    assert "PermissionError" in str(original.__notes__)
    assert not model.cache_exists("original", {})


def test_bounded_completed_provider_error_is_propagated_and_not_marked_expired(
    monkeypatch, tmp_path
):
    model = DiagnosticJsonModel(
        MetricsConfig(), "execution", tmp_path, RequestBudget(1)
    )
    failure = ProviderRequestError(
        "DeepSeek judge failed (HTTP 503)",
        provider="DeepSeek",
        operation="execution_correspondence",
        category="http",
        status_code=503,
        code="overloaded",
        request_id="req-503",
        retry_after_seconds=0.25,
        provider_message="temporary overload",
        retryable=True,
    )
    monkeypatch.setattr(
        llm_utils, "generate", lambda **_: (_ for _ in ()).throw(failure)
    )
    with pytest.raises(ProviderRequestError) as caught:
        model.complete_bounded_sync(
            "request", {"type": "object"}, timeout_seconds=1, max_output_tokens=1000
        )
    assert caught.value is failure
    row = json.loads(next((tmp_path / "attempts").glob("*.json")).read_text())
    assert row["status"] == "provider_error"
    assert row["error_detail"]["status_code"] == 503
    assert row["error_detail"]["request_id"] == "req-503"
    assert row["error_detail"]["retry_after_seconds"] == 0.25


def test_bounded_invalid_response_keeps_original_failure_kind(monkeypatch, tmp_path):
    model = DiagnosticJsonModel(
        MetricsConfig(), "execution", tmp_path, RequestBudget(1)
    )
    monkeypatch.setattr(llm_utils, "generate", lambda **_: response("not-json"))
    with pytest.raises(Exception):
        model.complete_bounded_sync(
            "request", {"type": "object"}, timeout_seconds=1, max_output_tokens=1000
        )
    row = json.loads(next((tmp_path / "attempts").glob("*.json")).read_text())
    assert row["status"] == "invalid_response"
    assert row["reason"] == "JSONDecodeError"
