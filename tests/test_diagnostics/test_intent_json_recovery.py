"""Exercise format recovery through the production diagnostic transport."""

import json
from types import SimpleNamespace

import pytest

from realbench.diagnostics.config import MetricsConfig, ModelProfile
from realbench.diagnostics.intent.generation import GenerationError, generate_json
from realbench.diagnostics.intent.types import InvalidJsonResponseError
from realbench.diagnostics.model import DiagnosticJsonModel, RequestBudget
from realbench.utils import llm_utils
from realbench.utils.errors import ProviderRequestError

SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "string"}},
    "required": ["value"],
    "additionalProperties": False,
}
# Same stray quote after an object as the failed 0465 prediction response.
MALFORMED = '{"value":"Viewings, Safest Zip Code Shortlist","items":[{}"]}'


def model(tmp_path, role="prediction", *, maximum=3, mode="json_object"):
    return DiagnosticJsonModel(
        MetricsConfig(
            model=ModelProfile(
                model="openai/offline-test", structured_output=mode, args={}
            )
        ),
        role,
        tmp_path,
        RequestBudget(maximum),
    )


def response(raw):
    return SimpleNamespace(content=raw, usage={}, cost=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["gt", "prediction", "evaluation"])
@pytest.mark.parametrize("mode", ["json_object", "json_schema"])
async def test_syntax_and_schema_failures_share_the_existing_repair_budget(
    monkeypatch, tmp_path, role, mode
):
    transport = model(tmp_path, role, mode=mode)
    prompts = []
    outputs = [MALFORMED, '{"value":12}', '{"value":"correct"}']

    def generate(**kwargs):
        prompts.append(kwargs["messages"][0].content)
        return response(outputs[len(prompts) - 1])

    monkeypatch.setattr(llm_utils, "generate", generate)
    value, raw = await generate_json(transport, "Extract", SCHEMA, max_repairs=2)

    assert value == {"value": "correct"}
    assert raw == outputs
    assert len(prompts) == transport.budget.used == 3
    assert "FORMAT REPAIR ONLY" not in prompts[0]
    assert "FORMAT REPAIR ONLY" in prompts[1]
    assert json.dumps(MALFORMED) in prompts[1]
    assert "Expecting" in prompts[1]
    assert "FORMAT REPAIR ONLY" in prompts[2]
    assert "not of type 'string'" in prompts[2]
    assert "/value" in prompts[2]
    attempts = [json.loads(p.read_text()) for p in (tmp_path / "attempts").glob("*")]
    assert sorted(row["status"] for row in attempts) == [
        "completed",
        "completed",
        "invalid_response",
    ]
    failed = next(row for row in attempts if row["status"] == "invalid_response")
    assert failed["reason"] == "JSONDecodeError"
    assert not (tmp_path / (failed["identity"] + ".json")).exists()


@pytest.mark.asyncio
async def test_malformed_json_exhaustion_retains_all_attempts_and_never_caches(
    monkeypatch, tmp_path
):
    transport = model(tmp_path)
    monkeypatch.setattr(llm_utils, "generate", lambda **_: response(MALFORMED))
    with pytest.raises(GenerationError) as caught:
        await generate_json(transport, "Extract", SCHEMA, max_repairs=2)

    error = caught.value
    assert error.attempts == transport.budget.used == 3
    assert error.responses == [MALFORMED] * 3
    assert [row["attempt"] for row in error.validation_errors] == [1, 2, 3]
    assert isinstance(error.__cause__, json.JSONDecodeError)
    assert not list(tmp_path.glob("*.json"))
    attempts = list((tmp_path / "attempts").glob("*.json"))
    assert len(attempts) == 3
    assert all(
        json.loads(p.read_text())["status"] == "invalid_response" for p in attempts
    )


@pytest.mark.asyncio
async def test_request_budget_still_limits_format_repairs(monkeypatch, tmp_path):
    transport = model(tmp_path, maximum=1)
    calls = []

    def generate(**_):
        calls.append(1)
        return response(MALFORMED)

    monkeypatch.setattr(llm_utils, "generate", generate)
    with pytest.raises(GenerationError) as caught:
        await generate_json(transport, "Extract", SCHEMA, max_repairs=2)
    assert len(calls) == transport.budget.used == caught.value.attempts == 1
    assert caught.value.responses == [MALFORMED]
    assert "budget exhausted" in str(caught.value.__cause__)


@pytest.mark.asyncio
async def test_provider_error_does_not_spend_the_format_repair_budget(
    monkeypatch, tmp_path
):
    transport = model(tmp_path)
    original = ProviderRequestError(
        "Credential rejected",
        provider="test",
        operation="intent",
        category="http",
        status_code=401,
        retryable=False,
    )

    def generate(**_):
        raise original

    monkeypatch.setattr(llm_utils, "generate", generate)
    with pytest.raises(GenerationError) as caught:
        await generate_json(transport, "Extract", SCHEMA, max_repairs=2)
    assert caught.value.__cause__ is original
    assert transport.budget.used == 1
    assert caught.value.responses == []
    assert caught.value.validation_errors == []


def test_transport_redacts_malformed_text_without_including_it_in_exception(
    monkeypatch, tmp_path
):
    secret = "test-private-credential"
    monkeypatch.setenv("TEST_INTENT_KEY", secret)
    transport = DiagnosticJsonModel(
        MetricsConfig(model=ModelProfile(api_key_env="TEST_INTENT_KEY", args={})),
        "prediction",
        tmp_path,
        RequestBudget(1),
    )
    raw = '{"value":"' + secret + '","items":[{}"]}'
    monkeypatch.setattr(llm_utils, "generate", lambda **_: response(raw))
    with pytest.raises(InvalidJsonResponseError) as caught:
        transport.complete_sync("Extract", SCHEMA)
    assert secret not in caught.value.raw_response
    assert "[REDACTED]" in caught.value.raw_response
    assert secret not in str(caught.value)
    assert isinstance(caught.value.__cause__, json.JSONDecodeError)
    saved = next((tmp_path / "attempts").glob("*.json")).read_text()
    assert secret not in saved
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize(
    "role", ["execution", "state_interaction", "feedback_alignment"]
)
def test_other_grader_error_contracts_are_unchanged(monkeypatch, tmp_path, role):
    transport = model(tmp_path, role)
    monkeypatch.setattr(llm_utils, "generate", lambda **_: response(MALFORMED))
    with pytest.raises(json.JSONDecodeError):
        transport.complete_sync("Extract", SCHEMA)
    assert transport.budget.used == 1
