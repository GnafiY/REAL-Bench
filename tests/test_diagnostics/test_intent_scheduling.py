"""Dependency scheduling uses bounded real transport slots and frozen inputs."""

import asyncio
import json
import threading
import time
from collections import Counter
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from realbench.data_model.diagnostics import BackendInput, DiagnosticEvidence, UserInput
from realbench.diagnostics.config import MetricsConfig, ModelProfile
from realbench.diagnostics.intent.call import evaluate_call
from realbench.diagnostics.intent.config import IntentConfig, ModelConfig
from realbench.diagnostics.intent.evaluation import evaluate
from realbench.diagnostics.model import DiagnosticJsonModel, RequestBudget
from realbench.utils import llm_utils

TASK_ID = "0254_qb5m2mayzadgk39jz5ddsxpq0uyb10wu"


def evidence():
    return DiagnosticEvidence(
        simulation_id="scheduling-test",
        task_id=TASK_ID,
        domain="gaia2",
        backend_status="complete",
        source={"backend_stage_tracking": True, "backend_stages": [0, 1, 2]},
        stages={
            "stages": [
                {
                    "stage": stage,
                    "event_id": f"request-{stage}",
                    "started": {"time": stage * 10},
                    "completed": {"time": stage * 10 + 1},
                }
                for stage in range(3)
            ]
        },
        user_inputs=[
            UserInput(
                id=f"user-{stage}",
                event_id=f"request-{stage}",
                stage=stage,
                text=f"Send Wang an email saying stage {stage}.",
                started=stage * 10,
                ended=stage * 10 + 1,
            )
            for stage in range(3)
        ],
        backend_inputs=[
            BackendInput(
                id=f"backend-{stage}",
                stage=stage,
                content=f"Send Wang an email saying stage {stage}.",
                time=stage * 10 + 2,
                accepted=True,
            )
            for stage in range(3)
        ],
    )


def parsed(prompt, marker):
    return json.JSONDecoder().raw_decode(prompt.split(marker, 1)[1])[0]


def judgments(prompt):
    payload = parsed(prompt, "\nEvidence:\n")
    return {
        "judgments": [
            {"item_id": row["item_id"], "status": "matched", "reason": "fixture"}
            for row in payload["items"]
        ]
    }


class Provider:
    def __init__(self, *, gate=False, malformed=False, fail_stage=None, barrier=None):
        self.gate, self.malformed, self.fail_stage = gate, malformed, fail_stage
        self.barrier = barrier
        self.active = self.peak = 0
        self.started = []
        self.completed = set()
        self.counts = Counter()
        self.release_gt = threading.Event()
        self.lock = threading.Lock()

    def __call__(self, **kwargs):
        prompt = kwargs["messages"][0].content
        role = kwargs["call_name"].removeprefix("diagnostic_")
        if role == "evaluation":
            payload = parsed(prompt, "\nEvidence:\n")
            stage = int(payload["source_intent"]["goals"][0]["id"][-1])
            direction = "forward" if "Forward:" in prompt else "backward"
            key = (stage, direction)
            source = (stage, "gt" if direction == "forward" else "prediction")
        else:
            payload = parsed(prompt, "\nInput:\n")
            message = json.loads(payload["text"])[0]
            text = message["text"] if role == "gt" else message["content"]
            stage = int(text.split("stage ")[1][0])
            key, source = (stage, role), None
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.started.append(key)
            self.counts[key] += 1
            number = self.counts[key]
            if source is not None:
                assert source in self.completed, "judge ran before its extraction"
        try:
            if self.barrier is not None and role != "evaluation" and number == 1:
                self.barrier.wait(5)
            if self.gate and key == (0, "gt") and number == 1:
                assert self.release_gt.wait(5), "slow GT blocked the ready judge"
            if self.gate and key == (0, "backward"):
                assert (0, "gt") not in self.completed
                self.release_gt.set()
            time.sleep(0.01)
            if role == "gt" and stage == self.fail_stage:
                raise ValueError("injected extraction failure")
            if self.malformed and key == (1, "gt") and number == 1:
                return SimpleNamespace(content="{", usage={}, cost=0)
            if role == "evaluation":
                result = judgments(prompt)
            else:
                result = {
                    "intent": {
                        "goals": [
                            {
                                "id": f"email{stage}",
                                "action": "send_email",
                                "parameters": [
                                    {
                                        "name": "recipient",
                                        "value": {"kind": "literal", "value": "Wang"},
                                    },
                                    {
                                        "name": "content",
                                        "value": {
                                            "kind": "literal",
                                            "value": f"stage {stage}",
                                        },
                                    },
                                ],
                            }
                        ]
                    }
                }
                if role == "prediction":
                    result["evidence"] = [
                        {
                            "path": "/goals/0",
                            "source_id": message["source_id"],
                            "quote": text,
                        }
                    ]
            return SimpleNamespace(content=json.dumps(result), usage={}, cost=0)
        finally:
            with self.lock:
                self.completed.add(key)
                self.active -= 1


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2, 3])
@pytest.mark.parametrize("malformed", [False, True])
async def test_ready_requests_share_slots_and_resume_without_new_calls(
    monkeypatch, tmp_path, limit, malformed
):
    provider = Provider(gate=limit == 3, malformed=malformed)
    monkeypatch.setattr(llm_utils, "generate", provider)
    config = MetricsConfig(
        model=ModelProfile(model="offline", args={}),
        intent_request_concurrency=limit,
    )
    budget = RequestBudget(30)

    result = await asyncio.wait_for(
        evaluate_call(evidence(), config, tmp_path, budget), 8
    )

    assert provider.peak == limit
    assert provider.active == 0
    assert result["status"] == "complete"
    assert [row["stage"] for row in result["stages"]] == [0, 1, 2]
    assert [row["f1"] for row in result["stages"]] == [1, 1, 1]
    assert budget.used == 12 + malformed
    if limit == 3:
        assert provider.started.index((0, "backward")) < provider.started.index(
            (0, "forward")
        )
        assert provider.started.index((1, "gt")) < provider.started.index(
            (0, "forward")
        )
    previous_count = len(provider.started)
    resumed_budget = RequestBudget(30)
    assert await evaluate_call(evidence(), config, tmp_path, resumed_budget) == result
    assert len(provider.started) == previous_count
    assert resumed_budget.used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("use_default", [False, True])
async def test_zero_limit_starts_all_ready_requests_without_a_semaphore(
    monkeypatch, tmp_path, use_default
):
    provider = Provider(barrier=threading.Barrier(6))
    monkeypatch.setattr(llm_utils, "generate", provider)
    config = MetricsConfig(
        model=ModelProfile(model="offline", args={}),
        **({} if use_default else {"intent_request_concurrency": 0}),
    )
    budget = RequestBudget(12)

    result = await asyncio.wait_for(
        evaluate_call(evidence(), config, tmp_path, budget), 8
    )

    assert provider.peak == 6
    assert set(provider.started[:6]) == {
        (stage, role) for stage in range(3) for role in ("gt", "prediction")
    }
    assert result["status"] == "complete"
    assert [row["f1"] for row in result["stages"]] == [1, 1, 1]
    assert budget.used == 12


@pytest.mark.asyncio
async def test_failed_extraction_does_not_erase_other_stages(monkeypatch, tmp_path):
    provider = Provider(fail_stage=1)
    monkeypatch.setattr(llm_utils, "generate", provider)
    config = MetricsConfig(
        model=ModelProfile(model="offline", args={}),
        intent_request_concurrency=3,
    )

    result = await evaluate_call(evidence(), config, tmp_path, RequestBudget(30))

    assert result["status"] == "unavailable"
    assert [row["stage"] for row in result["stages"]] == [0, 1, 2]
    assert result["stages"][0]["f1"] == result["stages"][2]["f1"] == 1
    assert result["stages"][1]["f1"] is None
    assert (1, "backward") in provider.completed
    assert (1, "forward") not in provider.started
    assert provider.peak <= 3


@pytest.mark.asyncio
async def test_ready_direction_uses_identical_prompt_and_score_before_other_extraction():
    definition = IntentConfig(definition_set="gaia2")
    schema = definition.load_schema()
    from realbench.diagnostics.intent.io import digest

    document = {"goals": [{"id": "g", "action": "notify_user"}]}
    gt = {
        "id": "comparison",
        "status": "complete",
        "intent": document,
        "schema_sha256": digest(schema),
        "input": {"text": "Notify me.", "context": {}, "metadata": {}},
    }
    prediction = {
        **gt,
        "input": {"text": "Notify the caller.", "context": {}, "metadata": {}},
    }
    gt_ready = asyncio.Event()
    prompts = []

    class Judge:
        async def complete(self, prompt, schema):
            prompts.append(prompt)
            if "Backward:" in prompt and not gt_ready.is_set():
                gt_ready.set()
            return json.dumps(judgments(prompt))

    async def delayed_gt():
        await gt_ready.wait()
        return gt

    async def ready_prediction():
        return prediction

    kwargs = {
        "profile": definition.profile(),
        "model": Judge(),
        "model_config": ModelConfig(model="offline"),
        "schema": schema,
        "validation_profile": definition.validation(),
        "definition_metadata": definition.definition_metadata(),
    }
    jobs = (
        asyncio.create_task(delayed_gt()),
        asyncio.create_task(ready_prediction()),
    )
    pipelined = await asyncio.wait_for(
        evaluate(
            {"id": gt["id"], "input": gt["input"]},
            {"id": prediction["id"], "input": prediction["input"]},
            **kwargs,
            extractions=jobs,
        ),
        2,
    )
    pipeline_prompts = list(prompts)
    assert "Backward:" in prompts[0]
    prompts.clear()
    baseline = await evaluate(gt, prediction, **kwargs)
    assert sorted(prompts) == sorted(pipeline_prompts)
    assert pipelined == baseline


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_one", [False, True])
async def test_late_workers_hold_slots_and_queue_time_is_not_request_timeout(
    monkeypatch, tmp_path, cancel_one
):
    release = [threading.Event() for _ in range(3)]
    entered = [threading.Event() for _ in range(3)]
    fourth_entered = threading.Event()
    calls = []

    def generate(**kwargs):
        prompt = kwargs["messages"][0].content
        calls.append(prompt)
        if prompt.startswith("block"):
            index = int(prompt[5])
            entered[index].set()
            assert release[index].wait(5), "test did not release the worker"
        else:
            fourth_entered.set()
        return SimpleNamespace(content='{"ok":true}', usage={}, cost=0)

    monkeypatch.setattr(llm_utils, "generate", generate)
    config = MetricsConfig(timeout_seconds=0.1, model=ModelProfile(args={}))
    budget = RequestBudget(10)
    model = DiagnosticJsonModel(
        config, "prediction", tmp_path, budget, asyncio.Semaphore(3)
    )
    model.OUTER_TIMEOUT_GRACE_SECONDS = 0
    blocked = [asyncio.create_task(model.complete(f"block{i}", {})) for i in range(3)]
    queued = None
    try:
        async with asyncio.timeout(2):
            while not all(event.is_set() for event in entered):
                await asyncio.sleep(0.001)
        queued = asyncio.create_task(model.complete("fourth", {}))
        if cancel_one:
            blocked[0].cancel()
        results = await asyncio.gather(*blocked, return_exceptions=True)
        assert all(
            isinstance(
                result,
                asyncio.CancelledError if cancel_one and i == 0 else TimeoutError,
            )
            for i, result in enumerate(results)
        )
        await asyncio.sleep(0.15)
        assert not queued.done()
        assert not fourth_entered.is_set()
        assert len(calls) == budget.used == 3

        cancelled = asyncio.create_task(model.complete("cancelled-in-queue", {}))
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert len(calls) == 3

        release[0].set()
        assert await asyncio.wait_for(queued, 2) == '{"ok":true}'
        assert fourth_entered.is_set()
        assert len(calls) == budget.used == 4
    finally:
        for event in release:
            event.set()
        await asyncio.gather(
            *blocked,
            *([queued] if queued else []),
            *list(model._background_tasks),
            return_exceptions=True,
        )
    assert all(not model.cache_exists(f"block{i}", {}) for i in range(3))


@pytest.mark.parametrize("limit", [-1, -10])
def test_config_rejects_negative_request_limit(limit):
    with pytest.raises(ValidationError):
        MetricsConfig(intent_request_concurrency=limit)


@pytest.mark.parametrize("limit", [0, 1, 3, 4, 6, 12])
def test_config_accepts_nonnegative_request_limit(limit):
    assert (
        MetricsConfig(intent_request_concurrency=limit).intent_request_concurrency
        == limit
    )


def test_default_request_limit_is_unlimited():
    assert MetricsConfig().intent_request_concurrency == 0
