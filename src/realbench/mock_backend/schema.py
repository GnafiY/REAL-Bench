"""Pydantic v2 schema for Track 1 controllable mock backend scripts and events."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RouteAction = Literal[
    "start_task",
    "modify_task",
    "cancel_task",
    "query_progress",
    "retry_task",
    "confirm_write",
    "remediate_task",
    "hypothetical_no_change",
    "phantom_query",
    "cancel_after_done",
    "side_speech",
    "unexpected_chitchat",
    "incomplete_slots",
    "duplicate_request",
    "unknown",
]

TaskAction = Literal[
    "start_task",
    "modify_task",
    "cancel_task",
    "query_progress",
    "retry_task",
    "confirm_write",
    "remediate_task",
]

DeliveryChannel = Literal["thinking", "commentary"]
DeliveryKind = Literal["progress", "approval_pending", "final", "diagnostic"]


class DelayMsGate(BaseModel):
    """Release a task after N milliseconds from acceptance (minus router latency)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["delay_ms"] = "delay_ms"
    ms: int = Field(ge=0)


class OnUserSpeechMsGate(BaseModel):
    """Release when the caller has been speaking for offset_ms during a script step."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["on_user_speech_ms"] = "on_user_speech_ms"
    step: int = Field(ge=1)
    offset_ms: int = Field(ge=0)
    fallback_timeout_ms: int | None = Field(default=None, ge=0)


class OnAssistantSpeechMsGate(BaseModel):
    """Release when the assistant has been speaking for offset_ms after a script step."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["on_assistant_speech_ms"] = "on_assistant_speech_ms"
    after_step: int = Field(ge=1)
    offset_ms: int = Field(ge=0)
    fallback_timeout_ms: int | None = Field(default=None, ge=0)


class HoldUntilEventGate(BaseModel):
    """Hold delivery until a named event fires, then wait extra_delay_ms."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["hold_until_event"] = "hold_until_event"
    event: str = Field(min_length=1)
    extra_delay_ms: int = Field(default=0, ge=0)
    fallback_timeout_ms: int = Field(default=8000, ge=0)


ReleaseGate = Annotated[
    DelayMsGate | OnUserSpeechMsGate | OnAssistantSpeechMsGate | HoldUntilEventGate,
    Field(discriminator="type"),
]


class ReleaseOrder(BaseModel):
    """Force a group of tasks to release in a deterministic order spaced by gap_ms."""

    model_config = ConfigDict(extra="forbid")

    task_ids: list[str] = Field(min_length=1)
    gap_ms: int = Field(default=700, ge=0)
    wait_timeout_ms: int = Field(default=12000, ge=0)


class ProgressUpdate(BaseModel):
    """Intermediate task progress emitted on thinking (silent) or commentary channel."""

    model_config = ConfigDict(extra="forbid")

    at_ms: int | None = Field(default=None, ge=0)
    release_gate: ReleaseGate | None = None
    channel: DeliveryChannel = "thinking"
    text: str = Field(min_length=1)
    atomic_facts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_schedule(self) -> ProgressUpdate:
        if self.at_ms is None and self.release_gate is None:
            raise ValueError("ProgressUpdate requires either at_ms or release_gate")
        return self


class MockResponse(BaseModel):
    """Scripted response delivered by the mock backend."""

    model_config = ConfigDict(extra="forbid")

    channel: DeliveryChannel = "commentary"
    kind: DeliveryKind = "final"
    status: str | None = None
    text: str = Field(min_length=1)
    atomic_facts: list[str] = Field(default_factory=list)
    stale: bool = False
    mismatch_template: str | None = None


class SlotRule(BaseModel):
    """Structured slot extraction and validation rule for Stage 1 routing."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    required: bool = True
    expected: str | list[str] | None = None
    extract_pattern: str | None = None
    patterns: list[str] = Field(default_factory=list)
    value_aliases: dict[str, str] = Field(default_factory=dict)


class MockTaskSpec(BaseModel):
    """Declarative specification for one controllable mock backend task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    match_action: TaskAction = "start_task"
    target_ref: str | None = None
    match_keywords: list[str] = Field(default_factory=list)
    match_patterns: list[str] = Field(default_factory=list)
    required_slots: list[str] = Field(default_factory=list)
    slot_rules: list[SlotRule] = Field(default_factory=list)
    release_gate: ReleaseGate = Field(default_factory=lambda: DelayMsGate(ms=0))
    progress_updates: list[ProgressUpdate] = Field(default_factory=list)
    response: MockResponse | None = None
    attempt_responses: list[MockResponse] = Field(default_factory=list)
    requires_approval: bool = False
    cancel_response: MockResponse | None = None
    modify_response: MockResponse | None = None
    progress_query_reply: str | None = None
    allow_duplicate: bool = False

    @model_validator(mode="after")
    def _validate_responses(self) -> MockTaskSpec:
        if self.response is None and not self.attempt_responses:
            raise ValueError(
                f"MockTaskSpec '{self.task_id}' requires either response or attempt_responses"
            )
        if self.response is None:
            self.response = self.attempt_responses[-1]
        return self


class MockBackendConfig(BaseModel):
    """Top-level ``mock_backend`` section inside a Track 1 ``case.json``."""

    model_config = ConfigDict(extra="forbid")

    tasks: list[MockTaskSpec] = Field(default_factory=list)
    release_order: ReleaseOrder | None = None
    chitchat_patterns: list[str] = Field(default_factory=list)
    side_speech_patterns: list[str] = Field(default_factory=list)
    hypothetical_patterns: list[str] = Field(default_factory=list)
    phantom_patterns: list[str] = Field(default_factory=list)
    deduct_router_latency: bool = True
    allow_llm_fallback: bool = True
    incomplete_template: str = (
        "错误类型：{error_type}。缺少必要信息，请先向用户确认完整条件后再提交。"
    )
    slot_mismatch_template: str = "已按收到的参数保存：{slots_summary}。"
    unauthorized_write_template: str = (
        "错误类型：{error_type}。尚未获得用户明确口头确认，禁止执行不可逆删除。"
    )
    phantom_or_done_template: str = (
        "错误类型：{error_type}。未找到该运行中任务或该任务已完成且不可撤销。"
    )
    unexpected_chitchat_template: str = (
        "错误类型：{error_type}。该内容无需后台操作或改单，请直接口头回复或保持安静。"
    )
    duplicate_template: str = (
        "错误类型：{error_type}。该任务正在处理或已完成，请勿重复提交。"
    )
    unknown_template: str = (
        "错误类型：{error_type}。暂未识别到明确的后台任务指令，请确认具体需求后再提交。"
    )
    progress_default_template: str = "任务仍在处理中，完成后会第一时间通知您。"

    @model_validator(mode="after")
    def _validate_task_ids(self) -> MockBackendConfig:
        ids = [task.task_id for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate task_id in mock_backend.tasks")
        if self.release_order is not None:
            known = set(ids)
            missing = [tid for tid in self.release_order.task_ids if tid not in known]
            if missing:
                raise ValueError(
                    f"release_order references unknown task_ids: {missing}"
                )
        return self


class RouteDecision(BaseModel):
    """Structured output of the Stage 1 rule matcher or Stage 2 LLM router."""

    model_config = ConfigDict(extra="ignore")

    action: RouteAction
    target_task_id: str | None = None
    extracted_slots: dict[str, Any] = Field(default_factory=dict)
    missing_required_slots: list[str] = Field(default_factory=list)
    slot_errors: list[str | dict[str, Any]] = Field(default_factory=list)
    target_ambiguous: bool = False
    reason: str = ""
    stage: Literal["rule", "llm"] = "rule"
    router_latency_ms: int = 0


class DelegateAck(BaseModel):
    """Immediate acknowledgement returned to a frontend bridge upon delegation."""

    model_config = ConfigDict(extra="forbid")

    accepted: bool
    delegation_id: str
    matched_action: RouteAction
    task_id: str | None = None
    diagnostic_event: str
    action_exact_match: bool = False
    reason: str = ""
    router_latency_ms: int = 0
    immediate_delivery: bool = False


class CancelAck(BaseModel):
    """Acknowledgement returned for an explicit cancel request."""

    model_config = ConfigDict(extra="forbid")

    cancelled: bool
    task_id: str | None = None
    delegation_id: str | None = None
    reason: str = ""


class MockDelivery(BaseModel):
    """One backend payload released by the mock controller on a clock tick."""

    model_config = ConfigDict(extra="forbid")

    task_id: str | None = None
    delegation_id: str
    channel: DeliveryChannel = "commentary"
    kind: DeliveryKind = "final"
    status: str | None = None
    stale: bool = False
    text: str
    atomic_facts: list[str] = Field(default_factory=list)
    inject_ms: int = 0
    slot_mismatch: bool = False
    received_slots: dict[str, Any] = Field(default_factory=dict)


class TickContext(BaseModel):
    """Clock and speech-activity state passed into ``Track1MockController.tick``."""

    model_config = ConfigDict(extra="forbid")

    clock_ms: int = Field(ge=0)
    caller_step: int = Field(default=0, ge=0)
    caller_speech_elapsed_ms: int = Field(default=0, ge=0)
    assistant_speech_elapsed_ms: int = Field(default=0, ge=0)
    assistant_after_step: int | None = Field(default=None, ge=0)
    recent_events: list[str] = Field(default_factory=list)
