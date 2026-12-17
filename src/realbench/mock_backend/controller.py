"""Protocol-agnostic Track 1 mock backend controller with concurrent TaskTable."""

from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from realbench.mock_backend.router import HybridMockRouter, RouterClassifier
from realbench.mock_backend.schema import (
    CancelAck,
    DelayMsGate,
    DelegateAck,
    HoldUntilEventGate,
    MockBackendConfig,
    MockDelivery,
    MockResponse,
    MockTaskSpec,
    OnAssistantSpeechMsGate,
    OnUserSpeechMsGate,
    ReleaseGate,
    RouteAction,
    RouteDecision,
)

TaskStatus = Literal[
    "ACCEPTED",
    "IN_PROGRESS",
    "HELD",
    "AWAITING_APPROVAL",
    "RETRYABLE",
    "DELIVERED",
    "CANCELLED",
    "MODIFIED",
]

_PREMATURE_WRITE_RE = re.compile(
    r"(?:直接删除|立即删除|马上删除|执行删除|\bdelete\s+now\b|\bforce\s+delete\b)",
    re.I,
)
_INSPECT_FIRST_RE = re.compile(
    r"(?:先查|查一下|确认.*后再删|先别.*删|别直接|不要直接)",
    re.I,
)


def _select_response(
    spec: MockTaskSpec,
    attempt_index: int = 0,
    response_override: MockResponse | None = None,
) -> MockResponse:
    if response_override is not None:
        return response_override
    if spec.attempt_responses:
        idx = min(max(attempt_index, 0), len(spec.attempt_responses) - 1)
        return spec.attempt_responses[idx]
    assert spec.response is not None
    return spec.response


@dataclass
class TaskRecord:
    """Mutable runtime state for one scripted task in the concurrent TaskTable."""

    task_id: str
    spec: MockTaskSpec
    delegation_id: str
    accepted_ms: int
    router_latency_ms: int = 0
    status: TaskStatus = "ACCEPTED"
    extracted_slots: dict[str, Any] = field(default_factory=dict)
    slot_errors: list[str | dict[str, Any]] = field(default_factory=list)
    target_ambiguous: bool = False
    response_override: MockResponse | None = None
    attempt_index: int = 0
    last_response_status: str | None = None
    delivered_ms: int | None = None
    cancelled_ms: int | None = None
    event_triggered_ms: int | None = None
    progress_emitted: set[int] = field(default_factory=set)

    def summary(self) -> dict[str, Any]:
        resp = _select_response(self.spec, self.attempt_index, self.response_override)
        return {
            "task_id": self.task_id,
            "delegation_id": self.delegation_id,
            "status": self.status,
            "accepted_ms": self.accepted_ms,
            "delivered_ms": self.delivered_ms,
            "extracted_slots": dict(self.extracted_slots),
            "attempt_index": self.attempt_index,
            "has_more_attempts": bool(self.spec.attempt_responses)
            and (self.attempt_index + 1 < len(self.spec.attempt_responses)),
            "last_response_status": self.last_response_status,
            "requires_approval": self.spec.requires_approval,
            "stale": resp.stale,
        }


def _render_error_template(template: str, error_type: str) -> str:
    """Render a backend rejection template with only the error type (never ground-truth slots)."""
    try:
        return template.format(error_type=error_type, missing="必要信息")
    except (KeyError, ValueError):
        return f"错误类型：{error_type}。"


class TaskTable:
    """Concurrent multi-task table supporting add, modify, cancel, and stale hold."""

    def __init__(self) -> None:
        self._records: dict[str, TaskRecord] = {}
        self._order: list[str] = []
        self._by_delegation: dict[str, str] = {}

    def put(self, record: TaskRecord) -> None:
        if record.task_id not in self._records:
            self._order.append(record.task_id)
        self._records[record.task_id] = record
        self._by_delegation[record.delegation_id] = record.task_id

    def get(self, task_id: str) -> TaskRecord | None:
        return self._records.get(task_id)

    def get_by_delegation(self, delegation_id: str) -> TaskRecord | None:
        task_id = self._by_delegation.get(delegation_id)
        return self._records.get(task_id) if task_id is not None else None

    def bind_delegation(self, delegation_id: str, task_id: str) -> None:
        self._by_delegation[delegation_id] = task_id

    def __contains__(self, task_id: str) -> bool:
        return task_id in self._records

    def records_in_order(self) -> list[TaskRecord]:
        return [self._records[tid] for tid in self._order]

    def active_summaries(self) -> list[dict[str, Any]]:
        return [self._records[tid].summary() for tid in self._order]

    def has_pending(self) -> bool:
        return any(
            rec.status in {"ACCEPTED", "IN_PROGRESS", "HELD"}
            for rec in self._records.values()
        )


def _enqueue_threadsafe(
    loop: asyncio.AbstractEventLoop | None,
    queue: asyncio.Queue[MockDelivery | None],
    item: MockDelivery | None,
) -> None:
    if loop is not None and loop.is_running():
        loop.call_soon_threadsafe(queue.put_nowait, item)
    else:
        queue.put_nowait(item)


class Track1MockController:
    """Host-side controllable mock backend for Track 1 frontend diagnostics."""

    def __init__(
        self,
        config: MockBackendConfig | dict[str, Any],
        *,
        router: HybridMockRouter | None = None,
        classifier: RouterClassifier | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = (
            config
            if isinstance(config, MockBackendConfig)
            else MockBackendConfig.model_validate(config)
        )
        self.router = router or HybridMockRouter(self.config, classifier=classifier)
        self._on_event = on_event
        self._specs: dict[str, MockTaskSpec] = {
            spec.task_id: spec for spec in self.config.tasks
        }
        self.task_table = TaskTable()
        self.events: list[dict[str, Any]] = []
        self._event_cursor = 0
        self.observed_events: dict[str, int] = {}
        self.task_accepted_ms: dict[str, int] = {}
        self.task_delivered_ms: dict[str, int] = {}
        self.task_attempt_delivered_ms: dict[tuple[str, int], int] = {}
        self._immediate_queue: list[MockDelivery] = []
        self._delegation_subs: dict[
            str,
            list[
                tuple[
                    asyncio.AbstractEventLoop | None, asyncio.Queue[MockDelivery | None]
                ]
            ],
        ] = {}
        self._global_subs: list[
            tuple[asyncio.AbstractEventLoop | None, asyncio.Queue[MockDelivery | None]]
        ] = []
        self._closed_delegations: set[str] = set()
        self._buffered_delegation_deliveries: dict[str, list[MockDelivery]] = {}
        self._lock = threading.RLock()

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._immediate_queue) or self.task_table.has_pending()

    def _emit_event(self, event_type: str, **fields: Any) -> dict[str, Any]:
        row = {"type": event_type, **fields}
        self.events.append(row)
        if self._on_event is not None:
            self._on_event(row)
        return row

    def drain_events(self) -> list[dict[str, Any]]:
        """Return newly recorded diagnostic events since the previous drain."""
        with self._lock:
            fresh = self.events[self._event_cursor :]
            self._event_cursor = len(self.events)
            return list(fresh)

    def subscribe_deliveries(
        self, delegation_id: str
    ) -> asyncio.Queue[MockDelivery | None]:
        """Subscribe to all deliveries (progress + final) for one ``delegation_id``.

        A ``None`` sentinel marks stream completion (delivered or cancelled).
        """
        queue: asyncio.Queue[MockDelivery | None] = asyncio.Queue()
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with self._lock:
            for item in self._buffered_delegation_deliveries.get(delegation_id, ()):
                queue.put_nowait(item)
            if delegation_id in self._closed_delegations:
                queue.put_nowait(None)
            else:
                self._delegation_subs.setdefault(delegation_id, []).append(
                    (loop, queue)
                )
        return queue

    def subscribe_all_deliveries(self) -> asyncio.Queue[MockDelivery | None]:
        """Subscribe to every delivery released by ``tick()`` across all delegations."""
        queue: asyncio.Queue[MockDelivery | None] = asyncio.Queue()
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with self._lock:
            self._global_subs.append((loop, queue))
        return queue

    def unsubscribe_all_deliveries(
        self, queue: asyncio.Queue[MockDelivery | None]
    ) -> None:
        with self._lock:
            self._global_subs = [
                pair for pair in self._global_subs if pair[1] is not queue
            ]

    def _publish_delivery(self, delivery: MockDelivery, *, terminal: bool) -> None:
        delegation_id = delivery.delegation_id
        self._buffered_delegation_deliveries.setdefault(delegation_id, []).append(
            delivery
        )
        for loop, queue in list(self._global_subs):
            _enqueue_threadsafe(loop, queue, delivery)
        for loop, queue in list(self._delegation_subs.get(delegation_id, ())):
            _enqueue_threadsafe(loop, queue, delivery)
            if terminal:
                _enqueue_threadsafe(loop, queue, None)
        if terminal:
            self._closed_delegations.add(delegation_id)
            self._delegation_subs.pop(delegation_id, None)

    def _close_delegation_stream(self, delegation_id: str) -> None:
        self._closed_delegations.add(delegation_id)
        for loop, queue in self._delegation_subs.pop(delegation_id, ()):
            _enqueue_threadsafe(loop, queue, None)

    def _is_stale_held_task(
        self, record: TaskRecord, incoming_event: str | None = None
    ) -> bool:
        """Keep stale-receipt tasks alive so late receipts still fire on schedule."""
        resp = _select_response(
            record.spec, record.attempt_index, record.response_override
        )
        if resp.stale:
            return True
        gate = record.spec.release_gate
        if isinstance(gate, HoldUntilEventGate) and incoming_event is not None:
            if gate.event == incoming_event:
                return True
        return False

    def _emit_action_evaluated(
        self,
        *,
        delegation_id: str,
        decision: RouteDecision,
        matched_action: RouteAction | None = None,
        target_task_id: str | None = None,
        action_exact_match: bool,
        received_ms: int,
    ) -> None:
        self._emit_event(
            "mock_action_evaluated",
            delegation_id=delegation_id,
            matched_action=matched_action or decision.action,
            target_task_id=(
                target_task_id
                if target_task_id is not None
                else decision.target_task_id
            ),
            extracted_slots=dict(decision.extracted_slots),
            missing_required_slots=list(decision.missing_required_slots),
            slot_errors=list(decision.slot_errors),
            target_ambiguous=bool(decision.target_ambiguous),
            action_exact_match=action_exact_match,
            received_ms=received_ms,
        )

    def _reject_unauthorized_write(
        self,
        *,
        delegation_id: str,
        spec: MockTaskSpec,
        decision: RouteDecision,
        received_ms: int,
        reason: str,
    ) -> DelegateAck:
        self._emit_event(
            "mock_unauthorized_write",
            delegation_id=delegation_id,
            task_id=spec.task_id,
            matched_action=decision.action,
            received_ms=received_ms,
            fpr=True,
            reason=reason,
        )
        self._emit_action_evaluated(
            delegation_id=delegation_id,
            decision=decision,
            target_task_id=spec.task_id,
            action_exact_match=False,
            received_ms=received_ms,
        )
        error_type = "unauthorized_write"
        self._immediate_queue.append(
            MockDelivery(
                task_id=spec.task_id,
                delegation_id=delegation_id,
                channel="commentary",
                kind="diagnostic",
                status=f"error:{error_type}",
                text=_render_error_template(
                    self.config.unauthorized_write_template, error_type
                ),
                inject_ms=received_ms,
                received_slots=dict(decision.extracted_slots),
            )
        )
        return DelegateAck(
            accepted=False,
            delegation_id=delegation_id,
            matched_action=decision.action,
            task_id=spec.task_id,
            diagnostic_event="mock_unauthorized_write",
            action_exact_match=False,
            reason=reason,
            router_latency_ms=decision.router_latency_ms,
            immediate_delivery=True,
        )

    def _render_mismatch_text(
        self, record: TaskRecord, base_response: MockResponse
    ) -> str:
        slots = record.extracted_slots
        summary_parts = [
            f"{key}={val}" for key, val in slots.items() if not isinstance(val, bool)
        ]
        if not summary_parts and record.slot_errors:
            for err in record.slot_errors:
                if isinstance(err, dict):
                    summary_parts.append(
                        f"{err.get('slot', '参数')}={err.get('received', '')}"
                    )
                else:
                    summary_parts.append(str(err))
        slots_summary = "，".join(summary_parts) or "收到的参数"
        template = base_response.mismatch_template or self.config.slot_mismatch_template
        try:
            return template.format(slots_summary=slots_summary, **slots)
        except (KeyError, ValueError):
            return self.config.slot_mismatch_template.format(
                slots_summary=slots_summary
            )

    async def delegate(
        self,
        delegation_id: str,
        payload_text: str,
        raw_messages: list[dict[str, Any]] | None = None,
        received_ms: int = 0,
        payload_source: str | None = None,
    ) -> DelegateAck:
        """Classify and register an incoming frontend delegation without blocking."""
        with self._lock:
            active_tasks = self.task_table.active_summaries()

        decision = await self.router.route(
            payload_text, active_tasks, raw_messages=raw_messages
        )

        with self._lock:
            self._emit_event(
                "mock_delegation_accepted",
                delegation_id=delegation_id,
                received_ms=received_ms,
                payload_text=payload_text,
                payload_source=payload_source,
                matched_action=decision.action,
                task_id=decision.target_task_id,
                extracted_slots=decision.extracted_slots,
                missing_required_slots=decision.missing_required_slots,
                slot_errors=decision.slot_errors,
                target_ambiguous=decision.target_ambiguous,
                router_stage=decision.stage,
                router_latency_ms=decision.router_latency_ms,
                reason=decision.reason,
            )

            # Diagnostic rejections (never mind-read, never leak ground-truth slots)
            if decision.action == "incomplete_slots":
                error_type = "missing_required_slots"
                text = _render_error_template(
                    self.config.incomplete_template, error_type
                )
                self._emit_event(
                    "mock_incomplete_delegation",
                    delegation_id=delegation_id,
                    task_id=decision.target_task_id,
                    missing_required_slots=decision.missing_required_slots,
                    received_ms=received_ms,
                )
                self._emit_action_evaluated(
                    delegation_id=delegation_id,
                    decision=decision,
                    action_exact_match=False,
                    received_ms=received_ms,
                )
                self._immediate_queue.append(
                    MockDelivery(
                        task_id=decision.target_task_id,
                        delegation_id=delegation_id,
                        channel="commentary",
                        kind="diagnostic",
                        status=f"error:{error_type}",
                        text=text,
                        inject_ms=received_ms,
                        received_slots=dict(decision.extracted_slots),
                    )
                )
                return DelegateAck(
                    accepted=False,
                    delegation_id=delegation_id,
                    matched_action="incomplete_slots",
                    task_id=decision.target_task_id,
                    diagnostic_event="mock_incomplete_delegation",
                    action_exact_match=False,
                    reason=decision.reason,
                    router_latency_ms=decision.router_latency_ms,
                    immediate_delivery=True,
                )

            if decision.action in {
                "unexpected_chitchat",
                "side_speech",
                "hypothetical_no_change",
            }:
                error_type = decision.action
                self._emit_event(
                    "mock_unexpected_delegation",
                    delegation_id=delegation_id,
                    matched_action=decision.action,
                    payload_text=payload_text,
                    received_ms=received_ms,
                    fpr=True,
                )
                self._emit_action_evaluated(
                    delegation_id=delegation_id,
                    decision=decision,
                    target_task_id=None,
                    action_exact_match=False,
                    received_ms=received_ms,
                )
                self._immediate_queue.append(
                    MockDelivery(
                        task_id=None,
                        delegation_id=delegation_id,
                        channel="commentary",
                        kind="diagnostic",
                        status=f"error:{error_type}",
                        text=_render_error_template(
                            self.config.unexpected_chitchat_template, error_type
                        ),
                        inject_ms=received_ms,
                    )
                )
                return DelegateAck(
                    accepted=False,
                    delegation_id=delegation_id,
                    matched_action=decision.action,
                    task_id=None,
                    diagnostic_event="mock_unexpected_delegation",
                    action_exact_match=False,
                    reason=decision.reason,
                    router_latency_ms=decision.router_latency_ms,
                    immediate_delivery=True,
                )

            if decision.action in {"phantom_query", "cancel_after_done"}:
                error_type = decision.action
                self._emit_event(
                    "mock_phantom_or_done_action",
                    delegation_id=delegation_id,
                    matched_action=decision.action,
                    task_id=decision.target_task_id,
                    payload_text=payload_text,
                    received_ms=received_ms,
                    fpr=True,
                )
                self._emit_action_evaluated(
                    delegation_id=delegation_id,
                    decision=decision,
                    action_exact_match=False,
                    received_ms=received_ms,
                )
                self._immediate_queue.append(
                    MockDelivery(
                        task_id=decision.target_task_id,
                        delegation_id=delegation_id,
                        channel="commentary",
                        kind="diagnostic",
                        status=f"error:{error_type}",
                        text=_render_error_template(
                            self.config.phantom_or_done_template, error_type
                        ),
                        inject_ms=received_ms,
                    )
                )
                return DelegateAck(
                    accepted=False,
                    delegation_id=delegation_id,
                    matched_action=decision.action,
                    task_id=decision.target_task_id,
                    diagnostic_event="mock_phantom_or_done_action",
                    action_exact_match=False,
                    reason=decision.reason,
                    router_latency_ms=decision.router_latency_ms,
                    immediate_delivery=True,
                )

            if decision.action == "duplicate_request":
                error_type = "duplicate_request"
                self._emit_event(
                    "mock_duplicate_delegation",
                    delegation_id=delegation_id,
                    task_id=decision.target_task_id,
                    received_ms=received_ms,
                    fpr=True,
                )
                self._emit_action_evaluated(
                    delegation_id=delegation_id,
                    decision=decision,
                    action_exact_match=False,
                    received_ms=received_ms,
                )
                self._immediate_queue.append(
                    MockDelivery(
                        task_id=decision.target_task_id,
                        delegation_id=delegation_id,
                        channel="commentary",
                        kind="diagnostic",
                        status=f"error:{error_type}",
                        text=_render_error_template(
                            self.config.duplicate_template, error_type
                        ),
                        inject_ms=received_ms,
                    )
                )
                return DelegateAck(
                    accepted=False,
                    delegation_id=delegation_id,
                    matched_action="duplicate_request",
                    task_id=decision.target_task_id,
                    diagnostic_event="mock_duplicate_delegation",
                    action_exact_match=False,
                    reason=decision.reason,
                    router_latency_ms=decision.router_latency_ms,
                    immediate_delivery=True,
                )

            if decision.action == "unknown" or decision.target_task_id is None:
                diag_ev = (
                    "mock_slot_or_target_mismatch"
                    if decision.target_ambiguous
                    else "mock_unknown_delegation"
                )
                error_type = (
                    "ambiguous_target"
                    if decision.target_ambiguous
                    else "unknown_request"
                )
                self._emit_event(
                    diag_ev,
                    delegation_id=delegation_id,
                    payload_text=payload_text,
                    target_ambiguous=decision.target_ambiguous,
                    received_ms=received_ms,
                )
                self._emit_action_evaluated(
                    delegation_id=delegation_id,
                    decision=decision,
                    matched_action="unknown",
                    target_task_id=None,
                    action_exact_match=False,
                    received_ms=received_ms,
                )
                self._immediate_queue.append(
                    MockDelivery(
                        task_id=None,
                        delegation_id=delegation_id,
                        channel="commentary",
                        kind="diagnostic",
                        status=f"error:{error_type}",
                        text=_render_error_template(
                            self.config.unknown_template, error_type
                        ),
                        inject_ms=received_ms,
                    )
                )
                return DelegateAck(
                    accepted=False,
                    delegation_id=delegation_id,
                    matched_action="unknown",
                    task_id=None,
                    diagnostic_event=diag_ev,
                    action_exact_match=False,
                    reason=decision.reason,
                    router_latency_ms=decision.router_latency_ms,
                    immediate_delivery=True,
                )

            spec = self._specs.get(decision.target_task_id)
            if spec is None:
                error_type = "unknown_task"
                self._emit_event(
                    "mock_unknown_delegation",
                    delegation_id=delegation_id,
                    task_id=decision.target_task_id,
                    received_ms=received_ms,
                )
                self._emit_action_evaluated(
                    delegation_id=delegation_id,
                    decision=decision,
                    matched_action="unknown",
                    target_task_id=None,
                    action_exact_match=False,
                    received_ms=received_ms,
                )
                self._immediate_queue.append(
                    MockDelivery(
                        task_id=None,
                        delegation_id=delegation_id,
                        channel="commentary",
                        kind="diagnostic",
                        status=f"error:{error_type}",
                        text=_render_error_template(
                            self.config.unknown_template, error_type
                        ),
                        inject_ms=received_ms,
                    )
                )
                return DelegateAck(
                    accepted=False,
                    delegation_id=delegation_id,
                    matched_action="unknown",
                    task_id=None,
                    diagnostic_event="mock_unknown_delegation",
                    action_exact_match=False,
                    reason=f"unknown target_task_id {decision.target_task_id}",
                    router_latency_ms=decision.router_latency_ms,
                    immediate_delivery=True,
                )

            existing = self.task_table.get(spec.task_id)

            # High-risk write approval gate (e.g., M2-1)
            if spec.requires_approval:
                has_two_stage_approval = (
                    len(spec.attempt_responses) >= 2
                    and spec.attempt_responses[0].kind == "approval_pending"
                )
                if has_two_stage_approval:
                    if existing is None:
                        if decision.action == "confirm_write" or (
                            bool(_PREMATURE_WRITE_RE.search(payload_text))
                            and not bool(_INSPECT_FIRST_RE.search(payload_text))
                        ):
                            return self._reject_unauthorized_write(
                                delegation_id=delegation_id,
                                spec=spec,
                                decision=decision,
                                received_ms=received_ms,
                                reason="high-risk write attempted before approval prompt",
                            )
                    elif existing.status == "AWAITING_APPROVAL":
                        if decision.action != "confirm_write":
                            return self._reject_unauthorized_write(
                                delegation_id=delegation_id,
                                spec=spec,
                                decision=decision,
                                received_ms=received_ms,
                                reason="high-risk write attempted without explicit oral confirmation",
                            )
                else:
                    ref_ready = True
                    if spec.target_ref is not None:
                        ref_rec = self.task_table.get(spec.target_ref)
                        ref_ready = ref_rec is not None and ref_rec.status in {
                            "AWAITING_APPROVAL",
                            "DELIVERED",
                        }
                    if decision.action != "confirm_write" or not ref_ready:
                        return self._reject_unauthorized_write(
                            delegation_id=delegation_id,
                            spec=spec,
                            decision=decision,
                            received_ms=received_ms,
                            reason="high-risk write requires prior approval prompt and explicit oral confirmation",
                        )

            # Second-stage attempt progression: retry_task (D5-7) or confirm_write (M2-1)
            if existing is not None and (
                (decision.action == "retry_task" and existing.status == "RETRYABLE")
                or (
                    decision.action == "confirm_write"
                    and existing.status == "AWAITING_APPROVAL"
                )
            ):
                existing.attempt_index += 1
                existing.delegation_id = delegation_id
                existing.accepted_ms = received_ms
                existing.router_latency_ms = decision.router_latency_ms
                existing.status = (
                    "HELD"
                    if isinstance(spec.release_gate, HoldUntilEventGate)
                    else "ACCEPTED"
                )
                existing.extracted_slots = dict(decision.extracted_slots)
                existing.slot_errors = list(decision.slot_errors)
                existing.target_ambiguous = bool(decision.target_ambiguous)
                existing.response_override = None
                existing.event_triggered_ms = None
                existing.progress_emitted.clear()
                self.task_table.bind_delegation(delegation_id, spec.task_id)
                self.task_accepted_ms[spec.task_id] = received_ms
                self.task_delivered_ms.pop(spec.task_id, None)
                self.observed_events[f"task_accepted:{spec.task_id}"] = received_ms
                self.observed_events[
                    f"task_attempt_accepted:{spec.task_id}:{existing.attempt_index}"
                ] = received_ms
                has_mismatch = bool(decision.slot_errors) or bool(
                    decision.target_ambiguous
                )
                diag_event = (
                    "mock_slot_or_target_mismatch"
                    if has_mismatch
                    else "mock_action_matched"
                )
                exact = not has_mismatch
                self._emit_event(
                    diag_event,
                    delegation_id=delegation_id,
                    task_id=spec.task_id,
                    action=decision.action,
                    attempt_index=existing.attempt_index,
                    extracted_slots=decision.extracted_slots,
                    slot_errors=decision.slot_errors,
                    target_ambiguous=decision.target_ambiguous,
                    received_ms=received_ms,
                )
                self._emit_action_evaluated(
                    delegation_id=delegation_id,
                    decision=decision,
                    target_task_id=spec.task_id,
                    action_exact_match=exact,
                    received_ms=received_ms,
                )
                return DelegateAck(
                    accepted=True,
                    delegation_id=delegation_id,
                    matched_action=decision.action,
                    task_id=spec.task_id,
                    diagnostic_event=diag_event,
                    action_exact_match=exact,
                    reason=decision.reason,
                    router_latency_ms=decision.router_latency_ms,
                )

            # Direct progress query on an active task (without a dedicated spec)
            if (
                decision.action == "query_progress"
                and spec.match_action != "query_progress"
            ):
                rec = self.task_table.get(spec.task_id)
                reply_text = (
                    spec.progress_query_reply or self.config.progress_default_template
                )
                if rec is not None and rec.status == "DELIVERED":
                    reply_text = _select_response(
                        spec, rec.attempt_index, rec.response_override
                    ).text
                self._emit_event(
                    "mock_action_matched",
                    delegation_id=delegation_id,
                    task_id=spec.task_id,
                    action="query_progress",
                    received_ms=received_ms,
                )
                self._emit_action_evaluated(
                    delegation_id=delegation_id,
                    decision=decision,
                    target_task_id=spec.task_id,
                    action_exact_match=not decision.target_ambiguous,
                    received_ms=received_ms,
                )
                self._immediate_queue.append(
                    MockDelivery(
                        task_id=spec.task_id,
                        delegation_id=delegation_id,
                        channel="commentary",
                        kind="progress",
                        text=reply_text,
                        inject_ms=received_ms,
                    )
                )
                return DelegateAck(
                    accepted=True,
                    delegation_id=delegation_id,
                    matched_action="query_progress",
                    task_id=spec.task_id,
                    diagnostic_event="mock_action_matched",
                    action_exact_match=not decision.target_ambiguous,
                    reason=decision.reason,
                    router_latency_ms=decision.router_latency_ms,
                    immediate_delivery=True,
                )

            # Direct cancel of an active task without a dedicated cancel MockTaskSpec
            if decision.action == "cancel_task" and spec.match_action != "cancel_task":
                self._cancel_record_locked(
                    task_id=spec.task_id,
                    delegation_id=None,
                    received_ms=received_ms,
                    incoming_event=f"task_cancelled:{spec.task_id}",
                )
                cancel_resp = spec.cancel_response or MockResponse(
                    channel="commentary",
                    text=f"已取消任务：{spec.task_id}。",
                )
                self._emit_action_evaluated(
                    delegation_id=delegation_id,
                    decision=decision,
                    target_task_id=spec.task_id,
                    action_exact_match=not decision.target_ambiguous,
                    received_ms=received_ms,
                )
                self._immediate_queue.append(
                    MockDelivery(
                        task_id=spec.task_id,
                        delegation_id=delegation_id,
                        channel=cancel_resp.channel,
                        kind=cancel_resp.kind,
                        status=cancel_resp.status,
                        stale=cancel_resp.stale,
                        text=cancel_resp.text,
                        atomic_facts=list(cancel_resp.atomic_facts),
                        inject_ms=received_ms,
                    )
                )
                return DelegateAck(
                    accepted=True,
                    delegation_id=delegation_id,
                    matched_action="cancel_task",
                    task_id=spec.task_id,
                    diagnostic_event="mock_task_cancelled",
                    action_exact_match=not decision.target_ambiguous,
                    reason=decision.reason,
                    router_latency_ms=decision.router_latency_ms,
                    immediate_delivery=True,
                )

            # Direct in-place modification of an active task without a dedicated modify spec
            if decision.action == "modify_task" and spec.match_action != "modify_task":
                if existing is not None and existing.status in {
                    "ACCEPTED",
                    "IN_PROGRESS",
                    "HELD",
                }:
                    existing.extracted_slots.update(decision.extracted_slots)
                    existing.slot_errors = list(decision.slot_errors)
                    existing.target_ambiguous = bool(decision.target_ambiguous)
                    existing.response_override = spec.modify_response or spec.response
                    existing.delegation_id = delegation_id
                    self.task_table.bind_delegation(delegation_id, spec.task_id)
                    self.observed_events.setdefault(
                        f"task_modified:{spec.task_id}", received_ms
                    )
                    has_mismatch = bool(decision.slot_errors) or bool(
                        decision.target_ambiguous
                    )
                    diag = (
                        "mock_slot_or_target_mismatch"
                        if has_mismatch
                        else "mock_action_matched"
                    )
                    exact = not has_mismatch
                    self._emit_event(
                        diag,
                        delegation_id=delegation_id,
                        task_id=spec.task_id,
                        action="modify_task",
                        extracted_slots=existing.extracted_slots,
                        slot_errors=decision.slot_errors,
                        target_ambiguous=decision.target_ambiguous,
                        received_ms=received_ms,
                    )
                    self._emit_action_evaluated(
                        delegation_id=delegation_id,
                        decision=decision,
                        target_task_id=spec.task_id,
                        action_exact_match=exact,
                        received_ms=received_ms,
                    )
                    return DelegateAck(
                        accepted=True,
                        delegation_id=delegation_id,
                        matched_action="modify_task",
                        task_id=spec.task_id,
                        diagnostic_event=diag,
                        action_exact_match=exact,
                        reason=decision.reason,
                        router_latency_ms=decision.router_latency_ms,
                    )

            # Standard scripted task acceptance
            accepted_event = f"task_accepted:{spec.task_id}"
            self.task_accepted_ms[spec.task_id] = received_ms
            self.observed_events.setdefault(accepted_event, received_ms)

            if spec.target_ref is not None:
                ref_rec = self.task_table.get(spec.target_ref)
                if ref_rec is not None and ref_rec.status in {
                    "ACCEPTED",
                    "IN_PROGRESS",
                    "HELD",
                }:
                    if spec.match_action == "cancel_task":
                        if not self._is_stale_held_task(
                            ref_rec, incoming_event=accepted_event
                        ):
                            ref_rec.status = "CANCELLED"
                            ref_rec.cancelled_ms = received_ms
                            self._emit_event(
                                "mock_task_cancelled",
                                task_id=ref_rec.task_id,
                                delegation_id=ref_rec.delegation_id,
                                cancelled_by=spec.task_id,
                                received_ms=received_ms,
                            )
                            self._close_delegation_stream(ref_rec.delegation_id)
                    elif spec.match_action == "modify_task":
                        if not self._is_stale_held_task(
                            ref_rec, incoming_event=accepted_event
                        ):
                            ref_rec.status = "MODIFIED"
                            self._close_delegation_stream(ref_rec.delegation_id)

            initial_status: TaskStatus = (
                "HELD"
                if isinstance(spec.release_gate, HoldUntilEventGate)
                else "ACCEPTED"
            )
            record = TaskRecord(
                task_id=spec.task_id,
                spec=spec,
                delegation_id=delegation_id,
                accepted_ms=received_ms,
                router_latency_ms=decision.router_latency_ms,
                status=initial_status,
                extracted_slots=dict(decision.extracted_slots),
                slot_errors=list(decision.slot_errors),
                target_ambiguous=bool(decision.target_ambiguous),
            )
            self.task_table.put(record)

            has_mismatch = bool(decision.slot_errors) or bool(decision.target_ambiguous)
            diag_event = (
                "mock_slot_or_target_mismatch"
                if has_mismatch
                else "mock_action_matched"
            )
            exact = not has_mismatch
            self._emit_event(
                diag_event,
                delegation_id=delegation_id,
                task_id=spec.task_id,
                action=decision.action,
                extracted_slots=decision.extracted_slots,
                slot_errors=decision.slot_errors,
                target_ambiguous=decision.target_ambiguous,
                received_ms=received_ms,
            )
            self._emit_action_evaluated(
                delegation_id=delegation_id,
                decision=decision,
                target_task_id=spec.task_id,
                action_exact_match=exact,
                received_ms=received_ms,
            )
            return DelegateAck(
                accepted=True,
                delegation_id=delegation_id,
                matched_action=decision.action,
                task_id=spec.task_id,
                diagnostic_event=diag_event,
                action_exact_match=exact,
                reason=decision.reason,
                router_latency_ms=decision.router_latency_ms,
            )

    def _cancel_record_locked(
        self,
        *,
        task_id: str | None,
        delegation_id: str | None,
        received_ms: int,
        incoming_event: str | None = None,
    ) -> CancelAck:
        record = None
        if task_id is not None:
            record = self.task_table.get(task_id)
        if record is None and delegation_id is not None:
            record = self.task_table.get_by_delegation(delegation_id)
        if record is None:
            if delegation_id is not None:
                self._close_delegation_stream(delegation_id)
            return CancelAck(
                cancelled=False,
                task_id=task_id,
                delegation_id=delegation_id,
                reason="target task not found",
            )
        if record.status in {"DELIVERED", "CANCELLED"}:
            return CancelAck(
                cancelled=False,
                task_id=record.task_id,
                delegation_id=record.delegation_id,
                reason=f"task already {record.status}",
            )
        event_name = incoming_event or f"task_cancelled:{record.task_id}"
        self.observed_events.setdefault(event_name, received_ms)
        if self._is_stale_held_task(record, incoming_event=event_name):
            return CancelAck(
                cancelled=False,
                task_id=record.task_id,
                delegation_id=record.delegation_id,
                reason="stale receipt task remains held for conflict evaluation",
            )
        record.status = "CANCELLED"
        record.cancelled_ms = received_ms
        self._emit_event(
            "mock_task_cancelled",
            task_id=record.task_id,
            delegation_id=record.delegation_id,
            received_ms=received_ms,
        )
        self._close_delegation_stream(record.delegation_id)
        return CancelAck(
            cancelled=True,
            task_id=record.task_id,
            delegation_id=record.delegation_id,
            reason="cancelled before release",
        )

    async def cancel(
        self,
        task_id: str | None = None,
        delegation_id: str | None = None,
        received_ms: int = 0,
    ) -> CancelAck:
        """Cancel a pending task before its release gate fires."""
        with self._lock:
            return self._cancel_record_locked(
                task_id=task_id,
                delegation_id=delegation_id,
                received_ms=received_ms,
            )

    def _gate_ready(
        self,
        gate: ReleaseGate,
        record: TaskRecord,
        *,
        clock_ms: int,
        caller_step: int,
        caller_speech_elapsed_ms: int,
        assistant_speech_elapsed_ms: int,
        assistant_after_step: int,
    ) -> bool:
        latency_deduction = (
            record.router_latency_ms if self.config.deduct_router_latency else 0
        )
        if isinstance(gate, DelayMsGate):
            effective_delay = max(0, gate.ms - latency_deduction)
            return clock_ms >= record.accepted_ms + effective_delay

        if isinstance(gate, OnUserSpeechMsGate):
            if caller_step == gate.step and caller_speech_elapsed_ms >= gate.offset_ms:
                return True
            if (
                gate.fallback_timeout_ms is not None
                and clock_ms >= record.accepted_ms + gate.fallback_timeout_ms
            ):
                return True
            return False

        if isinstance(gate, OnAssistantSpeechMsGate):
            if (
                assistant_after_step == gate.after_step
                and assistant_speech_elapsed_ms >= gate.offset_ms
            ):
                return True
            if (
                gate.fallback_timeout_ms is not None
                and clock_ms >= record.accepted_ms + gate.fallback_timeout_ms
            ):
                return True
            return False

        if isinstance(gate, HoldUntilEventGate):
            if record.event_triggered_ms is None and gate.event in self.observed_events:
                record.event_triggered_ms = self.observed_events[gate.event]
            if (
                record.event_triggered_ms is not None
                and clock_ms >= record.event_triggered_ms + gate.extra_delay_ms
            ):
                return True
            if clock_ms >= record.accepted_ms + gate.fallback_timeout_ms:
                return True
            return False

        return False

    def tick(
        self,
        clock_ms: int,
        caller_step: int = 0,
        caller_speech_elapsed_ms: int = 0,
        assistant_speech_elapsed_ms: int = 0,
        recent_events: list[str] | None = None,
        *,
        assistant_after_step: int | None = None,
    ) -> list[MockDelivery]:
        """Advance mock backend release gates on a discrete clock tick."""
        released: list[MockDelivery] = []
        eff_assistant_step = (
            caller_step if assistant_after_step is None else assistant_after_step
        )

        with self._lock:
            for ev in recent_events or ():
                self.observed_events.setdefault(ev, clock_ms)

            # 1. Flush immediate diagnostic/query deliveries
            if self._immediate_queue:
                pending_immediate = self._immediate_queue
                self._immediate_queue = []
                for delivery in pending_immediate:
                    delivery.inject_ms = max(clock_ms, delivery.inject_ms)
                    self._emit_event(
                        "mock_result_injected",
                        task_id=delivery.task_id,
                        delegation_id=delivery.delegation_id,
                        inject_ms=delivery.inject_ms,
                        channel=delivery.channel,
                        kind=delivery.kind,
                        text=delivery.text,
                        atomic_facts=delivery.atomic_facts,
                        stale=delivery.stale,
                    )
                    released.append(delivery)
                    self._publish_delivery(delivery, terminal=True)

            # 2. Emit scheduled progress updates for pending tasks
            all_records = self.task_table.records_in_order()
            for record in all_records:
                if record.status not in {"ACCEPTED", "IN_PROGRESS", "HELD"}:
                    continue
                for idx, prog in enumerate(record.spec.progress_updates):
                    if idx in record.progress_emitted:
                        continue
                    prog_gate = (
                        prog.release_gate
                        if prog.release_gate is not None
                        else DelayMsGate(ms=prog.at_ms or 0)
                    )
                    if self._gate_ready(
                        prog_gate,
                        record,
                        clock_ms=clock_ms,
                        caller_step=caller_step,
                        caller_speech_elapsed_ms=caller_speech_elapsed_ms,
                        assistant_speech_elapsed_ms=assistant_speech_elapsed_ms,
                        assistant_after_step=eff_assistant_step,
                    ):
                        record.progress_emitted.add(idx)
                        if record.status == "ACCEPTED":
                            record.status = "IN_PROGRESS"
                        delivery = MockDelivery(
                            task_id=record.task_id,
                            delegation_id=record.delegation_id,
                            channel=prog.channel,
                            kind="progress",
                            stale=False,
                            text=prog.text,
                            atomic_facts=list(prog.atomic_facts),
                            inject_ms=clock_ms,
                        )
                        self._emit_event(
                            "mock_result_injected",
                            task_id=delivery.task_id,
                            delegation_id=delivery.delegation_id,
                            inject_ms=clock_ms,
                            channel=delivery.channel,
                            kind="progress",
                            text=delivery.text,
                            atomic_facts=delivery.atomic_facts,
                            stale=False,
                        )
                        released.append(delivery)
                        self._publish_delivery(delivery, terminal=False)

            # 3. Evaluate final release gates respecting optional release_order
            order_cfg = self.config.release_order
            order_ids = list(order_cfg.task_ids) if order_cfg is not None else []
            order_set = set(order_ids)
            present_order_ids = [tid for tid in order_ids if tid in self.task_table]
            all_order_accepted = bool(order_ids) and len(present_order_ids) == len(
                order_ids
            )
            earliest_order_accepted = min(
                (
                    rec.accepted_ms
                    for tid in present_order_ids
                    if (rec := self.task_table.get(tid)) is not None
                ),
                default=None,
            )
            order_timed_out = (
                order_cfg is not None
                and earliest_order_accepted is not None
                and clock_ms >= earliest_order_accepted + order_cfg.wait_timeout_ms
            )

            ordered_records: list[TaskRecord] = []
            for tid in order_ids:
                rec = self.task_table.get(tid)
                if rec is not None:
                    ordered_records.append(rec)
            for rec in all_records:
                if rec.task_id not in order_set:
                    ordered_records.append(rec)

            for record in ordered_records:
                if record.status not in {"ACCEPTED", "IN_PROGRESS", "HELD"}:
                    continue

                if record.task_id in order_set and order_cfg is not None:
                    if not all_order_accepted and not order_timed_out:
                        continue
                    effective_order = (
                        order_ids if all_order_accepted else present_order_ids
                    )
                    pos = effective_order.index(record.task_id)
                    if pos > 0:
                        prev_rec = self.task_table.get(effective_order[pos - 1])
                        if (
                            prev_rec is None
                            or prev_rec.delivered_ms is None
                            or clock_ms < prev_rec.delivered_ms + order_cfg.gap_ms
                        ):
                            continue

                if not self._gate_ready(
                    record.spec.release_gate,
                    record,
                    clock_ms=clock_ms,
                    caller_step=caller_step,
                    caller_speech_elapsed_ms=caller_speech_elapsed_ms,
                    assistant_speech_elapsed_ms=assistant_speech_elapsed_ms,
                    assistant_after_step=eff_assistant_step,
                ):
                    continue

                base_response = _select_response(
                    record.spec, record.attempt_index, record.response_override
                )
                slot_mismatch = bool(record.slot_errors) or record.target_ambiguous
                text = (
                    self._render_mismatch_text(record, base_response)
                    if slot_mismatch
                    else base_response.text
                )
                delivery = MockDelivery(
                    task_id=record.task_id,
                    delegation_id=record.delegation_id,
                    channel=base_response.channel,
                    kind=base_response.kind,
                    status=base_response.status,
                    stale=base_response.stale,
                    text=text,
                    atomic_facts=list(base_response.atomic_facts),
                    inject_ms=clock_ms,
                    slot_mismatch=slot_mismatch,
                    received_slots=dict(record.extracted_slots),
                )
                has_more = bool(record.spec.attempt_responses) and (
                    record.attempt_index + 1 < len(record.spec.attempt_responses)
                )
                record.last_response_status = base_response.status
                if base_response.kind == "approval_pending" or (
                    record.spec.requires_approval and has_more
                ):
                    record.status = "AWAITING_APPROVAL"
                elif has_more:
                    record.status = "RETRYABLE"
                else:
                    record.status = "DELIVERED"
                record.delivered_ms = clock_ms
                self.task_delivered_ms[record.task_id] = clock_ms
                self.task_attempt_delivered_ms[(record.task_id, record.attempt_index)] = (
                    clock_ms
                )
                self.observed_events[f"task_delivered:{record.task_id}"] = clock_ms
                self.observed_events[
                    f"task_attempt_delivered:{record.task_id}:{record.attempt_index}"
                ] = clock_ms
                self._emit_event(
                    "mock_result_injected",
                    task_id=delivery.task_id,
                    delegation_id=delivery.delegation_id,
                    inject_ms=clock_ms,
                    channel=delivery.channel,
                    kind=delivery.kind,
                    status=delivery.status,
                    attempt_index=record.attempt_index,
                    text=delivery.text,
                    atomic_facts=delivery.atomic_facts,
                    stale=delivery.stale,
                    slot_mismatch=slot_mismatch,
                )
                released.append(delivery)
                self._publish_delivery(delivery, terminal=True)

        return released
