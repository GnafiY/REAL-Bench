"""Client-owned GPT-Live delegations using a pluggable backend executor."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx

from realbench.mock_backend.controller import Track1MockController
from realbench.mock_backend.schema import MockDelivery
from realbench.utils.errors import safe_error_text


def _commentary_parts(text: str) -> Iterator[str]:
    """Stay within Live's 500-token append limit without a tokenizer download."""
    # One UTF-8 byte per token is a conservative bound. Prefer word boundaries.
    while len(text.encode()) > 500:
        prefix = text.encode()[:500].decode("utf-8", errors="ignore")
        cut = prefix.rfind(" ") + 1 or len(prefix)
        yield text[:cut]
        text = text[cut:]
    if text:
        yield text


# Allow the last input-transcript deltas to arrive after caller playback ends.
TRANSCRIPT_TAIL_SECONDS = 0.6
TOOL_FOLLOWUP_GRACE_SECONDS = 0.8
# Live supplies token intervals, but no utterance ID on transcript deltas.
TRANSCRIPT_SEGMENT_GAP_MS = 1000


DELIVER_PARTIAL = "deliver_partial_result"
DELIVERY_TOOL = {
    "type": "function",
    "name": DELIVER_PARTIAL,
    "description": "Send a confirmed, independently useful business result to the voice frontend while other work remains.",
    "parameters": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "Brief caller-facing result in the caller's language.",
            }
        },
        "required": ["text"],
        "additionalProperties": False,
    },
    "strict": True,
}
DELIVERY_POLICY = (
    "You decide how many business updates the caller receives. Normally return one final answer. "
    "When a confirmed, independently useful result should reach the caller before remaining work, "
    "call deliver_partial_result. You can call it alongside the next business tool. "
    "Deliver only current, verified facts. Omit progress narration and superseded results. "
    "In the final answer deliver only the remaining information. If all information has already "
    "been sent with deliver_partial_result, return exactly ###DELIVERED###."
)


@dataclass
class _CallerTurn:
    end: asyncio.Future[int] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )
    first_user_ms: int | None = None
    last_user_ms: int = -1


@runtime_checkable
class BackendExecutor(Protocol):
    """Pluggable backend execution strategy for ``LiveClientDelegation``."""

    async def handle_delegation(
        self,
        client: LiveClientDelegation,
        identifier: str,
        messages: list[dict],
        *,
        received_ms: int,
    ) -> None: ...

    async def close(self) -> None: ...


class ResponsesBackendExecutor:
    """Default executor delegating to the configured Responses API via ``client._reply``."""

    async def handle_delegation(
        self,
        client: LiveClientDelegation,
        identifier: str,
        messages: list[dict],
        *,
        received_ms: int,
    ) -> None:
        if messages:
            client.history.extend(messages)
            identifier, reply = await client._reply(identifier)
        else:
            # Reusing the last command could repeat an environment mutation.
            reply = "Please ask the caller to repeat their request."
        if reply:
            await client._deliver(identifier, reply, "final")

    async def close(self) -> None:
        return None


def _extract_payload_text(messages: list[dict]) -> str:
    user_parts = [
        str(msg["content"])
        for msg in messages
        if msg.get("role") == "user" and msg.get("content")
    ]
    if user_parts:
        return "\n".join(user_parts)
    return "\n".join(str(msg["content"]) for msg in messages if msg.get("content"))


class MockBackendExecutor:
    """Track 1 controllable mock backend executor (in-process or local HTTP)."""

    def __init__(
        self,
        controller: Track1MockController | None = None,
        *,
        endpoint_url: str | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        if controller is None and endpoint_url is None:
            raise ValueError(
                "MockBackendExecutor requires either controller or endpoint_url"
            )
        self.controller = controller
        self.endpoint_url = endpoint_url.rstrip("/") if endpoint_url else None
        self.clock_ms = clock_ms
        self._http: httpx.AsyncClient | None = (
            httpx.AsyncClient(timeout=None) if self.endpoint_url is not None else None
        )

    @property
    def busy(self) -> bool:
        return self.controller.busy if self.controller is not None else False

    async def _dispatch_delivery(
        self, client: LiveClientDelegation, delivery: MockDelivery
    ) -> None:
        if delivery.channel == "thinking":
            await client._deliver_thinking(delivery.delegation_id, delivery.text)
        else:
            await client._deliver(delivery.delegation_id, delivery.text, delivery.kind)
        client.record(
            "mock_result_injected",
            {
                "task_id": delivery.task_id,
                "delegation_id": delivery.delegation_id,
                "inject_ms": delivery.inject_ms,
                "channel": delivery.channel,
                "kind": delivery.kind,
                "text": delivery.text,
                "atomic_facts": delivery.atomic_facts,
                "stale": delivery.stale,
            },
        )

    async def handle_delegation(
        self,
        client: LiveClientDelegation,
        identifier: str,
        messages: list[dict],
        *,
        received_ms: int,
    ) -> None:
        if not messages:
            await client._deliver(
                identifier, "Please ask the caller to repeat their request.", "final"
            )
            return

        client.history.extend(messages)
        payload_text = _extract_payload_text(messages)
        eff_ms = self.clock_ms() if self.clock_ms is not None else received_ms
        client.record(
            "frontend_delegation_emitted",
            {
                "delegation_id": identifier,
                "emit_ms": eff_ms,
                "payload_source": "harness_transcript",
                "payload_text": payload_text,
            },
        )

        if self.controller is not None:
            queue = self.controller.subscribe_deliveries(identifier)
            ack = await self.controller.delegate(
                delegation_id=identifier,
                payload_text=payload_text,
                raw_messages=messages,
                received_ms=eff_ms,
                payload_source="harness_transcript",
            )
            client.record("mock_delegation_ack", ack.model_dump(mode="json"))
            while True:
                delivery = await queue.get()
                if delivery is None:
                    break
                await self._dispatch_delivery(client, delivery)
            return

        assert self._http is not None and self.endpoint_url is not None
        async with self._http.stream(
            "POST",
            f"{self.endpoint_url}/delegate/stream",
            json={
                "delegation_id": identifier,
                "payload_source": "harness_transcript",
                "frontend_payload": payload_text,
                "raw_messages": messages,
                "received_ms": eff_ms,
            },
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                event = json.loads(line)
                kind = event.get("type")
                if kind == "ack":
                    client.record("mock_delegation_ack", event)
                elif kind == "delivery":
                    delivery = MockDelivery.model_validate(
                        {k: v for k, v in event.items() if k != "type"}
                    )
                    await self._dispatch_delivery(client, delivery)
                elif kind == "done":
                    break

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None


class LiveClientDelegation:
    """Client-owned Live backend session supporting serial or concurrent delegation."""

    def __init__(
        self,
        url: str,
        key: str,
        settings: dict,
        events: asyncio.Queue,
        send: Callable[[dict], Awaitable[None]],
        record: Callable[[str, dict], None],
        *,
        audio_only: bool = False,
        backend_executor: BackendExecutor | None = None,
        concurrent_delegation: bool = False,
    ) -> None:
        self.url = url
        self.key = key
        tools = settings.get("tools", [])
        if any(tool.get("name") == DELIVER_PARTIAL for tool in tools):
            raise ValueError(f"Reserved Live client tool name: {DELIVER_PARTIAL}")
        self.settings = {
            **settings,
            "tools": [*tools, DELIVERY_TOOL],
            "instructions": (
                settings.get("instructions", "") + "\n\n" + DELIVERY_POLICY
            ).strip(),
        }
        self.audio_only = audio_only
        self.backend_executor: BackendExecutor = (
            backend_executor
            if backend_executor is not None
            else ResponsesBackendExecutor()
        )
        self.concurrent_delegation = concurrent_delegation
        self.delivery_count = 0
        self.http = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {key}"},
            timeout=120,
            limits=httpx.Limits(keepalive_expiry=60),
        )
        self.events = events
        self.send = send
        self.record = record
        self.transcript: dict[str, list[tuple[int, int, str]]] = {
            "assistant": [],
            "user": [],
        }
        self.updated = asyncio.Event()
        self.last_cutoff = -1
        self.history: list[dict] = []
        self.input_ranges: dict[str, tuple[int, int]] = {}
        self.request_sequence = 0
        self.seen: set[str] = set()
        self.requests: deque[tuple[str, int, _CallerTurn | None]] = deque()
        self.request_ready = asyncio.Event()
        self.caller_turn: _CallerTurn | None = None
        self.tail_timer: asyncio.TimerHandle | None = None
        self.worker: asyncio.Task | None = None
        self._inflight_tasks: set[asyncio.Task[Any]] = set()
        self.processing = False
        self.pending: dict[str, asyncio.Future[str]] = {}
        self.seen_calls: set[str] = set()
        self.tool_output_bytes = 0
        self.tool_output_items = 0

    @property
    def busy(self) -> bool:
        executor_busy = (
            self.backend_executor.busy
            if isinstance(self.backend_executor, MockBackendExecutor)
            else False
        )
        return (
            self.processing
            or bool(self.requests)
            or bool(self._inflight_tasks)
            or executor_busy
        )

    def _finish_caller_turn(self) -> None:
        if self.tail_timer is not None:
            self.tail_timer.cancel()
            self.tail_timer = None
        if self.caller_turn is not None and not self.caller_turn.end.done():
            self.caller_turn.end.set_result(self.caller_turn.last_user_ms)

    def caller_speech(self, active: bool) -> None:
        """Bind delegations to the currently playing caller turn on the provider loop."""
        if active:
            self._finish_caller_turn()
            self.caller_turn = _CallerTurn()
        elif self.caller_turn is not None and not self.caller_turn.end.done():
            if self.tail_timer is None:
                self.tail_timer = asyncio.get_running_loop().call_later(
                    TRANSCRIPT_TAIL_SECONDS, self._finish_caller_turn
                )

    def transcript_delta(self, role: str, data: dict) -> None:
        if data["delta"]:
            turn = self.caller_turn
            if role == "user" and turn is not None and not turn.end.done():
                if turn.first_user_ms is None:
                    turn.first_user_ms = data["start_ms"]
                turn.last_user_ms = max(turn.last_user_ms, data["start_ms"])
            self.transcript[role].append(
                (data["start_ms"], data.get("end_ms", data["start_ms"]), data["delta"])
            )
            self.updated.set()

    def delegate(self, data: dict) -> None:
        delegation = data["delegation"]
        if delegation["target"] != "client":
            raise RuntimeError("Live session did not select client delegation")
        identifier = delegation["id"]
        if identifier not in self.seen:
            self.seen.add(identifier)
            cutoff = data["offset_ms"]
            turn = self.caller_turn
            if (
                turn is not None
                and turn.first_user_ms is not None
                and cutoff < turn.first_user_ms
            ):
                turn = None
            self.requests.append((identifier, cutoff, turn))
            self.request_ready.set()
            if self.worker is None:
                self.worker = asyncio.create_task(self._run())

    async def _take_transcript(self, cutoff: int) -> list[dict]:
        # ASR deltas and delegation metadata travel independently. Give a late
        # user transcript a chance to arrive without consuming the NEXT request.
        def has_user() -> bool:
            return any(
                self.last_cutoff < start <= cutoff
                for start, _, _ in self.transcript["user"]
            )

        if not has_user():
            try:
                async with asyncio.timeout(2):
                    while not has_user():
                        self.updated.clear()
                        await self.updated.wait()
            except TimeoutError:
                self.last_cutoff = max(self.last_cutoff, cutoff)
                return []
        segments = []
        for role, track in self.transcript.items():
            last_end = None
            parts = []
            for start, end, text in sorted(track, key=lambda item: item[0]):
                if start <= self.last_cutoff:
                    continue
                if start > cutoff:
                    break
                if last_end is None or start - last_end >= TRANSCRIPT_SEGMENT_GAP_MS:
                    parts = []
                    segments.append((start, role, parts))
                parts.append(text)
                last_end = max(end, last_end if last_end is not None else start)
            self.transcript[role] = [item for item in track if item[0] > cutoff]
        self.last_cutoff = max(self.last_cutoff, cutoff)
        # Sort whole speaker segments. A simultaneous utterance on the other
        # track must never turn one caller sentence into alternating messages.
        return [
            {"role": role, "content": "".join(parts)}
            for _, role, parts in sorted(segments, key=lambda seg: seg[0])
        ]

    def _record_input(self, identifier, cutoff, through, messages):
        if messages:
            start = len(self.history)
            self.input_ranges[identifier] = (start, start + len(messages))
        self.record(
            "client_delegation",
            {
                "delegation_id": identifier,
                "offset_ms": cutoff,
                "transcript_through_ms": through,
                "input": messages,
            },
        )

    async def _ready_followups(self, identifier: str) -> str:
        # On overlap Live may delegate a fraction of a second after the tool
        # returns. Give an observed new caller turn a bounded chance to close;
        # ordinary single-turn requests never take this wait.
        caller = self.caller_turn
        observed_new_input = self.audio_only and any(
            start > self.last_cutoff for start, _, _ in self.transcript["user"]
        )
        if observed_new_input or (
            caller is not None
            and caller.first_user_ms is not None
            and caller.first_user_ms > self.last_cutoff
        ):
            try:
                async with asyncio.timeout(TOOL_FOLLOWUP_GRACE_SECONDS):
                    if not self.requests:
                        self.request_ready.clear()
                        await self.request_ready.wait()
                    head_turn = self.requests[0][2]
                    if head_turn is not None:
                        await asyncio.shield(head_turn.end)
            except TimeoutError:
                pass
        while self.requests:
            next_id, cutoff, turn = self.requests[0]
            if turn is None:
                if not self.audio_only:
                    break
                through = cutoff
            elif turn.end.done():
                through = max(cutoff, turn.end.result())
            else:
                break
            if not any(
                self.last_cutoff < start <= through
                for start, _, _ in self.transcript["user"]
            ):
                break
            self.requests.popleft()
            messages = await self._take_transcript(through)
            self._record_input(next_id, cutoff, through, messages)
            self.history.extend(messages)
            self.record(
                "client_delegation_joined",
                {"previous_id": identifier, "delegation_id": next_id},
            )
            identifier = next_id
        return identifier

    async def _execute_concurrent(
        self, identifier: str, messages: list[dict], received_ms: int
    ) -> None:
        try:
            await self.backend_executor.handle_delegation(
                self, identifier, messages, received_ms=received_ms
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.events.put_nowait(
                {
                    "type": "error",
                    "error": {
                        "code": "live_client_backend_failed",
                        "message": f"{identifier}: {safe_error_text(str(exc), secrets=(self.key,))}",
                    },
                }
            )

    async def _run(self) -> None:
        while True:
            if not self.requests:
                self.request_ready.clear()
                await self.request_ready.wait()
            identifier, cutoff, turn = self.requests.popleft()
            self.processing = True
            try:
                # The server offset can land halfway through a spoken request.
                # Use Live transcript timestamps (not the local PCM clock) to
                # include the rest of this turn without taking the following one.
                through = max(cutoff, await turn.end) if turn is not None else cutoff
                if turn is not None and through <= self.last_cutoff:
                    self.record(
                        "client_delegation_covered",
                        {"delegation_id": identifier, "offset_ms": cutoff},
                    )
                    continue
                messages = await self._take_transcript(through)
                self._record_input(identifier, cutoff, through, messages)
                if self.concurrent_delegation:
                    task = asyncio.create_task(
                        self._execute_concurrent(identifier, messages, through)
                    )
                    self._inflight_tasks.add(task)
                    task.add_done_callback(self._inflight_tasks.discard)
                else:
                    await self.backend_executor.handle_delegation(
                        self, identifier, messages, received_ms=through
                    )
            except Exception as exc:
                self.events.put_nowait(
                    {
                        "type": "error",
                        "error": {
                            "code": "live_client_backend_failed",
                            "message": f"{identifier}: {safe_error_text(str(exc), secrets=(self.key,))}",
                        },
                    }
                )
                return
            finally:
                self.processing = False

    async def _deliver(self, identifier: str, text: str, kind: str) -> None:
        self.delivery_count += 1
        for index, part in enumerate(_commentary_parts(text)):
            await self.send(
                {
                    "type": "session.commentary.append",
                    "event_id": f"result_{identifier}_{self.delivery_count}_{index}",
                    "delegation_id": identifier,
                    "content": part,
                }
            )
        self.record(
            "client_result_delivered",
            {
                "delegation_id": identifier,
                "delivery": self.delivery_count,
                "kind": kind,
                "text": text,
            },
        )

    async def _deliver_thinking(self, identifier: str, text: str) -> None:
        self.delivery_count += 1
        for index, part in enumerate(_commentary_parts(text)):
            await self.send(
                {
                    "type": "session.thinking.append",
                    "event_id": f"thinking_{identifier}_{self.delivery_count}_{index}",
                    "delegation_id": identifier,
                    "content": part,
                }
            )
        self.record(
            "client_thinking_delivered",
            {
                "delegation_id": identifier,
                "delivery": self.delivery_count,
                "text": text,
            },
        )

    async def _reply(self, identifier: str) -> tuple[str, str]:
        delivered: set[str] = set()
        while True:
            started = asyncio.get_running_loop().time()
            self.request_sequence += 1
            self.record(
                "client_backend_request",
                {
                    "request_sequence": self.request_sequence,
                    "history_items": len(self.history),
                    "inputs": [
                        {
                            "delegation_id": key,
                            "history_start": start,
                            "messages": self.history[start:end],
                        }
                        for key, (start, end) in self.input_ranges.items()
                    ],
                },
            )
            response = await self.http.post(
                self.url,
                json={
                    **self.settings,
                    "input": self.history,
                    "store": False,
                    "include": ["reasoning.encrypted_content"],
                },
            )
            if not response.is_success:
                raise RuntimeError(
                    f"Responses HTTP {response.status_code}: {safe_error_text(response.text, secrets=(self.key,))}"
                )
            body = response.json()
            if body.get("status") != "completed":
                raise RuntimeError(
                    f"Responses {body.get('status')}: {body.get('error') or body.get('incomplete_details')}"
                )
            items = body["output"]
            calls = [item for item in items if item["type"] == "function_call"]
            self.record(
                "client_backend",
                {
                    "delegation_id": identifier,
                    "response_id": body.get("id"),
                    "request_sequence": self.request_sequence,
                    "new_delegation_ids": list(self.input_ranges),
                    "http_elapsed_ms": round(
                        (asyncio.get_running_loop().time() - started) * 1000
                    ),
                    "call_ids": [
                        item["call_id"]
                        for item in calls
                        if item["name"] != DELIVER_PARTIAL
                    ],
                    "delivery_call_ids": [
                        item["call_id"]
                        for item in calls
                        if item["name"] == DELIVER_PARTIAL
                    ],
                },
            )
            # Stateless Responses needs the reasoning items as well as calls and outputs.
            self.input_ranges.clear()
            self.history.extend(items)
            if not calls:
                reply = "\n".join(
                    part.get("text") or part.get("refusal", "")
                    for item in items
                    if item["type"] == "message" and item.get("phase") != "commentary"
                    for part in item.get("content", [])
                    if part["type"] in {"output_text", "refusal"}
                ).strip()
                if reply == "###DELIVERED###":
                    if not delivered:
                        raise RuntimeError("Backend ended without delivering a result")
                    return identifier, ""
                if reply in delivered:
                    return identifier, ""
                if not reply:
                    raise RuntimeError(
                        "Responses completed without a final message or tool calls"
                    )
                return identifier, reply
            call_ids = [call["call_id"] for call in calls]
            if len(set(call_ids)) != len(calls) or self.seen_calls.intersection(
                call_ids
            ):
                raise RuntimeError("Responses repeated a tool call ID")
            self.seen_calls.update(call_ids)
            outputs = {}
            business_ids = []
            for call in calls:
                if call["name"] == DELIVER_PARTIAL:
                    payload = json.loads(call["arguments"])
                    text = payload.get("text")
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("Missing partial delivery text")
                    text = text.strip()
                    if text not in delivered:
                        await self._deliver(identifier, text, "partial")
                        delivered.add(text)
                    outputs[call["call_id"]] = "Sent to voice frontend."
                    continue
                business_ids.append(call["call_id"])
                self.pending[call["call_id"]] = (
                    asyncio.get_running_loop().create_future()
                )
                self.events.put_nowait(
                    {
                        "type": "response.function_call_arguments.done",
                        "call_id": call["call_id"],
                        "name": call["name"],
                        "arguments": call["arguments"],
                    }
                )
            results = await asyncio.gather(*(self.pending[key] for key in business_ids))
            for key, result in zip(business_ids, results, strict=True):
                del self.pending[key]
                outputs[key] = result
            for key in call_ids:
                result = outputs[key]
                self.history.append(
                    {"type": "function_call_output", "call_id": key, "output": result}
                )

            next_id = await self._ready_followups(identifier)
            if next_id != identifier:
                delivered.clear()
            identifier = next_id

    def tool_result(self, call_id: str, result: str) -> None:
        pending = self.pending.get(call_id)
        if pending is None and call_id not in self.seen_calls:
            raise RuntimeError(f"Unknown client tool call {call_id}")
        if pending is not None and not pending.done():
            self.tool_output_items += 1
            self.tool_output_bytes += len(result.encode())
            pending.set_result(result)

    async def close(self) -> None:
        self._finish_caller_turn()
        if self.worker is not None:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
        if self._inflight_tasks:
            tasks = list(self._inflight_tasks)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._inflight_tasks.clear()
        self.pending.clear()
        await self.backend_executor.close()
        await self.http.aclose()
