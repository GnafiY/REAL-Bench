"""Authenticated bridge transport, independent of Qwen's model protocol."""

import asyncio
import contextlib
import json
import time
import uuid
from pathlib import Path
from queue import Empty, Full, Queue

import websockets
from websockets.protocol import State

from realbench.adapters.qwen_audio_agent.protocol_trace import ProtocolTrace
from realbench.adapters.qwen_audio_agent.runtime import (
    DockerRuntime,
    LocalProcessRuntime,
)
from realbench.config import (
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_QWEN_AGENT_BACKEND_EVENT_QUEUE_SIZE,
)
from realbench.utils.errors import (
    ProviderRequestError,
    async_cleanup_steps,
    error_detail,
    safe_error_text,
    safe_error_token,
)


class QwenAgentProvider:
    """Keep a continuous event receiver while the orchestrator executes tools."""

    def __init__(
        self,
        config,
        trace_path: Path | None = None,
        runtime=None,
        *,
        locale="en-US",
        mock_controller=None,
        mock_clock_ms=None,
    ):
        self.config = config
        self.locale = locale
        self.mock_controller = (
            mock_controller
            if mock_controller is not None
            else getattr(config, "mock_backend_controller", None)
        )
        self.mock_clock_ms = mock_clock_ms
        self._mock_tasks: set[asyncio.Task] = set()
        self.runtime = runtime or (
            LocalProcessRuntime(config)
            if getattr(config, "runtime", "docker") == "local"
            else DockerRuntime(config)
        )
        if isinstance(self.runtime, (DockerRuntime, LocalProcessRuntime)) and trace_path:
            self.runtime.diagnostics_path = trace_path.with_suffix(".container.log")
        self.trace_path = trace_path
        self.session_id = str(uuid.uuid4())
        self.events = asyncio.Queue(maxsize=10000)
        self.ws = None
        self.reader = None
        self.failure = None
        self.metadata = {}
        self._delegation_ids: set[str] = set()
        self.input_sample_rate = None
        self.diagnostics_enabled = False
        self.backend_inputs = {}
        self.state_observations = []
        self.backend_events = Queue(maxsize=DEFAULT_QWEN_AGENT_BACKEND_EVENT_QUEUE_SIZE)
        self.persistent_tasks_enabled = False
        self.backend_capabilities = None
        self.backend_evidence_gap = False
        self.backend_event_callback = None
        self.backend_observer_ready = False
        self.backend_stage_tracking = False
        self.backend_stages = set()
        self._trace = None
        self._closing = False
        self._disconnected = False
        self._disconnect_lock = asyncio.Lock()
        self._send_lock = asyncio.Lock()
        self.first_failure = None
        self.cleanup_errors = []
        self.sent_audio_chunks = 0

    @property
    def is_connected(self):
        """Whether both bridge transport and event receiver are healthy."""
        return (
            not self._closing
            and self.ws is not None
            and self.failure is None
            and getattr(self.ws, "state", State.OPEN) == State.OPEN
        )

    @property
    def observed_delegation_count(self) -> int | None:
        """Count confirmed top-level prompts from either bridge event format."""
        if self.failure is not None:
            return None
        if self.metadata.get("backend_delegation_observation") is True:
            return len(self._delegation_ids)
        if self.backend_observer_ready:
            return sum(
                row.get("role") == "prompt"
                and row.get("accepted") is True
                and not row.get("internal")
                for row in self.backend_inputs.values()
            )
        return None

    def _failed(self, error, operation):
        if self.failure is None:
            self.failure = error
            reason = getattr(self.ws, "close_reason", None)
            if isinstance(self.runtime, (DockerRuntime, LocalProcessRuntime)) and isinstance(
                reason, str
            ):
                reason = self.runtime.redact(reason)
            self.first_failure = {
                **error_detail(error),
                "operation": operation,
                "last_successful_audio_chunk": self.sent_audio_chunks,
                "close_code": getattr(self.ws, "close_code", None),
                "close_reason": safe_error_text(
                    reason, secrets=(getattr(self.runtime, "token", ""),)
                ),
            }
            # Recording diagnostics must not replace the transport failure.
            try:
                self.record({"type": "transport_failure", **self.first_failure})
            except Exception as trace_error:
                self.cleanup_errors.append(
                    {"phase": "transport_failure_record", **error_detail(trace_error)}
                )

    def _bridge_error(self, event, fallback, operation):
        """Accept optional safe remote details while retaining old bridge support."""
        secrets = (getattr(self.runtime, "token", ""),)

        def safe_text(value):
            if isinstance(self.runtime, (DockerRuntime, LocalProcessRuntime)) and isinstance(
                value, str
            ):
                value = self.runtime.redact(value)
            return safe_error_text(value, secrets=secrets)

        def detail(value, depth=0):
            if not isinstance(value, dict) or depth >= 4:
                return {}
            result = {}
            for field in (
                "error_type",
                "operation",
                "category",
                "code",
                "request_id",
                "call_id",
                "tool",
                "provider",
                "model",
            ):
                token = safe_error_token(value.get(field), secrets=secrets)
                if token and safe_text(token) == token:
                    result[field] = token
            if message := safe_text(value.get("message")):
                result["message"] = message
            if provider_message := safe_text(value.get("provider_message")):
                result["provider_message"] = provider_message
            for field in ("attempt", "max_attempts"):
                if type(value.get(field)) is int and 1 <= value[field] <= 4:
                    result[field] = value[field]
            delay = value.get("retry_after_seconds")
            if type(delay) in (int, float) and 0 <= delay <= 86400:
                result["retry_after_seconds"] = delay
            status = value.get("status_code")
            if type(status) is int and 100 <= status <= 599:
                result["status_code"] = status
            if type(value.get("retryable")) is bool:
                result["retryable"] = value["retryable"]
            if type(value.get("close_code")) is int:
                result["close_code"] = value["close_code"]
            if reason := safe_text(value.get("close_reason")):
                result["close_reason"] = reason
            if cause := detail(value.get("cause"), depth + 1):
                result["cause"] = cause
            return result

        message = safe_text(event.get("message")) or fallback
        remote = detail(event.get("error_detail"))
        if not remote:
            return RuntimeError(message)
        return ProviderRequestError(
            message,
            provider=remote.get("provider") or "qwen_bridge",
            operation=remote.get("operation") or operation,
            category=remote.get("category") or "bridge",
            status_code=remote.get("status_code"),
            code=remote.get("code"),
            request_id=remote.get("request_id"),
            provider_message=remote.get("provider_message") or remote.get("message"),
            retry_after_seconds=remote.get("retry_after_seconds"),
            retryable=remote.get("retryable"),
            input_metadata={"remote_error": remote},
        )

    def transport_summary(self):
        """Safe transport evidence remains available after socket/container close."""
        return {
            "first_failure": self.first_failure,
            "sent_audio_chunks": self.sent_audio_chunks,
            "closing": self._closing,
            "closed": self._disconnected,
            "cleanup_errors": list(self.cleanup_errors),
        }

    def record(self, event):
        """Persist diagnostic events without copying raw media or credentials."""
        if event.get("type") == "backend_delegation_started":
            delegation_id = event.get("id")
            if isinstance(delegation_id, str) and delegation_id:
                self._delegation_ids.add(delegation_id)
        if event.get("type") == "error":
            error = self._bridge_error(event, "Qwen bridge error", "receive")
            event = {
                "type": "error",
                "message": str(error),
                **(
                    {"error_detail": error.input_metadata["remote_error"]}
                    if isinstance(error, ProviderRequestError)
                    else {}
                ),
            }
        if self.diagnostics_enabled and event.get("type") == "diagnostic_backend_ready":
            self.backend_observer_ready = True
            self.backend_stage_tracking = event.get("version", 1) >= 2
        if (
            self.backend_stage_tracking
            and event.get("type") == "diagnostic_backend_stage"
        ):
            self.backend_stages.add(event["stage"])
        if event.get("type") == "backend_observer_ready":
            self.backend_capabilities = event.get("capabilities")
        is_reply = event.get("type") == "gateway_event" and (
            event.get("event") or {}
        ).get("type") in {
            "transcript.delta",
            "transcript.final",
            "response.audio_transcript.delta",
            "response.audio_transcript.done",
            "response.output_audio_transcript.delta",
            "response.output_audio_transcript.done",
            "response.created",
            "response.started",
        }
        event.setdefault("received_monotonic", time.monotonic())
        if self.diagnostics_enabled and event.get("type") in {
            "backend_task_state",
            "backend_native_operation",
        }:
            self.state_observations.append(dict(event))

        if is_reply or event.get("type") in {
            "diagnostic_backend",
            "backend_task_state",
            "backend_native_operation",
        }:
            if self.diagnostics_enabled and event.get("type") == "diagnostic_backend":
                identity = event.get("id", str(len(self.backend_inputs)))
                previous = self.backend_inputs.get(identity, {})
                observed = {
                    k: v
                    for k, v in event.items()
                    if k not in {"type", "received_monotonic"}
                }
                for field, accepted in (
                    ("submitted_monotonic", None),
                    ("confirmed_monotonic", True),
                ):
                    if field in previous:
                        observed[field] = previous[field]
                    elif event.get("accepted") is accepted:
                        observed[field] = event["received_monotonic"]
                self.backend_inputs[identity] = observed
            if self.persistent_tasks_enabled:
                payload = dict(
                    event, session_id=event.get("session_id") or self.session_id
                )
                if isinstance(self.runtime, (DockerRuntime, LocalProcessRuntime)):
                    payload = json.loads(self.runtime.redact(json.dumps(payload)))
                try:
                    self.backend_events.put_nowait(payload)
                except Full:
                    self.backend_evidence_gap = True
        if self._trace:
            safe = {k: v for k, v in event.items() if k not in {"audio", "token"}}
            content = json.dumps({"time": time.monotonic(), **safe})
            if isinstance(self.runtime, (DockerRuntime, LocalProcessRuntime)):
                content = self.runtime.redact(content)
            self._trace.record(content)

    async def connect(self, system_prompt, tools):
        """Boot one isolated system with public policy and tool schemas only."""
        if self._closing and not self._disconnected:
            raise RuntimeError("Qwen bridge cleanup has not completed")
        self._closing = self._disconnected = False
        self._disconnect_lock = asyncio.Lock()
        self._send_lock = asyncio.Lock()
        self.first_failure = None
        self.cleanup_errors.clear()
        self.sent_audio_chunks = 0
        self.failure = None
        self.metadata = {}
        self._delegation_ids.clear()
        self.events = asyncio.Queue(maxsize=10000)
        self.backend_events = Queue(maxsize=DEFAULT_QWEN_AGENT_BACKEND_EVENT_QUEUE_SIZE)
        self.backend_capabilities = None
        self.backend_evidence_gap = False
        self.backend_inputs = {}
        self.state_observations = []
        self.backend_observer_ready = False
        self.backend_stage_tracking = False
        self.backend_stages.clear()
        self.session_id = str(uuid.uuid4())
        if self.trace_path:
            self._trace = ProtocolTrace(self.trace_path)
        try:
            url = await asyncio.to_thread(self.runtime.start)
            deadline = (
                asyncio.get_running_loop().time() + self.config.boot_timeout_seconds
            )
            while True:
                try:
                    self.ws = await websockets.connect(
                        url,
                        additional_headers={
                            "Authorization": f"Bearer {self.runtime.token}"
                        },
                        max_size=16 * 1024 * 1024,
                        proxy=None,
                    )
                    break
                except (OSError, websockets.exceptions.InvalidMessage):
                    # Docker can accept TCP before the bridge has bound its
                    # endpoint. No model session has started at this point.
                    if isinstance(self.runtime, (DockerRuntime, LocalProcessRuntime)):
                        await asyncio.to_thread(self.runtime.check_running)
                    if asyncio.get_running_loop().time() >= deadline:
                        raise RuntimeError("Qwen bridge did not start")
                    await asyncio.sleep(0.1)
            init_payload = {
                "type": "initialize",
                "protocol": 1,
                "session_id": self.session_id,
                "policy": system_prompt,
                "locale": self.locale,
                "tools": [tool.openai_schema["function"] for tool in tools],
                "diagnostics_enabled": self.diagnostics_enabled,
                "persistent_tasks_enabled": self.persistent_tasks_enabled,
                "tool_timeout_ms": round(self.config.tool_timeout_seconds * 1000),
            }
            if self.mock_controller is not None or getattr(
                self.config, "mock_backend", False
            ):
                init_payload["mock_backend"] = True
                init_payload["mock_payload_source"] = getattr(
                    self.config, "delegation_payload_source", "native_c_del"
                )
            await self.send(init_payload)
            remaining = max(0.1, deadline - asyncio.get_running_loop().time())
            async with asyncio.timeout(remaining):
                while True:
                    event = json.loads(await self.ws.recv())
                    self.record(event)
                    if event.get("type") == "error":
                        raise self._bridge_error(event, "Qwen boot failed", "connect")
                    if event.get("type") == "ready":
                        if event.get("protocol") != 1:
                            raise ValueError("Incompatible Qwen bridge protocol")
                        self.input_sample_rate = int(event["input_sample_rate"])
                        self.metadata = {
                            **self.runtime.metadata,
                            **event.get("metadata", {}),
                        }
                        if self.locale != self.metadata.get("locale", "en-US"):
                            raise ValueError(
                                "Rebuild the Qwen bridge image for the requested locale"
                            )
                        if isinstance(self.runtime, DockerRuntime):
                            proof = self.metadata.get("sandbox", {})
                            if (
                                proof.get("mechanism") != "mount_namespace"
                                or proof.get("version") != 1
                                or proof.get("capabilities") != "none"
                                or not proof.get("cross_directory_rename")
                                or not proof.get("cross_directory_hardlink")
                                or not {
                                    "child_denied",
                                    "view_locked",
                                    "proc_root_denied",
                                }.issubset(proof.get("checks", []))
                            ):
                                raise RuntimeError(
                                    "Missing effective confinement proof"
                                )
                        self.record({"type": "provenance", **self.metadata})
                        if (
                            self.persistent_tasks_enabled
                            and not self.backend_capabilities
                        ):
                            raise RuntimeError(
                                "Qwen image does not support persistent backend observation"
                            )
                        break
            self.reader = asyncio.create_task(self._read())
        except BaseException as error:
            self._failed(error, "connect")
            await self.disconnect(primary=error)
            raise

    async def next_event(self):
        """Yield transport events continuously, propagating connection failure."""
        while True:
            if self.failure is not None:
                raise self.failure
            if self._closing and self.events.empty():
                raise RuntimeError("Qwen bridge is disconnected")
            try:
                return await asyncio.wait_for(self.events.get(), 0.1)
            except asyncio.TimeoutError:
                continue

    def _spawn_mock_task(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._mock_tasks.add(task)
        task.add_done_callback(self._mock_tasks.discard)

    async def _handle_mock_delegate(self, event: dict) -> None:
        controller = self.mock_controller
        request_id = event.get("request_id")
        if controller is None or not request_id:
            return
        delegation_id = str(event.get("delegation_id") or request_id)
        payload_text = str(
            event.get("frontend_payload")
            if event.get("frontend_payload") is not None
            else event.get("payload_text", "")
        )
        raw_messages = event.get("raw_messages")
        received_ms = (
            self.mock_clock_ms()
            if self.mock_clock_ms is not None
            else int(event.get("received_ms", 0))
        )
        payload_source = event.get("payload_source") or getattr(
            self.config, "delegation_payload_source", "native_c_del"
        )
        queue = controller.subscribe_deliveries(delegation_id)
        try:
            ack = await controller.delegate(
                delegation_id=delegation_id,
                payload_text=payload_text,
                raw_messages=raw_messages,
                received_ms=received_ms,
                payload_source=payload_source,
            )
            await self.send(
                {
                    "type": "mock_ack",
                    "request_id": request_id,
                    "ack": ack.model_dump(mode="json"),
                }
            )
            while True:
                delivery = await queue.get()
                if delivery is None:
                    break
                await self.send(
                    {
                        "type": "mock_delivery",
                        "request_id": request_id,
                        "delivery": delivery.model_dump(mode="json"),
                    }
                )
            record = controller.task_table.get_by_delegation(delegation_id)
            cancelled = record is not None and record.status == "CANCELLED"
            await self.send(
                {
                    "type": "mock_done",
                    "request_id": request_id,
                    "cancelled": cancelled,
                }
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.is_connected:
                with contextlib.suppress(Exception):
                    await self.send(
                        {
                            "type": "mock_done",
                            "request_id": request_id,
                            "cancelled": True,
                            "error": str(exc),
                        }
                    )

    async def _handle_mock_cancel(self, event: dict) -> None:
        controller = self.mock_controller
        request_id = event.get("request_id")
        if controller is None or not request_id:
            return
        received_ms = (
            self.mock_clock_ms()
            if self.mock_clock_ms is not None
            else int(event.get("received_ms", 0))
        )
        try:
            ack = await controller.cancel(
                task_id=event.get("task_id"),
                delegation_id=event.get("delegation_id"),
                received_ms=received_ms,
            )
            await self.send(
                {
                    "type": "mock_cancel_ack",
                    "request_id": request_id,
                    "ack": ack.model_dump(mode="json"),
                }
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _read(self):
        try:
            async for raw in self.ws:
                event = json.loads(raw)
                self.record(event)
                if event.get("type") == "error":
                    raise self._bridge_error(event, "Qwen bridge error", "receive")
                if event.get("type") == "mock_delegate":
                    self._spawn_mock_task(self._handle_mock_delegate(event))
                    continue
                if event.get("type") == "mock_cancel":
                    self._spawn_mock_task(self._handle_mock_cancel(event))
                    continue
                if event.get("type", "").startswith("diagnostic_backend") or event.get(
                    "type"
                ) in {
                    "backend_task_state",
                    "backend_delegation_started",
                    "backend_native_operation",
                    "backend_observer_ready",
                }:
                    continue
                self.events.put_nowait(event)
            raise RuntimeError("Qwen bridge disconnected during the call")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._failed(exc, "receive")

    async def send(self, event):
        """Send one ordered control or media event; never replay failed writes."""
        async with self._send_lock:
            if self.failure:
                raise RuntimeError("Qwen bridge failed") from self.failure
            if not self.is_connected:
                error = RuntimeError("Qwen bridge is closing or disconnected")
                if not self._closing and self.ws is not None:
                    self._failed(error, "send_preflight")
                raise error
            try:
                await self.ws.send(json.dumps(event))
                if event.get("type") == "input_audio":
                    self.sent_audio_chunks += 1
            except Exception as error:
                self._failed(error, "send")
                raise

    def drain(self):
        """Drain received events without waiting for backend work to finish."""
        if self.failure:
            raise RuntimeError("Qwen bridge failed") from self.failure
        events = []
        while not self.events.empty():
            events.append(self.events.get_nowait())
        return events

    def drain_backend_events(self):
        """Drain backend observations without injecting them into media events."""
        events = []
        while True:
            try:
                events.append(self.backend_events.get_nowait())
            except Empty:
                break
        return events

    def set_backend_event_callback(self, callback):
        """Attach a passive backend observer used by persistent-task evaluation."""
        self.backend_event_callback = callback

    async def disconnect(self, *, primary=None):
        """Close sockets and the owned container even after partial startup."""
        async with self._disconnect_lock:
            if self._disconnected:
                return
            self._closing = True
            runtime_closed = False

            async def reader_close():
                if self._mock_tasks:
                    tasks = list(self._mock_tasks)
                    for task in tasks:
                        task.cancel()
                    with contextlib.suppress(Exception):
                        await asyncio.gather(*tasks, return_exceptions=True)
                    self._mock_tasks.clear()
                if self.reader:
                    self.reader.cancel()
                    done, _ = await asyncio.wait(
                        {self.reader}, timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT
                    )
                    if not done:
                        raise TimeoutError("Qwen bridge reader did not stop")
                    with contextlib.suppress(asyncio.CancelledError):
                        await self.reader
                    self.reader = None

            async def socket_close():
                if self.ws:
                    await self.ws.close()
                    self.ws = None

            async def runtime_close():
                nonlocal runtime_closed
                await asyncio.to_thread(self.runtime.close)
                runtime_closed = True

            async def trace_close():
                if self._trace:
                    trace, self._trace = self._trace, None
                    await asyncio.to_thread(trace.close)

            try:
                await async_cleanup_steps(
                    [
                        ("bridge_reader", reader_close),
                        ("bridge_socket", socket_close),
                        ("bridge_runtime", runtime_close),
                        ("bridge_trace", trace_close),
                    ],
                    primary=primary if primary is not None else self.failure,
                    records=self.cleanup_errors,
                )
            finally:
                self._disconnected = (
                    self.ws is None
                    and runtime_closed
                    and self._trace is None
                    and (self.reader is None or self.reader.done())
                )
