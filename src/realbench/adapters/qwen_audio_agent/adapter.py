"""Tick adapter for a complete Gateway, orchestrator and native Qwen Code."""

import base64
import threading
import time
from concurrent.futures import wait

from loguru import logger

from realbench.adapters.base import DiscreteTimeAdapter
from realbench.adapters.qwen_audio_agent.config import QWEN_AGENT_INPUT_AUDIO_FORMAT
from realbench.adapters.qwen_audio_agent.provider import QwenAgentProvider
from realbench.config import (
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_SEND_AUDIO_INSTANT,
)
from realbench.data_model.audio import AudioEncoding, AudioFormat
from realbench.environment.execution import decode_tool_call
from realbench.utils.errors import cleanup_steps
from realbench.voice.audio_native.async_loop import BackgroundAsyncLoop
from realbench.voice.audio_native.audio_converter import StreamingPcm16Converter

_SLOW_TICK_BUFFER_SECONDS = 10.0


class DiscreteTimeQwenAgentAdapter(DiscreteTimeAdapter):
    """Translate media and MCP requests; leave all agent decisions to Qwen."""

    def __init__(
        self,
        tick_duration_ms,
        config,
        model=None,
        reasoning_effort=None,
        audio_format=None,
        language=None,
        trace_path=None,
        provider=None,
        send_audio_instant=DEFAULT_SEND_AUDIO_INSTANT,
        mock_clock_ms=None,
    ):
        if reasoning_effort is not None:
            raise ValueError("Configure reasoning on the Qwen system")
        audio_format = audio_format or QWEN_AGENT_INPUT_AUDIO_FORMAT
        if audio_format != QWEN_AGENT_INPUT_AUDIO_FORMAT:
            raise ValueError("qwen_agent expects PCM16 audio at 16 kHz")
        if language not in (None, "en", "en-US", "zh", "zh-CN"):
            raise ValueError(f"Unsupported Qwen Agent language: {language}")
        super().__init__(tick_duration_ms, audio_format, send_audio_instant)
        self.playback_audio_format = AudioFormat(
            encoding=AudioEncoding.PCM_S16LE,
            sample_rate=config.playback_sample_rate,
        )
        self.playback_bytes_per_tick = int(
            self.playback_audio_format.bytes_per_second * tick_duration_ms / 1000
        )
        self.playback = self.playback.__class__(self.playback_audio_format)
        self.realtime_pacing = True
        self.config, self.model = config, model
        self.provider = provider or QwenAgentProvider(
            config,
            trace_path,
            locale="zh-CN" if language in ("zh", "zh-CN") else "en-US",
            mock_clock_ms=mock_clock_ms,
        )
        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False
        self._disconnect_lock = threading.RLock()
        self.cleanup_errors = []
        self._converters = {}
        self._terminal = set()
        self._playback_started = set()
        self._ticks = 0
        self._media_stalled = False
        self._tick_progress = (0.0, "waiting for the background loop")
        self._frontend_state = None
        self._generated_response_buffers = {}
        self._diagnostic_stage = None

    @property
    def is_connected(self):
        """Return whether the live system is connected."""
        return (
            self._connected and not self._media_stalled and self.provider.is_connected
        )

    def enable_diagnostics(self):
        """Enable passive bridge recording before connection."""
        self.provider.diagnostics_enabled = True

    def get_diagnostic_evidence(self):
        """Expose observed backend inputs, without executing native operations."""
        provider = self.provider
        return {
            "status": "complete" if provider.backend_observer_ready else "unavailable",
            "reason": None
            if provider.backend_observer_ready
            else "bridge_backend_observer_not_available",
            "backend_inputs": list(provider.backend_inputs.values()),
            "backend_stage_tracking": getattr(
                provider, "backend_stage_tracking", False
            ),
            "backend_stages": sorted(getattr(provider, "backend_stages", ())),
            "state_observations": list(getattr(provider, "state_observations", [])),
        }

    def get_run_metadata(self):
        """Keep bridge-specific provenance and missing usage knowledge local."""
        count = self.provider.observed_delegation_count
        return {
            "cost_available": False,
            "system_metadata": {
                **self.provider.metadata,
                "backend_delegation": {
                    "count": count,
                    "status": "complete" if count is not None else "unavailable",
                },
                "tick_duration_ms": self.tick_duration_ms,
                "transport": getattr(
                    self.provider, "transport_summary", lambda: None
                )(),
                "cleanup_errors": list(self.cleanup_errors),
            },
        }

    def get_async_evidence_source(self):
        """Return the provider's implementation of the public evidence contract."""
        from realbench.adapters.qwen_audio_agent.evidence import (
            QwenAsyncEvidenceSource,
        )

        if not hasattr(self, "_async_evidence_source"):
            self._async_evidence_source = QwenAsyncEvidenceSource(self)
        return self._async_evidence_source

    def drain_backend_observations(self):
        """Return Qwen backend events for persistent-task projection."""
        from realbench.adapters.qwen_audio_agent.events import QwenEventAdapter

        adapter = QwenEventAdapter()
        return [
            adapter.backend_observation(payload)
            for payload in self.provider.drain_backend_events()
        ]

    def connect(self, system_prompt, tools, vad_config=None, modality="audio"):
        """Boot a fresh system with only the public business environment."""
        if modality != "audio":
            raise ValueError("qwen_agent requires full audio input and output")
        if self._connected:
            self.disconnect()
        self.clear_buffers()
        self._frontend_state = None
        self._next_tick_start = None
        self._cumulative_user_audio_ms = 0
        self._ticks = 0
        self._media_stalled = False
        self._converters.clear()
        self._terminal.clear()
        self._playback_started.clear()
        self._generated_response_buffers.clear()
        self._diagnostic_stage = None
        self._bg_loop.start()
        try:
            self._bg_loop.run_coroutine(
                self._connect(system_prompt, tools),
                timeout=self.config.boot_timeout_seconds + 30,
            )
            self._connected = True
        except BaseException as error:
            self.disconnect(primary=error)
            raise

    async def _connect(self, policy, tools):
        await self.provider.connect(policy, tools)
        if self.provider.input_sample_rate not in (16000, 24000):
            raise ValueError("Qwen bridge must negotiate PCM16 at 16 or 24 kHz")
        self._input_converter = StreamingPcm16Converter(
            input_sample_rate=self.audio_format.sample_rate,
            output_sample_rate=self.provider.input_sample_rate,
        )

    def run_tick(self, user_audio, tick_number=None):
        """Run media continuously, then acknowledge only the capped playback."""
        if not self.is_connected:
            raise RuntimeError("Qwen Agent is not connected")
        self._ticks += 1
        tick_number = self._ticks if tick_number is None else tick_number
        started = time.monotonic()
        self._mark_tick_progress("waiting for the background loop")
        future = self._bg_loop.submit_coroutine(
            self._run_media_tick(user_audio, tick_number)
        )
        warn_at = started + self.tick_duration_ms / 1000 + _SLOW_TICK_BUFFER_SECONDS
        while not future.done():
            progress_at, phase = self._tick_progress
            now = time.monotonic()
            if now >= warn_at:
                logger.warning(f"Qwen media tick {tick_number} is slow: {phase}")
                warn_at = float("inf")
            remaining = self.config.media_stall_timeout_seconds - (now - progress_at)
            if remaining <= 0:
                if self._tick_progress[0] != progress_at:
                    continue
                if not future.cancel():
                    return future.result()
                self._media_stalled = True
                raise TimeoutError(
                    f"Qwen media tick {tick_number} made no progress for "
                    f"{self.config.media_stall_timeout_seconds:g}s: {phase}"
                )
            wait((future,), timeout=min(remaining, warn_at - now))
        return future.result()

    def _mark_tick_progress(self, phase: str):
        self._tick_progress = (time.monotonic(), phase)

    async def _run_media_tick(self, user_audio, tick_number):
        self._mark_tick_progress("sending pending tool results")
        result = await self._async_run_tick(user_audio, tick_number)
        self._mark_tick_progress("acknowledging playback")
        await self._playback_progress()
        return result

    tool_result_recipient = "backend"

    async def _send_tool_result(
        self, call_id: str, result: str, request_response: bool, is_error: bool
    ) -> None:
        await self.provider.send(
            {
                "type": "tool_result",
                "call_id": call_id,
                "content": result,
                "is_error": is_error,
            }
        )
        self._mark_tick_progress("sending pending tool results")

    async def _execute_tick(self, user_audio, tick_number, result, tick_start):
        self._mark_tick_progress("sending caller audio")
        pcm = self._input_converter.convert_input(user_audio)
        context = self._input_context or {}
        stage = context.get("diagnostic_stage")

        async def send_audio(chunk):
            event = {"type": "input_audio", "audio": base64.b64encode(chunk).decode()}
            if (
                stage is not None
                and getattr(self.provider, "backend_stage_tracking", False)
                and stage != self._diagnostic_stage
                and context["sent_duration"] > context["speech"][0]
            ):
                event["stage"] = stage
            await self.provider.send(event)
            if "stage" in event:
                self._diagnostic_stage = stage
            self._mark_tick_progress("sending caller audio")

        async def receive():
            event = await self.provider.next_event()
            return [event]

        self._start_media_receiver(receive, self._process_event)
        await self._send_audio_chunked(
            pcm,
            send_audio,
            pcm_sample_rate=self.provider.input_sample_rate,
        )
        if getattr(self.provider, "failure", None):
            raise self.provider.failure
        self._mark_tick_progress("collecting playback")

    @property
    def has_pending_output(self) -> bool:
        """Include audio responses whose playback has not reached its end receipt."""
        return super().has_pending_output or bool(
            self.playback.received.keys() - self._terminal
        )

    @property
    def backend_request_boundary(self):
        """A native frontend idle signal plus completed physical playback."""
        return self._frontend_state == "idle" and not self.has_pending_output

    def _process_event(self, result, event):
        """Map business requests and media; never expose internal task text."""
        kind = event.get("type")
        if kind == "gateway_event":
            self._collect_generated_text(result, event.get("event") or {})
        if (
            kind == "gateway_event"
            and event.get("event", {}).get("type") == "voice.state"
        ):
            self._frontend_state = event["event"].get("state")
        result.events.append({k: v for k, v in event.items() if k != "audio"})
        if kind == "audio":
            response_id = event["response_id"]
            if response_id in self.playback.cancelled:
                return
            rate = int(event["sample_rate"])
            pcm = base64.b64decode(event["audio"], validate=True)
            if rate <= 0 or len(pcm) % 2:
                raise ValueError("Invalid Qwen PCM16 sample rate or sample alignment")
            if rate == self.playback_audio_format.sample_rate:
                data = pcm
            else:
                converter = self._converters.setdefault(
                    rate,
                    StreamingPcm16Converter(
                        input_sample_rate=rate,
                        output_sample_rate=self.playback_audio_format.sample_rate,
                    ),
                )
                data = converter.convert_output(pcm, rate)
            result.agent_audio_chunks.append((data, response_id))
        elif kind == "audio_done":
            self.playback.completed.add(event["response_id"])
        elif kind == "clear":
            response_id = event.get("response_id")
            ids = [response_id] if response_id else self.playback.received.keys()
            cancellations = self._cancel_playback(result, ids)
            if any(cut.interrupted for cut in cancellations):
                for converter in self._converters.values():
                    converter.reset()
                result.vad_events.append("interrupted")
        elif kind == "tool_call":
            result.tool_calls.append(
                decode_tool_call(
                    event.get("call_id"), event.get("name"), event.get("arguments", {})
                )
            )

    def _collect_generated_text(self, result, event):
        """Collect Qwen response text without treating it as played-audio ASR."""
        event_type = event.get("type") or ""
        if event_type not in {
            "transcript.delta",
            "transcript.final",
            "response.audio_transcript.delta",
            "response.audio_transcript.done",
            "response.output_audio_transcript.delta",
            "response.output_audio_transcript.done",
        }:
            return
        response_id = event.get("responseId") or event.get("response_id")
        text = (
            event.get("content") or event.get("transcript") or event.get("delta") or ""
        )
        from realbench.utils.transcript.generated import sanitize_generated_text

        text = sanitize_generated_text(str(text))
        if not response_id or not text:
            return
        buffer = self._generated_response_buffers.setdefault(
            response_id, {"text": "", "final": False}
        )
        is_final = event_type.endswith("final") or event_type.endswith("done")
        if is_final:
            buffer["text"] = str(text)
            buffer["final"] = True
        elif not buffer["final"]:
            buffer["text"] += str(text)
        result.generated_text.append(
            {
                "response_id": response_id,
                "turn_id": event.get("turnId") or event.get("turn_id"),
                "text": text,
                "source": "qwen_response_transcript",
                "received_monotonic": event.get("received_monotonic"),
                "final": is_final,
            }
        )

    async def _playback_progress(self):
        for response_id, count in list(self.playback.played.items()):
            if count and response_id not in self._playback_started:
                self._playback_started.add(response_id)
                await self._receipt("playback.started", response_id)
        for response_id in self.playback.cancelled - self._terminal:
            await self._receipt("playback.cancelled", response_id)
            self._terminal.add(response_id)
        for response_id in self.playback.completed - self._terminal:
            if (
                self.playback.played.get(response_id, 0)
                >= self.playback.received[response_id]
            ):
                await self._receipt("playback.ended", response_id)
                self._terminal.add(response_id)

    async def _receipt(self, kind, response_id):
        await self.provider.send(
            {"type": "playback", "event": kind, "response_id": response_id}
        )

    def disconnect(self, *, primary=None):
        """Attempt owned cleanup even when the media loop has failed."""
        with self._disconnect_lock:

            def close_connection():
                if self._bg_loop.is_running:
                    self._bg_loop.run_coroutine(
                        self.provider.disconnect(primary=primary)
                        if primary is not None
                        else self.provider.disconnect(),
                        timeout=self.config.boot_timeout_seconds
                        + DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
                    )

            def close_orphaned_runtime():
                runtime = getattr(self.provider, "runtime", None)
                if (
                    runtime is not None
                    and getattr(runtime, "container_id", None) is not None
                ):
                    runtime.close()

            try:
                cleanup_steps(
                    [
                        ("connection", close_connection),
                        ("event_loop", self._bg_loop.stop),
                        ("orphaned_runtime", close_orphaned_runtime),
                    ],
                    primary=primary,
                    records=self.cleanup_errors,
                )
            finally:
                self._connected = False
                self.clear_buffers()
