"""Shared media and lifecycle interface for voice Agent adapters."""

import asyncio
import base64
import inspect
import time
from abc import ABC, abstractmethod
from contextlib import suppress
from typing import Any, Awaitable, Callable, List, Optional, Tuple

from loguru import logger

from realbench.config import (
    DEFAULT_AUDIO_NATIVE_VOIP_PACKET_INTERVAL_MS,
    DEFAULT_SEND_AUDIO_INSTANT,
    TELEPHONY_ULAW_SILENCE,
)
from realbench.data_model.audio import (
    TELEPHONY_AUDIO_FORMAT,
    AudioEncoding,
    AudioFormat,
)
from realbench.data_model.usage import UsageRecord
from realbench.environment.tool import Tool
from realbench.voice.audio_activity import CONFIG as ACTIVITY_CONFIG
from realbench.voice.audio_activity import (
    USER_EVENT_VERSION,
    MediaPlayback,
    SpeechDetector,
)
from realbench.voice.audio_native.tick_result import TickResult


class DiscreteTimeAdapter(ABC):
    """Abstract base class for discrete-time audio native adapters.

    Tasks retain a run_tick() interface. Media receipt, response-scoped playback
    and cancellation run continuously on the background event loop. Tick outputs
    are views of actually presented samples, not fixed-size audio caps.

    Attributes:
        tick_duration_ms: Duration of each tick in milliseconds.
        audio_format: Audio format for the external interface (user audio in,
            agent audio out). Defaults to telephony (8kHz μ-law).
        bytes_per_tick: Maximum agent audio bytes per tick, derived from
            tick_duration_ms and audio_format.

    Usage:
        adapter = SomeAdapter(tick_duration_ms=200)
        adapter.connect(system_prompt, tools, vad_config, modality="audio")

        for tick in range(max_ticks):
            result = adapter.run_tick(user_audio_bytes, tick_number=tick)
            # result.get_played_agent_audio() - actual presentation view
            # result.agent_audio_data - raw audio (for speech detection)
            # result.events - all API events received

        adapter.disconnect()
    """

    vad_config_type: type | None = None
    requires_realtime_input: bool = False

    @classmethod
    def validate_caller_pacing(cls, send_audio_instant: bool) -> None:
        """Reject a run mode the downstream transport cannot deliver."""
        if send_audio_instant and cls.requires_realtime_input:
            raise ValueError(f"{cls.__name__} requires real-time caller audio delivery")

    def __init__(
        self,
        tick_duration_ms: int,
        audio_format: Optional[AudioFormat] = None,
        send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
    ):
        """Initialize the adapter.

        Args:
            tick_duration_ms: Duration of each tick in milliseconds. Must be > 0.
            audio_format: Audio format for the external interface. Defaults to
                telephony (8kHz μ-law). Subclasses may pass a different format
                if their provider uses a non-telephony external format.
            send_audio_instant: If True, send all audio in one call per tick.
                If False, send in VoIP-style 20ms chunks with sleeps.

        Raises:
            ValueError: If tick_duration_ms is <= 0.
        """
        if tick_duration_ms <= 0:
            raise ValueError(f"tick_duration_ms must be > 0, got {tick_duration_ms}")
        self.validate_caller_pacing(send_audio_instant)

        self.tick_duration_ms = tick_duration_ms
        self.audio_format = audio_format or TELEPHONY_AUDIO_FORMAT
        self.playback_audio_format = self.audio_format
        self.bytes_per_tick = int(
            self.audio_format.bytes_per_second * tick_duration_ms / 1000
        )
        self.playback_bytes_per_tick = int(
            self.playback_audio_format.bytes_per_second * tick_duration_ms / 1000
        )
        self.send_audio_instant = send_audio_instant
        self.realtime_pacing = False
        self._next_tick_start: float | None = None
        self.playback = MediaPlayback(self.playback_audio_format)
        self._media_task = None
        self._playback_task = None
        self._stream_result = None
        self._media_rows = []
        self._media_origin = None
        self._played_stream_ms = 0.0
        self._input_context = None
        self._speech_detector = SpeechDetector(self.playback_audio_format.sample_rate)
        self._speech_origin = None
        self._speech_end = None
        self._speech_intervals = []
        self._voip_interval_ms = DEFAULT_AUDIO_NATIVE_VOIP_PACKET_INTERVAL_MS

        # Shared tick state (managed by _async_run_tick template)
        self._tick_count: int = 0
        self._cumulative_user_audio_ms: int = 0
        self._current_item_id: Optional[str] = None
        self._pending_tool_results: List[Tuple] = []

        # Usage ledger. Survives disconnect() (which only clears tick buffers)
        # so the orchestrator can collect usage after the agent is stopped.
        self._usage_records: List[UsageRecord] = []
        self._tick_usage_buffer: List[UsageRecord] = []
        self._current_tick_number: Optional[int] = None

    @abstractmethod
    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any,
        modality: str = "audio",
    ) -> None:
        """Connect to the API and configure the session.

        Args:
            system_prompt: System prompt for the agent.
            tools: List of tools the agent can use.
            vad_config: VAD configuration (e.g., OpenAIVADConfig).
            modality: "audio" for full audio, "audio_in_text_out" for audio input only.
        """
        raise NotImplementedError

    @abstractmethod
    def disconnect(self) -> None:
        """Disconnect from the API and clean up resources."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Check if the adapter is connected to the API."""
        raise NotImplementedError

    @abstractmethod
    def run_tick(
        self,
        user_audio: bytes,
        tick_number: Optional[int] = None,
    ) -> TickResult:
        """Run one tick of the simulation.

        Subclasses implement this to bridge sync/async (e.g., via BackgroundAsyncLoop).
        The async work should delegate to _async_run_tick() which provides the
        shared tick lifecycle (buffering, transcript, etc.).

        Args:
            user_audio: User audio bytes for this tick (in audio_format encoding).
            tick_number: Optional tick number for logging/tracking.

        Returns:
            TickResult with capped audio, proportional transcript, events.
        """
        raise NotImplementedError

    def send_tool_result(
        self,
        call_id: str,
        result: str,
        request_response: bool = True,
        is_error: bool = False,
    ) -> None:
        """Queue a tool result to be sent in the next tick."""
        self._pending_tool_results.append((call_id, result, request_response, is_error))
        logger.debug(f"Queued tool result for call_id={call_id}")

    def clear_buffers(self) -> None:
        """Reset all internal tick state.

        Note: the usage ledger is deliberately NOT cleared — usage must
        survive disconnect() so it can be collected at simulation end.
        """
        if self._media_task is not None:
            task, self._media_task = self._media_task, None
            if not task.done() and task.get_loop().is_running():
                task.get_loop().call_soon_threadsafe(task.cancel)
            elif task.done() and not task.cancelled():
                task.exception()
        if self._playback_task is not None:
            task, self._playback_task = self._playback_task, None
            if not task.done() and task.get_loop().is_running():
                task.get_loop().call_soon_threadsafe(task.cancel)
            elif task.done() and not task.cancelled():
                task.exception()
        self._stream_result = None
        # Input and playback can use different encodings and sample rates.
        self.playback = MediaPlayback(self.playback_audio_format)
        self._media_rows = []
        self._media_origin = None
        self._played_stream_ms = 0.0
        self._speech_detector = SpeechDetector(self.playback_audio_format.sample_rate)
        self._speech_origin = self._speech_end = None
        self._speech_intervals = []
        self._next_tick_start = None
        self._pending_tool_results.clear()
        self._current_item_id = None

    # -----------------------------------------------------------------------
    # Usage tracking
    # -----------------------------------------------------------------------

    def record_usage(self, record: UsageRecord) -> None:
        """Record a usage observation from the provider.

        Appends to the session ledger (returned by get_usage_records) and to
        the current tick's buffer (drained into TickResult.usage_records).
        """
        if record.tick_number is None:
            record.tick_number = self._current_tick_number
        self._usage_records.append(record)
        self._tick_usage_buffer.append(record)

    def get_usage_records(self) -> List[UsageRecord]:
        """All usage records collected over the adapter's lifetime.

        Safe to call after disconnect(). Subclasses may override to append
        live counters (e.g. LiveKit's cumulative STT audio meter).
        """
        return list(self._usage_records)

    # -----------------------------------------------------------------------
    # Tick lifecycle template
    # -----------------------------------------------------------------------

    async def _async_run_tick(self, user_audio: bytes, tick_number: int) -> TickResult:
        """Template method for the tick lifecycle.

        Send the next user input while the persistent receiver continues processing
        protocol events. Snapshot actually played samples and precise timestamps;
        leave future audio in the shared presentation queue.
        """
        self._media_loop = asyncio.get_running_loop()
        tick_start = time.monotonic()
        if self._media_origin is None:
            self._media_origin = tick_start
        self._current_tick_number = tick_number
        await self._flush_pending_tool_results()
        if self._stream_result is None:
            self._stream_result = TickResult(
                tick_number=tick_number,
                audio_sent_bytes=len(user_audio),
                audio_sent_duration_ms=len(user_audio)
                / self.audio_format.bytes_per_second
                * 1000,
                bytes_per_tick=self.playback_bytes_per_tick,
                bytes_per_second=self.playback_audio_format.bytes_per_second,
                silence_byte=(
                    TELEPHONY_ULAW_SILENCE
                    if self.playback_audio_format.encoding == AudioEncoding.ULAW
                    else b"\0" * self.playback_audio_format.sample_width
                ),
                playback_audio_format=self.playback_audio_format,
            )
        live = self._stream_result
        live.tick_number = tick_number
        live.cumulative_user_audio_at_tick_start_ms = self._cumulative_user_audio_ms
        live.audio_sent_bytes = len(user_audio)
        live.audio_sent_duration_ms = (
            len(user_audio) / self.audio_format.bytes_per_second * 1000
        )
        live.user_audio_data = user_audio
        if self._playback_task is None:
            self._playback_task = asyncio.create_task(self._pace_playback())
        try:
            await self._execute_tick(user_audio, tick_number, live, tick_start)
        except BaseException:
            for attr in ("_media_task", "_playback_task"):
                task = getattr(self, attr)
                setattr(self, attr, None)
                if task is not None and not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
            raise
        remaining = self.tick_duration_ms / 1000 - (time.monotonic() - tick_start)
        if remaining > 0:
            await asyncio.sleep(remaining)
        for task in (self._media_task, self._playback_task):
            if task is not None and task.done():
                task.result()
        ended = time.monotonic()
        self._drain_playback(ended)
        rows, self._media_rows = self._media_rows, []
        result = live.model_copy(deep=True)
        result.media_timeline = rows
        result.media_origin = self._media_origin
        result.playback_audio_format = self.playback_audio_format
        result.media_cutoff = ended
        result.speech_config = dict(ACTIVITY_CONFIG)
        result.speech_intervals = [list(r) for r in self._speech_intervals]
        self._speech_intervals = []
        result.contains_speech = bool(result.speech_intervals)
        # Compatibility audio is a presentation view, including leading silence.
        output_rows = [r for r in rows if r["role"] == "agent"]
        start = min([tick_start] + [r["start"] for r in output_rows])
        media_format = self.playback_audio_format
        count = round((ended - start) * media_format.bytes_per_second)
        width = media_format.bytes_per_sample
        count -= count % width
        silence = {
            AudioEncoding.ULAW: TELEPHONY_ULAW_SILENCE,
            AudioEncoding.ALAW: b"\xd5",
            AudioEncoding.PCM_U8: b"\x80",
        }.get(
            media_format.encoding, b"\0" * media_format.sample_width
        ) * media_format.channels
        output = bytearray(silence * (count // width))
        result.agent_audio_chunks = []
        for row in output_rows:
            data = base64.b64decode(row["audio"])
            offset = round((row["start"] - start) * media_format.bytes_per_second)
            offset -= offset % width
            output[offset : offset + len(data)] = data
            result.agent_audio_chunks.append((data, row.get("response_id")))
        result.played_audio = bytes(output)
        result.playback_start_monotonic = start
        result.played_stream_start_ms = self._played_stream_ms
        result.played_stream_duration_ms = (
            len(output) / media_format.bytes_per_second * 1000
        )
        self._played_stream_ms += result.played_stream_duration_ms
        result.speaking_now = bool(
            result.speech_intervals
            and result.speech_intervals[-1][1]
            >= ended - ACTIVITY_CONFIG["frame_ms"] / 1000
        )
        result.tick_sim_duration_ms = (ended - tick_start) * 1000
        result.usage_records = list(self._tick_usage_buffer)
        self._tick_usage_buffer.clear()
        self._cumulative_user_audio_ms += int(live.audio_sent_duration_ms)
        for field in (
            "events",
            "vad_events",
            "tool_calls",
            "generated_text",
            "media_tool_calls",
        ):
            setattr(live, field, [])
        live.playback_cancellations = None
        live.was_truncated = False
        live.truncated_audio_bytes = 0
        return result

    async def _pace_playback(self):
        """Advance detection and playback acknowledgements independently of ticks."""
        while True:
            await asyncio.sleep(ACTIVITY_CONFIG["frame_ms"] / 1000)
            self._drain_playback()
            await self._playback_progress()

    async def _playback_progress(self):
        """Optional protocol receipts for actually presented samples."""

    def finish_media(self):
        """Stop presentation at call end and return any samples played between ticks."""
        loop = getattr(self, "_media_loop", None)
        if loop is None or not loop.is_running() or self._stream_result is None:
            return None
        return asyncio.run_coroutine_threadsafe(self._finish_media(), loop).result(
            timeout=10
        )

    def flush_tool_results(self) -> None:
        """Deliver queued results while the transport is still connected."""
        if not self._pending_tool_results or not self.is_connected:
            return
        loop = getattr(self, "_media_loop", None)
        if loop is None or not loop.is_running():
            raise RuntimeError(
                "Cannot deliver tool results without a running media loop"
            )
        self._pending_tool_results[:] = [
            (call_id, result, False, is_error)
            for call_id, result, _, is_error in self._pending_tool_results
        ]
        future = asyncio.run_coroutine_threadsafe(
            self._flush_pending_tool_results(), loop
        )
        try:
            future.result(timeout=10)
        except TimeoutError:
            future.cancel()
            raise

    async def _finish_media(self):
        task, self._media_task = self._media_task, None
        if task is not None:
            if task.done():
                task.exception() if not task.cancelled() else None
            else:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        task, self._playback_task = self._playback_task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        ended = time.monotonic()
        self._drain_playback(ended)
        self.playback.cancel(at=ended)
        # Flush the last partial detection window at the actual playback cutoff.
        self._drain_playback(ended)
        rows, self._media_rows = self._media_rows, []
        intervals, self._speech_intervals = self._speech_intervals, []
        return dict(media_timeline=rows, speech_intervals=intervals, media_cutoff=ended)

    def _drain_playback(self, until=None):
        from realbench.data_model.audio import AudioData
        from realbench.voice.utils.audio_preprocessing import convert_to_pcm16

        for row in self.playback.drain(until):
            pcm = convert_to_pcm16(
                AudioData(
                    data=base64.b64decode(row["audio"]),
                    format=self.playback_audio_format,
                )
            ).data
            # Provider chunks must contain complete PCM16 samples before RMS
            # framing. A malformed trailing byte cannot define speech time.
            if len(pcm) % 2:
                pcm = pcm[:-1]
            if self.playback_audio_format.channels == 2:
                import audioop

                pcm = audioop.tomono(pcm, 2, 0.5, 0.5)
            if (
                self._speech_end is None
                or abs(row["start"] - self._speech_end)
                > 1 / self.playback_audio_format.sample_rate
            ):
                if self._speech_origin is not None:
                    self._speech_intervals.extend(
                        [
                            [self._speech_origin + a, self._speech_origin + b]
                            for a, b in self._speech_detector.feed(b"", final=True)
                        ]
                    )
                self._speech_detector = SpeechDetector(
                    self.playback_audio_format.sample_rate
                )
                self._speech_origin = row["start"]
            intervals = self._speech_detector.feed(pcm)
            self._speech_intervals.extend(
                [
                    [self._speech_origin + a, self._speech_origin + b]
                    for a, b in intervals
                ]
            )
            self._speech_end = row["end"]
            self._media_rows.append(row)
        if not self.playback.queue and self._speech_origin is not None:
            self._speech_intervals.extend(
                [
                    [self._speech_origin + a, self._speech_origin + b]
                    for a, b in self._speech_detector.feed(b"", final=True)
                ]
            )
            self._speech_origin = None
            self._speech_end = None

    def _cancel_playback(self, result, response_ids):
        """Apply a downstream cancellation to the shared playback clock."""
        at = self.playback.clock()
        self._drain_playback(at)
        cancellations = self.playback.cancel_responses(response_ids, at)
        if result.playback_cancellations is None:
            result.playback_cancellations = []
        result.playback_cancellations.extend(cancellations)
        result.was_truncated |= any(row.interrupted for row in cancellations)
        result.truncated_audio_bytes += sum(
            row.discarded_bytes for row in cancellations
        )
        return cancellations

    async def _media_event(self, handler, event):
        at = self.playback.clock()
        self._drain_playback(at)
        live = self._stream_result
        live.agent_audio_chunks = []
        previous_tools = len(live.tool_calls)
        answer = handler(live, event)
        if inspect.isawaitable(answer):
            await answer
        for call in live.tool_calls[previous_tools:]:
            live.media_tool_calls.append(dict(call_id=call.id, started_mono=at))
        received = (
            event.get("received_monotonic")
            if isinstance(event, dict)
            else getattr(event, "received_monotonic", None)
        )
        for data, response_id in live.agent_audio_chunks:
            if response_id in self.playback.cancelled:
                live.truncated_audio_bytes += len(data)
            else:
                self.playback.append(data, response_id, received)
        live.agent_audio_chunks = []

    def _start_media_receiver(self, receive, handler):
        """Keep receiving and scheduling playback while task ticks are idle."""
        if self._media_task is not None:
            return

        async def pump():
            while True:
                for event in await receive():
                    await self._media_event(handler, event)
                await asyncio.sleep(0)

        self._media_task = asyncio.create_task(pump())

    @abstractmethod
    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        """Provider-specific tick execution. Mutate result in place.

        Args:
            user_audio: User audio bytes (in external format).
            tick_number: Current tick number.
            result: TickResult to populate with events, audio, etc.
            tick_start: asyncio loop time when the tick started. Use this
                to compute remaining time for receive_events_for_duration().

        Responsibilities:
        - Convert audio format if needed
        - Send audio to provider API
        - Receive events for the remaining tick duration
        - Process events (append to result.agent_audio_chunks,
          result.tool_calls, result.vad_events, result.events)
        - Map protocol interruptions to _cancel_playback() for the affected IDs
        """
        raise NotImplementedError

    def enable_diagnostics(self):
        """Enable optional passive diagnostics; ordinary providers need no setup."""
        return None

    def get_diagnostic_evidence(self):
        """Return only evidence exposed by this tested system."""
        return {"status": "not_applicable"}

    def get_run_metadata(self):
        """Return public run provenance, available after shutdown."""
        return {
            "system_metadata": {
                "backend_delegation": {"count": None, "status": "unavailable"}
            }
        }

    @property
    def has_pending_output(self) -> bool:
        """Expose buffered media and tool replies without altering playback."""
        return bool(self.playback.pending_chunks() or self._pending_tool_results)

    async def _flush_pending_tool_results(self) -> None:
        """Transmit accepted results in order, removing each successful send."""
        while self._pending_tool_results:
            row = self._pending_tool_results[0]
            await self._send_tool_result(*row)
            del self._pending_tool_results[0]
            recorder = getattr(self, "diagnostic_recorder", None)
            if recorder is not None:
                call_id, result, _, error = row
                recorder.tool_delivered(
                    call_id,
                    viewer="backend",
                    delivery={
                        "recipient": self.tool_result_recipient,
                        "result": result,
                        "error": error,
                    },
                )

    # Providers with one model session can identify the speech recipient.
    tool_result_recipient: str | None = None

    async def _send_tool_result(
        self, call_id: str, result: str, request_response: bool, is_error: bool
    ) -> None:
        """Encode and send one tool result over the downstream protocol."""
        raise NotImplementedError

    # -----------------------------------------------------------------------
    # Shared helpers
    # -----------------------------------------------------------------------

    def _record_input(self, data, fraction):
        context = self._input_context
        if context is None:
            return
        now = time.monotonic()
        duration = context["duration"] * fraction
        context.setdefault("started", now)
        offset = context.get("sent_duration", 0.0)
        start = max(now, context["started"] + offset)
        context["sent_duration"] = offset + duration
        speech = context["speech"]
        left, right = max(offset, speech[0]), min(offset + duration, speech[1])
        row = dict(
            role="user",
            start=start,
            end=start + duration,
            speech_intervals=[[start + left - offset, start + right - offset]]
            if right > left
            else [],
            utterance_ids=context["utterance_ids"],
            audio=base64.b64encode(
                context["audio"][
                    round(offset * self.audio_format.bytes_per_second) : round(
                        (offset + duration) * self.audio_format.bytes_per_second
                    )
                ]
            ).decode(),
            format=self.audio_format.model_dump(mode="json"),
        )
        if "event_kind" in context:
            row["user_event_kind"] = context["event_kind"]
            row["user_event_version"] = USER_EVENT_VERSION
            row["independent_user_events"] = []
            for event in context.get("independent_events", []):
                a, b = (
                    max(offset, event["range"][0]),
                    min(offset + duration, event["range"][1]),
                )
                if b > a:
                    row["independent_user_events"].append(
                        dict(
                            id=event["id"],
                            kind=event["kind"],
                            intervals=[[start + a - offset, start + b - offset]],
                        )
                    )
        self._media_rows.append(row)

    def _caller_packet_size(self, sample_rate: int, sample_width: int) -> int:
        """Return one evaluation packet's size in whole audio samples."""
        return max(1, round(sample_rate * self._voip_interval_ms / 1000)) * sample_width

    async def _send_audio_chunked(
        self,
        audio: bytes,
        send_fn: Callable[[bytes], Awaitable[None]],
        *,
        pcm_sample_rate: int | None = None,
    ) -> None:
        """Send audio either instantly or in VoIP-style chunks.

        Args:
            audio: Audio bytes to send (in provider's format).
            send_fn: Async callable that sends a chunk to the provider.
            pcm_sample_rate: Transport rate when converted to mono PCM16.
        """
        if len(audio) == 0:
            return
        if self.send_audio_instant:
            self._record_input(audio, 1.0)
            await send_fn(audio)
        else:
            if pcm_sample_rate is None:
                rate = self.audio_format.sample_rate
                sample_width = self.audio_format.bytes_per_sample
            else:
                rate, sample_width = pcm_sample_rate, 2
            chunk_size = self._caller_packet_size(rate, sample_width)
            loop = asyncio.get_running_loop()
            started = loop.time()
            for offset in range(0, len(audio), chunk_size):
                chunk = audio[offset : offset + chunk_size]
                self._record_input(chunk, len(chunk) / len(audio))
                await send_fn(chunk)
                deadline = started + (offset + len(chunk)) / (rate * sample_width)
                await asyncio.sleep(max(0.0, deadline - loop.time()))
