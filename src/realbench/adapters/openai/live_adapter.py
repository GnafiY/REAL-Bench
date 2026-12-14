"""Discrete-time adapter for the OpenAI Live frontend and delegated backend."""

import base64
import hashlib
import time
from pathlib import Path

from loguru import logger

from realbench.adapters.openai.discrete_time_adapter import DiscreteTimeOpenAIAdapter
from realbench.adapters.openai.events import AudioDeltaEvent, ResponseCancelledEvent
from realbench.adapters.openai.live_provider import (
    LiveDisconnected,
    LiveInputTranscriptDelta,
    LiveTranscriptDelta,
    OpenAILiveProvider,
)
from realbench.config import DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE
from realbench.data_model.audio import TELEPHONY_AUDIO_FORMAT, AudioFormat
from realbench.data_model.live_config import LiveConfig
from realbench.voice.audio_native.async_loop import BackgroundAsyncLoop
from realbench.voice.audio_native.audio_converter import (
    StreamingPcm16Converter,
    StreamingTelephonyConverter,
)
from realbench.voice.audio_native.tick_result import TickResult

# Live WebSocket media has no guaranteed utterance identifier.
LIVE_PHRASE_GAP_SECONDS = 0.35


class DiscreteTimeOpenAILiveAdapter(DiscreteTimeOpenAIAdapter):
    """Translate continuous Live media into the shared playback and tool contract."""

    tool_result_recipient = "backend"

    def __init__(
        self,
        *,
        tick_duration_ms: int,
        model: str,
        config: LiveConfig,
        reasoning_effort: str | None = None,
        send_audio_instant: bool = False,
        audio_format: AudioFormat | None = None,
        trace_path: Path | None = None,
        provider: OpenAILiveProvider | None = None,
    ) -> None:
        if (
            audio_format is not None
            and audio_format != TELEPHONY_AUDIO_FORMAT
            and (not audio_format.is_pcm16 or audio_format.channels != 1)
        ):
            raise ValueError("OpenAI Live requires telephony μ-law or mono PCM16 audio")
        super().__init__(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            provider=provider,
            audio_format=audio_format,
        )
        self.model = model
        self.realtime_pacing = True
        self._bg_loop = BackgroundAsyncLoop(executor_workers=2)
        self._live_config = config
        self._live_reasoning_effort = reasoning_effort
        self._trace_path = trace_path
        rate = DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE
        self._pcm_output_converter = None
        if self.audio_format == TELEPHONY_AUDIO_FORMAT:
            self._converter = StreamingTelephonyConverter(
                input_sample_rate=rate, output_sample_rate=rate
            )
        else:
            external_rate = self.audio_format.sample_rate
            self._converter = StreamingPcm16Converter(external_rate, rate)
            self._pcm_output_converter = StreamingPcm16Converter(rate, external_rate)
        self._played_audio_bytes = 0
        self._received_audio_bytes = 0
        self._received_audio_hash = hashlib.sha256()
        self._played_audio_hash = hashlib.sha256()
        self._max_buffered_audio_bytes = 0
        self.barge_discarded_bytes = 0
        self._caller_active = False
        self._last_speech_packet = None
        self._cut_anonymous_speech = False
        self._cut_item_id = None

    @property
    def provider(self) -> OpenAILiveProvider:
        if self._provider is None:
            self._provider = OpenAILiveProvider(
                model=self.model,
                config=self._live_config,
                reasoning_effort=self._live_reasoning_effort,
                trace_path=self._trace_path,
            )
        return self._provider

    @property
    def disconnect_reason(self) -> str | None:
        return self._provider.disconnect_reason if self._provider is not None else None

    def connect(self, system_prompt, tools, vad_config=None, modality="audio") -> None:
        if self._connected:
            self.disconnect()
        if (
            self._owns_provider
            and self._provider is not None
            and self._provider._closing
        ):
            self._provider = None
        super().connect(system_prompt, tools, vad_config, modality)

    async def _flush_pending_tool_results(self) -> None:
        try:
            await super()._flush_pending_tool_results()
        except LiveDisconnected:
            # Keep receiving the final frames for grading.
            pass

    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        try:
            await super()._execute_tick(
                self._converter.convert_input(user_audio),
                tick_number,
                result,
                tick_start,
                pcm_sample_rate=DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
            )
        except LiveDisconnected:
            # The receive loop delivers the close after preceding events.
            pass

    async def _process_event(self, result: TickResult, event: object) -> None:
        if isinstance(event, LiveInputTranscriptDelta):
            result.events.append(event)
            result.vad_events.append("speech_started")
            return
        if isinstance(event, LiveTranscriptDelta):
            result.events.append(event)
            if event.delta:
                result.generated_text.append(
                    {
                        "response_id": event.response_id,
                        "text": event.delta,
                        "source": "live_response_transcript",
                        "received_monotonic": event.received_monotonic,
                        "final": False,
                    }
                )
            return
        if isinstance(event, ResponseCancelledEvent):
            # Some gateways send an explicit frontend cancellation. The shared
            # player handles named items, but Live can also stream anonymous audio.
            before = result.truncated_audio_bytes
            await super()._process_event(result, event)
            self.barge_discarded_bytes += result.truncated_audio_bytes - before
            if None in self.playback.cancelled:
                # None is shared by future utterances. Suppress only the tail
                # of this acoustic phrase, using the usual Live phrase boundary.
                self.playback.cancelled.discard(None)
                self._cut_anonymous_speech = True
            return
        if isinstance(event, AudioDeltaEvent):
            pcm = base64.b64decode(event.delta)
            audio = (
                self._converter.convert_output(pcm)
                if self._pcm_output_converter is None
                else self._pcm_output_converter.convert_output(
                    pcm, DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE
                )
            )
            self._received_audio_bytes += len(audio)
            self._received_audio_hash.update(audio)
            at = event.received_monotonic or time.monotonic()
            # The Live gateway can omit utterance IDs. It sends the adapter
            # only non-silent packets; a gap starts a new acoustic phrase.
            if (
                self._last_speech_packet is None
                or at - self._last_speech_packet > LIVE_PHRASE_GAP_SECONDS
            ):
                self._cut_anonymous_speech = False
            self._last_speech_packet = at
            if self._caller_active:
                self._cut_item_id = event.item_id
                self._cut_anonymous_speech = event.item_id is None
            cut = (
                self._cut_anonymous_speech
                if event.item_id is None
                else event.item_id == self._cut_item_id
            )
            if cut or self._caller_active or event.item_id in self.playback.cancelled:
                self.barge_discarded_bytes += len(audio)
                result.truncated_audio_bytes += len(audio)
                result.was_truncated = True
                return
            event = event.model_copy(
                update={"delta": base64.b64encode(audio).decode("ascii")}
            )
        await super()._process_event(result, event)

    def run_tick(self, user_audio: bytes, tick_number: int | None = None) -> TickResult:
        result = super().run_tick(user_audio, tick_number)
        played = result.agent_audio_data
        self._played_audio_bytes += len(played)
        self._played_audio_hash.update(played)
        self._max_buffered_audio_bytes = max(
            self._max_buffered_audio_bytes,
            self._received_audio_bytes
            - self._played_audio_bytes
            - self.barge_discarded_bytes,
        )
        return result

    def _set_caller_active(self, active: bool) -> None:
        self._caller_active = active
        if not active:
            return
        at = time.monotonic()
        self._drain_playback(at)
        pending = self.playback.pending_chunks(at)
        recent = (
            self._last_speech_packet is not None
            and at - self._last_speech_packet <= LIVE_PHRASE_GAP_SECONDS
        )
        if not pending and not recent:
            return
        self._cut_item_id = self._current_item_id
        self._cut_anonymous_speech = self._cut_item_id is None
        discarded = sum(len(data) for data, _ in pending)
        self.playback.cancel(at=at)
        self.barge_discarded_bytes += discarded
        if self._stream_result is not None:
            self._stream_result.was_truncated = True
            self._stream_result.truncated_audio_bytes += discarded
        self.provider._record("local_barge_in", {"discarded_queue_bytes": discarded})

    def signal_caller_speech(self, active: bool) -> None:
        if self._live_config.audio_only_caller or not self.is_connected:
            return
        try:
            loop = getattr(self, "_media_loop", None)
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(self._set_caller_active, active)
            else:
                self._caller_active = active
            self.provider.signal_caller_speech(active)
        except (ConnectionError, AttributeError):
            logger.debug("Live caller speech signal dropped")

    def cancel_in_progress_response(self) -> None:
        if self._live_config.audio_only_caller or not self.is_connected:
            return
        try:
            self.provider.cancel_in_progress_response()
        except (ConnectionError, AttributeError):
            logger.debug("Live barge-in cancel dropped")

    def get_run_metadata(self):
        provider = self._provider
        if provider is None:
            return super().get_run_metadata()
        config = self._live_config
        reasoning_effort = self._live_reasoning_effort
        count = provider.observed_delegation_count
        return {
            "cost_available": False,
            "system_metadata": {
                "backend_delegation": {
                    "count": count,
                    "status": "complete" if count is not None else "unavailable",
                },
                "live_backend_history": provider.backend_history_summary(),
                "openai_live": {
                    "session_id": provider.session_id,
                    "model": provider.model,
                    "transport": "ws" if provider._ws_transport else "webrtc",
                    "delegation_mode": config.delegation_mode,
                    "backend_model": config.backend_model,
                    "backend_reasoning_effort": (
                        config.backend_reasoning_effort
                        if reasoning_effort is None
                        else reasoning_effort
                    ),
                    "backend_max_output_tokens": config.backend_max_output_tokens,
                    "backend_verbosity": config.backend_verbosity,
                    "voice": config.voice,
                    "delegation_count": provider.delegation_count,
                    "disconnect_reason": provider.disconnect_reason,
                },
            },
        }

    async def _async_disconnect(self) -> None:
        delivered_and_pending = self._played_audio_hash.copy()
        buffered_bytes = 0
        for audio, _ in self.playback.pending_chunks():
            delivered_and_pending.update(audio)
            buffered_bytes += len(audio)
        self.provider._record(
            "audio_delivery",
            {
                "received_bytes": self._received_audio_bytes,
                "played_bytes": self._played_audio_bytes,
                "buffered_bytes": buffered_bytes,
                "barge_discarded_bytes": self.barge_discarded_bytes,
                "audio_accounted_for": self._received_audio_bytes
                == self._played_audio_bytes
                + buffered_bytes
                + self.barge_discarded_bytes,
                "audio_preserved_in_order": (
                    delivered_and_pending.digest() == self._received_audio_hash.digest()
                    and self._played_audio_bytes + buffered_bytes
                    == self._received_audio_bytes
                ),
                "max_buffer_ms": self._max_buffered_audio_bytes
                * 1000
                / self.audio_format.bytes_per_second,
            },
        )
        if self._owns_provider:
            await self.provider.disconnect()

    def disconnect(self) -> None:
        super().disconnect()
        self._converter.reset()
        if self._pcm_output_converter is not None:
            self._pcm_output_converter.reset()

    def clear_buffers(self) -> None:
        super().clear_buffers()
        self._played_audio_bytes = 0
        self._received_audio_bytes = 0
        self._received_audio_hash = hashlib.sha256()
        self._played_audio_hash = hashlib.sha256()
        self._max_buffered_audio_bytes = 0
        self.barge_discarded_bytes = 0
        self._caller_active = False
        self._last_speech_packet = None
        self._cut_anonymous_speech = False
        self._cut_item_id = None
