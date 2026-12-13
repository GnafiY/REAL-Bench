"""Discrete-time audio native adapter for xAI Grok Voice Agent API.

This adapter provides a tick-based interface for xAI Realtime API, designed
for discrete-time simulation where audio time is the primary clock.

Key features:
- Tick-based interface via run_tick()
- Native G.711 μ-law support (NO audio conversion needed!)
- Audio capping: max bytes_per_tick of agent audio per tick
- Audio buffering: excess agent audio carries to next tick
- Interruption handling via VAD speech_started events

Usage:
    adapter = DiscreteTimeXAIAdapter(
        tick_duration_ms=1000,
        send_audio_instant=True,
    )
    adapter.connect(system_prompt, tools, vad_config)

    for tick in range(max_ticks):
        result = adapter.run_tick(user_audio_bytes, tick_number=tick)
        # result.get_played_agent_audio() - capped agent audio (telephony format)
        # result.tool_calls - function calls

    adapter.disconnect()

Reference: https://docs.x.ai/docs/guides/voice/agent
"""

import base64
from typing import Any, List, Optional

from loguru import logger

from realbench.adapters.base import DiscreteTimeAdapter
from realbench.adapters.xai.events import (
    XAIAudioDeltaEvent,
    XAIAudioDoneEvent,
    XAIFunctionCallArgumentsDoneEvent,
    XAIInputTranscriptionCompletedEvent,
    XAIResponseDoneEvent,
    XAISpeechStartedEvent,
    XAISpeechStoppedEvent,
    XAITimeoutEvent,
)
from realbench.adapters.xai.provider import (
    XAIAudioFormat,
    XAIRealtimeProvider,
    XAIVADConfig,
)
from realbench.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
    DEFAULT_SEND_AUDIO_INSTANT,
    DEFAULT_XAI_MODEL,
    DEFAULT_XAI_VOICE,
)
from realbench.data_model.usage import UsageRecord
from realbench.environment.execution import decode_tool_call
from realbench.environment.tool import Tool
from realbench.voice.audio_native.async_loop import BackgroundAsyncLoop
from realbench.voice.audio_native.languages import xai_language_hint
from realbench.voice.audio_native.tick_result import (
    TickResult,
)

# xAI with G.711 μ-law at 8kHz = 8000 bytes per second (1 byte per sample)


class DiscreteTimeXAIAdapter(DiscreteTimeAdapter):
    """Adapter for discrete-time full-duplex simulation with xAI Grok Voice Agent API.

    Implements DiscreteTimeAdapter for xAI Realtime API.

    This adapter runs an async event loop in a background thread to communicate
    with the xAI API, while exposing a synchronous interface for the agent
    and orchestrator.

    Key advantage: xAI natively supports G.711 μ-law at 8kHz, so NO audio
    conversion is needed! Audio passes through directly.

    Attributes:
        tick_duration_ms: Duration of each tick in milliseconds.
        bytes_per_tick: Audio bytes per tick (8kHz μ-law = 8000 bytes/sec).
        send_audio_instant: If True, send audio in one call per tick.
            If False, send in 20ms chunks with sleeps (VoIP-style streaming).
        provider: Optional provider instance. Created lazily if not provided.
    """

    vad_config_type = XAIVADConfig

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        provider: Optional[XAIRealtimeProvider] = None,
        voice: str = DEFAULT_XAI_VOICE,
        language: Optional[str] = None,
    ):
        """Initialize the discrete-time xAI adapter.

        Args:
            tick_duration_ms: Duration of each tick in milliseconds. Must be > 0.
            send_audio_instant: If True, send audio in one call (discrete-time mode).
            model: Model to use (e.g. grok-voice-think-fast-2.0). Defaults to
                DEFAULT_XAI_MODEL.
            reasoning_effort: "high" or "none". If None, the API default
                ("high") applies.
            provider: Optional provider instance. Created lazily if not provided.
            voice: Voice to use (lowercase voice ID). Default: ara.
            language: Resolved run language, mapped to the ASR language hint.
        """
        if reasoning_effort is not None and reasoning_effort not in ("high", "none"):
            raise ValueError(
                f"xAI reasoning_effort must be 'high' or 'none' "
                f"(got '{reasoning_effort}')"
            )
        super().__init__(tick_duration_ms, send_audio_instant=send_audio_instant)

        self.model = model or DEFAULT_XAI_MODEL
        self.reasoning_effort = reasoning_effort
        self.voice = voice
        self.language = language

        # Provider - created lazily if not provided
        self._provider = provider
        self._owns_provider = provider is None

        # Async event loop management
        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False

        # Scopes the cumulative session-audio usage meter per connection
        self._session_counter = 0

    @property
    def provider(self) -> XAIRealtimeProvider:
        """Get the provider, creating it if needed."""
        if self._provider is None:
            self._provider = XAIRealtimeProvider(
                model=self.model,
                voice=self.voice,
                language_hint=(xai_language_hint(self.language)),
                audio_format=XAIAudioFormat.PCMU,  # G.711 μ-law
            )
        return self._provider

    @property
    def is_connected(self) -> bool:
        """Check if connected to the API."""
        return self._connected and self._bg_loop.is_running

    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any = None,
        modality: str = "audio",
    ) -> None:
        """Connect to the xAI API and configure the session.

        Args:
            system_prompt: System prompt for the agent.
            tools: List of tools the agent can use.
            vad_config: VAD configuration. Defaults to server VAD.
            modality: Ignored (xAI always uses audio).
        """
        if self._connected:
            logger.warning("Already connected, disconnecting first")
            self.disconnect()

        # Default VAD config
        if vad_config is None:
            vad_config = XAIVADConfig()

        self._bg_loop.start()

        try:
            self._bg_loop.run_coroutine(
                self._async_connect(system_prompt, tools, vad_config),
                timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
            )
            self._connected = True
            self._session_counter += 1
            logger.info(
                f"DiscreteTimeXAIAdapter connected to xAI API "
                f"(tick={self.tick_duration_ms}ms, bytes_per_tick={self.bytes_per_tick})"
            )
        except Exception as e:
            logger.error(f"DiscreteTimeXAIAdapter failed to connect: {e}")
            self._bg_loop.stop()
            raise RuntimeError(f"Failed to connect to xAI API: {e}") from e

    async def _async_connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: XAIVADConfig,
    ) -> None:
        """Async connection and configuration."""
        await self.provider.connect()
        await self.provider.configure_session(
            system_prompt=system_prompt,
            tools=tools,
            vad_config=vad_config,
            reasoning_effort=self.reasoning_effort,
        )

    def _make_audio_usage_record(self) -> Optional[UsageRecord]:
        """Cumulative session-audio meter — xAI's voice agent billing basis.

        xAI bills per audio-minute of session time. In the discrete-time
        simulation, cumulative user audio equals elapsed session audio time.
        Cumulative semantics + per-session scope keep re-reads and the final
        flush at disconnect from double counting.
        """
        if self._cumulative_user_audio_ms <= 0:
            return None
        return UsageRecord(
            provider="xai",
            model=self.model,
            component="realtime",
            semantics="cumulative",
            scope_id=f"audio-session-{self._session_counter}",
            audio_input_seconds=self._cumulative_user_audio_ms / 1000,
        )

    def get_usage_records(self) -> List[UsageRecord]:
        """Ledger records plus the live session-audio meter (if connected)."""
        records = super().get_usage_records()
        live_audio = self._make_audio_usage_record()
        if live_audio is not None:
            records.append(live_audio)
        return records

    def disconnect(self) -> None:
        """Disconnect from the API and clean up resources."""
        if not self._connected:
            return

        # Flush the session-audio meter before the counter is reset below.
        audio_record = self._make_audio_usage_record()
        if audio_record is not None:
            self._usage_records.append(audio_record)

        if self._bg_loop.is_running:
            try:
                self._bg_loop.run_coroutine(
                    self._async_disconnect(),
                    timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
                )
            except Exception as e:
                logger.warning(f"Error during disconnect: {e}")

        self._bg_loop.stop()
        self._connected = False
        self._tick_count = 0
        self._cumulative_user_audio_ms = 0
        self.clear_buffers()
        logger.info("DiscreteTimeXAIAdapter disconnected")

    async def _async_disconnect(self) -> None:
        """Async disconnection."""
        if self._owns_provider and self._provider is not None:
            await self.provider.disconnect()

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        """Run one tick of the simulation."""
        if not self.is_connected:
            raise RuntimeError("Not connected to xAI API. Call connect() first.")

        if tick_number is None:
            tick_number = self._tick_count
        self._tick_count = tick_number + 1

        try:
            return self._bg_loop.run_coroutine(
                self._async_run_tick(user_audio, tick_number),
                timeout=self.tick_duration_ms / 1000
                + DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
            )
        except Exception as e:
            logger.error(f"Error in run_tick (tick={tick_number}): {e}")
            raise

    tool_result_recipient = "frontend"

    async def _send_tool_result(
        self, call_id: str, result: str, request_response: bool, is_error: bool
    ) -> None:
        await self.provider.send_tool_result(call_id, result, request_response)

    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        """xAI-specific: send audio, receive events, process events."""

        async def receive():
            return await self.provider.receive_events_for_duration(0.02)

        self._start_media_receiver(receive, self._process_event)
        await self._send_audio_chunked(user_audio, self.provider.send_audio)

    def _process_event(self, result: TickResult, event: Any) -> None:
        """Process an xAI event."""
        result.events.append(event)

        if isinstance(event, XAIAudioDeltaEvent):
            item_id = event.item_id or self._current_item_id

            # Decode base64 audio (already in G.711 μ-law format!)
            audio_bytes = base64.b64decode(event.delta) if event.delta else b""
            if audio_bytes:
                result.agent_audio_chunks.append((audio_bytes, item_id))

            if item_id:
                self._current_item_id = item_id

        elif isinstance(event, XAISpeechStartedEvent):
            result.vad_events.append("speech_started")
            ids = self.playback.pending_response_ids()
            if self._current_item_id is not None:
                ids.append(self._current_item_id)
            self._cancel_playback(result, ids)

        elif isinstance(event, XAIFunctionCallArgumentsDoneEvent):
            result.tool_calls.append(
                decode_tool_call(event.call_id, event.name, event.arguments)
            )

        elif isinstance(event, XAISpeechStoppedEvent):
            logger.debug("Speech stopped")
            result.vad_events.append("speech_stopped")

        elif isinstance(event, XAIInputTranscriptionCompletedEvent):
            logger.debug(f"Input transcription: {event.transcript}")

        elif isinstance(event, XAIResponseDoneEvent):
            logger.debug("Response done (turn complete)")
            usage = (event.response or {}).get("usage")
            if usage:
                # Informational only: xAI bills the voice agent per
                # audio-minute (see _make_audio_usage_record), not per token.
                record = UsageRecord.from_openai_realtime_usage(
                    usage,
                    provider="xai",
                    model=self.model,
                    scope_id=(event.response or {}).get("id"),
                )
                record.billable = False
                self.record_usage(record)

        elif isinstance(event, XAIAudioDoneEvent):
            self.playback.completed.add(event.item_id or self._current_item_id)

        elif isinstance(event, XAITimeoutEvent):
            # Normal timeout, continue
            pass

        else:
            logger.debug(f"Event {type(event).__name__} received")
