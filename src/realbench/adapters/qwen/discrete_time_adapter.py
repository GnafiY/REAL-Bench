"""Discrete-time audio native adapter for Qwen Omni Realtime API.

This adapter provides a tick-based interface for Qwen Realtime API, designed
for discrete-time simulation where audio time is the primary clock.

Key features:
- Tick-based interface via run_tick()
- Audio format conversion (telephony ↔ Qwen's PCM16)
- Audio capping: max bytes_per_tick of agent audio per tick
- Audio buffering: excess agent audio carries to next tick
- Interruption handling via VAD speech_started events

Audio format notes:
- Telephony: 8kHz μ-law (8000 bytes/sec)
- Qwen input: 16kHz PCM16 (32000 bytes/sec)
- Qwen output: 24kHz PCM16 (48000 bytes/sec)

Usage:
    adapter = DiscreteTimeQwenAdapter(
        tick_duration_ms=1000,
        send_audio_instant=True,
    )
    adapter.connect(system_prompt, tools, vad_config)

    for tick in range(max_ticks):
        result = adapter.run_tick(user_audio_bytes, tick_number=tick)
        # result.get_played_agent_audio() - capped agent audio (telephony format)
        # result.tool_calls - function calls

    adapter.disconnect()

Reference: https://www.alibabacloud.com/help/en/model-studio/realtime
"""

import base64
from typing import Any, List, Optional

from loguru import logger

from realbench.adapters.base import DiscreteTimeAdapter
from realbench.adapters.qwen.events import (
    QwenAudioDeltaEvent,
    QwenAudioDoneEvent,
    QwenErrorEvent,
    QwenFunctionCallArgumentsDoneEvent,
    QwenInputAudioTranscriptionCompletedEvent,
    QwenResponseDoneEvent,
    QwenSpeechStartedEvent,
    QwenTimeoutEvent,
)
from realbench.adapters.qwen.provider import (
    QwenRealtimeProvider,
    QwenVADConfig,
)
from realbench.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
    DEFAULT_QWEN_VOICE,
    DEFAULT_SEND_AUDIO_INSTANT,
)
from realbench.data_model.usage import UsageRecord
from realbench.environment.execution import decode_tool_call
from realbench.environment.tool import Tool
from realbench.voice.audio_native.async_loop import BackgroundAsyncLoop
from realbench.voice.audio_native.audio_converter import StreamingTelephonyConverter
from realbench.voice.audio_native.tick_result import (
    TickResult,
)

# Telephony format constants


class DiscreteTimeQwenAdapter(DiscreteTimeAdapter):
    """Adapter for discrete-time full-duplex simulation with Qwen Realtime API.

    Implements DiscreteTimeAdapter for Qwen Omni Realtime API.

    This adapter runs an async event loop in a background thread to communicate
    with the Qwen API, while exposing a synchronous interface for the agent
    and orchestrator.

    Audio conversion is handled automatically:
    - Input: telephony (8kHz μ-law) → Qwen (16kHz PCM16)
    - Output: Qwen (24kHz PCM16) → telephony (8kHz μ-law)

    Attributes:
        tick_duration_ms: Duration of each tick in milliseconds.
        bytes_per_tick: Audio bytes per tick in telephony format (8kHz μ-law).
        send_audio_instant: If True, send audio in one call per tick.
            If False, send in 20ms chunks with sleeps (VoIP-style streaming).
        provider: Optional provider instance. Created lazily if not provided.
    """

    vad_config_type = QwenVADConfig

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        provider: Optional[QwenRealtimeProvider] = None,
        voice: str = DEFAULT_QWEN_VOICE,
    ):
        """Initialize the discrete-time Qwen adapter.

        Args:
            tick_duration_ms: Duration of each tick in milliseconds. Must be > 0.
            send_audio_instant: If True, send audio in one call (discrete-time mode).
            model: Model to use. Defaults to None (provider default).
                If provider is also provided, this is ignored.
            reasoning_effort: Not supported by Qwen. Must be None.
            provider: Optional provider instance. Created lazily if not provided.
            voice: Voice to use. Default: DEFAULT_QWEN_VOICE.
        """
        if reasoning_effort is not None:
            raise ValueError(
                f"Qwen provider does not support reasoning_effort (got '{reasoning_effort}')"
            )
        super().__init__(tick_duration_ms, send_audio_instant=send_audio_instant)

        self.voice = voice

        if model is not None and provider is not None:
            raise ValueError("model and provider cannot be provided together")

        self.model = model

        # Audio converter for telephony ↔ Qwen format
        self._audio_converter = StreamingTelephonyConverter(
            input_sample_rate=16000,
            output_sample_rate=24000,
        )

        # Provider - created lazily if not provided
        self._provider = provider
        self._owns_provider = provider is None

        # Async event loop management
        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False

    @property
    def provider(self) -> QwenRealtimeProvider:
        """Get the provider, creating it if needed."""
        if self._provider is None:
            self._provider = QwenRealtimeProvider(model=self.model, voice=self.voice)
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
        """Connect to the Qwen API and configure the session.

        Args:
            system_prompt: System prompt for the agent.
            tools: List of tools the agent can use.
            vad_config: VAD configuration. Defaults to server VAD.
            modality: "audio" for audio in/out, "text" for text only.
        """
        if self._connected:
            logger.warning("Already connected, disconnecting first")
            self.disconnect()

        # Default VAD config
        if vad_config is None:
            vad_config = QwenVADConfig()

        self._bg_loop.start()

        try:
            self._bg_loop.run_coroutine(
                self._async_connect(system_prompt, tools, vad_config, modality),
                timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
            )
            self._connected = True
            logger.info(
                f"DiscreteTimeQwenAdapter connected to Qwen API "
                f"(tick={self.tick_duration_ms}ms, bytes_per_tick={self.bytes_per_tick})"
            )
        except Exception as e:
            logger.error(f"DiscreteTimeQwenAdapter failed to connect: {e}")
            self._bg_loop.stop()
            raise RuntimeError(f"Failed to connect to Qwen API: {e}") from e

    async def _async_connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: QwenVADConfig,
        modality: str,
    ) -> None:
        """Async connection and configuration."""
        await self.provider.connect()
        await self.provider.configure_session(
            system_prompt=system_prompt,
            tools=tools,
            vad_config=vad_config,
            modality=modality,
        )

    def disconnect(self) -> None:
        """Disconnect from the API and clean up resources."""
        if not self._connected:
            return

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
        self._audio_converter.reset()
        logger.info("DiscreteTimeQwenAdapter disconnected")

    async def _async_disconnect(self) -> None:
        """Async disconnection."""
        if self._owns_provider and self._provider is not None:
            await self.provider.disconnect()

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        """Run one tick of the simulation.

        Args:
            user_audio: User audio bytes in telephony format (8kHz μ-law).
            tick_number: Optional tick number for logging.

        Returns:
            TickResult with audio in telephony format (8kHz μ-law).
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to Qwen API. Call connect() first.")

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
        """Qwen-specific: convert audio, send, receive events, process."""
        # Convert telephony audio to Qwen format
        qwen_audio = self._audio_converter.convert_input(user_audio)

        async def receive():
            return await self.provider.receive_events_for_duration(0.02)

        self._start_media_receiver(receive, self._process_event)
        await self._send_audio_chunked(
            qwen_audio,
            self.provider.send_audio,
            pcm_sample_rate=self._audio_converter.input_sample_rate,
        )

    def _process_event(self, result: TickResult, event: Any) -> None:
        """Process a Qwen event."""
        result.events.append(event)

        if isinstance(event, QwenAudioDeltaEvent):
            item_id = event.item_id or self._current_item_id

            # Decode base64 and convert from Qwen format (24kHz PCM16) to telephony (8kHz μ-law)
            if event.delta:
                qwen_audio = base64.b64decode(event.delta)
                telephony_audio = self._audio_converter.convert_output(qwen_audio)

                if telephony_audio:
                    result.agent_audio_chunks.append((telephony_audio, item_id))

                if item_id:
                    self._current_item_id = item_id

        elif isinstance(event, QwenSpeechStartedEvent):
            result.vad_events.append("speech_started")
            ids = self.playback.pending_response_ids()
            if self._current_item_id is not None:
                ids.append(self._current_item_id)
            self._cancel_playback(result, ids)
            self._audio_converter.reset()

        elif isinstance(event, QwenFunctionCallArgumentsDoneEvent):
            result.tool_calls.append(
                decode_tool_call(event.call_id, event.name, event.arguments)
            )

        elif isinstance(event, QwenInputAudioTranscriptionCompletedEvent):
            logger.debug(f"Input transcription: {event.transcript}")

        elif isinstance(event, QwenResponseDoneEvent):
            logger.debug("Response done (turn complete)")
            if event.usage:
                self.record_usage(
                    UsageRecord.from_openai_realtime_usage(
                        event.usage,
                        provider="qwen",
                        model=self.model,
                        scope_id=event.response_id,
                    )
                )

        elif isinstance(event, QwenAudioDoneEvent):
            self.playback.completed.add(event.item_id or self._current_item_id)

        elif isinstance(event, QwenErrorEvent):
            logger.error(f"Qwen error: {event.message}")

        elif isinstance(event, QwenTimeoutEvent):
            pass

        else:
            logger.debug(f"Event {type(event).__name__} received")
