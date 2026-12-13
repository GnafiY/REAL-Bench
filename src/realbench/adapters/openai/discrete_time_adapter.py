"""Discrete-time adapter for OpenAI Realtime API.

Provides a tick-based interface for the OpenAI Realtime API using the
shared DiscreteTimeAdapter template method for tick lifecycle management.

The only OpenAI-specific behavior is in _process_event: on user
interruption (SpeechStartedEvent), the adapter calls truncate_item()
on the OpenAI API to inform the server how much audio was played.

Usage:
    adapter = DiscreteTimeOpenAIAdapter(
        tick_duration_ms=200,
        send_audio_instant=False,
    )
    adapter.connect(system_prompt, tools, vad_config)

    for tick in range(max_ticks):
        result = adapter.run_tick(user_audio_bytes, tick_number=tick)

    adapter.disconnect()
"""

import base64
from typing import Any, List, Optional

from loguru import logger

from realbench.adapters.base import DiscreteTimeAdapter
from realbench.adapters.openai.events import (
    AudioDeltaEvent,
    AudioDoneEvent,
    FunctionCallArgumentsDoneEvent,
    ResponseCancelledEvent,
    ResponseDoneEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
)
from realbench.adapters.openai.provider import (
    OpenAIRealtimeProvider,
    OpenAIVADConfig,
)
from realbench.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
    DEFAULT_SEND_AUDIO_INSTANT,
)
from realbench.data_model.audio import AudioFormat
from realbench.data_model.usage import UsageRecord
from realbench.environment.execution import decode_tool_call
from realbench.environment.tool import Tool
from realbench.voice.audio_native.async_loop import BackgroundAsyncLoop
from realbench.voice.audio_native.tick_result import TickResult


class DiscreteTimeOpenAIAdapter(DiscreteTimeAdapter):
    """Adapter for discrete-time simulation with OpenAI Realtime API.

    Uses the shared DiscreteTimeAdapter template for tick lifecycle.
    OpenAI-specific behavior: truncate_item on interruption.
    """

    vad_config_type = OpenAIVADConfig

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        provider: Optional[OpenAIRealtimeProvider] = None,
        audio_format: Optional[AudioFormat] = None,
        voice: Optional[str] = None,
        transcription_language: Optional[str] = None,
    ):
        super().__init__(
            tick_duration_ms,
            audio_format=audio_format,
            send_audio_instant=send_audio_instant,
        )

        if model is not None and provider is not None:
            raise ValueError("model and provider cannot be provided together")

        self.voice = voice
        self.transcription_language = transcription_language
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._provider = provider
        self._owns_provider = provider is None

        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False
        self._response_audio_items: dict[str, set[str | None]] = {}

    def clear_buffers(self) -> None:
        super().clear_buffers()
        self._response_audio_items.clear()

    @property
    def provider(self) -> OpenAIRealtimeProvider:
        if self._provider is None:
            self._provider = OpenAIRealtimeProvider(
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                voice=self.voice,
                transcription_language=self.transcription_language,
            )
        return self._provider

    @property
    def is_connected(self) -> bool:
        return self._connected and self._bg_loop.is_running

    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any = None,
        modality: str = "audio",
    ) -> None:
        if self._connected:
            logger.warning("Already connected, disconnecting first")
            self.disconnect()

        if vad_config is None:
            vad_config = OpenAIVADConfig()

        self._bg_loop.start()

        try:
            self._bg_loop.run_coroutine(
                self._async_connect(system_prompt, tools, vad_config, modality),
                timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
            )
            self._connected = True
            logger.info(
                f"DiscreteTimeOpenAIAdapter connected to OpenAI Realtime API "
                f"(tick={self.tick_duration_ms}ms, bytes_per_tick={self.bytes_per_tick})"
            )
        except Exception as e:
            logger.error(f"Failed to connect to OpenAI Realtime API: {e}")
            self._bg_loop.stop()
            raise RuntimeError(f"Failed to connect to OpenAI Realtime API: {e}") from e

    async def _async_connect(self, system_prompt, tools, vad_config, modality) -> None:
        await self.provider.connect()
        await self.provider.configure_session(
            system_prompt=system_prompt,
            tools=tools,
            vad_config=vad_config,
            modality=modality,
            audio_format=self.audio_format,
        )

    def disconnect(self) -> None:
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
        logger.info("DiscreteTimeOpenAIAdapter disconnected")

    async def _async_disconnect(self) -> None:
        if self._owns_provider and self._provider is not None:
            await self.provider.disconnect()

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        if not self.is_connected:
            raise RuntimeError(
                "Not connected to OpenAI Realtime API. Call connect() first."
            )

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
        *,
        pcm_sample_rate: int | None = None,
    ) -> None:
        """OpenAI-specific: send audio, receive events, process events."""

        async def receive():
            return await self.provider.receive_events_for_duration(0.02)

        self._start_media_receiver(receive, self._process_event)
        await self._send_audio_chunked(
            user_audio, self.provider.send_audio, pcm_sample_rate=pcm_sample_rate
        )

    async def _process_event(self, result: TickResult, event: Any) -> None:
        """Process an OpenAI Realtime event."""
        result.events.append(event)

        if isinstance(event, AudioDeltaEvent):
            self._current_item_id = event.item_id
            if event.response_id is not None:
                self._response_audio_items.setdefault(event.response_id, set()).add(
                    event.item_id
                )
            result.agent_audio_chunks.append(
                (base64.b64decode(event.delta), event.item_id)
            )

        elif isinstance(event, SpeechStartedEvent):
            result.vad_events.append("speech_started")
            pending = self.playback.pending_chunks()
            item_id = pending[-1][1] if pending else self._current_item_id
            ids = [item_id] if pending or item_id is not None else []
            cuts = self._cancel_playback(result, ids)
            result.interruption_audio_start_ms = event.audio_start_ms
            if item_id is not None and any(cut.interrupted for cut in cuts):
                await self.provider.truncate_item(
                    item_id=item_id,
                    content_index=0,
                    audio_end_ms=int(self.playback.played_duration_ms(item_id)),
                )

        elif isinstance(event, ResponseCancelledEvent):
            if event.response_id is not None:
                ids = self._response_audio_items.get(event.response_id, ())
            else:
                ids = self.playback.pending_response_ids()
                if self._current_item_id is not None:
                    ids.append(self._current_item_id)
            cuts = self._cancel_playback(result, ids)
            if any(cut.interrupted for cut in cuts):
                result.vad_events.append("interrupted")

        elif isinstance(event, SpeechStoppedEvent):
            logger.debug(f"Speech stopped detected at {event.audio_end_ms}ms")
            result.vad_events.append("speech_stopped")

        elif isinstance(event, FunctionCallArgumentsDoneEvent):
            result.tool_calls.append(
                decode_tool_call(event.call_id, event.name, event.arguments)
            )

        elif isinstance(event, AudioDoneEvent):
            self.playback.completed.add(event.item_id)

        elif isinstance(event, ResponseDoneEvent):
            logger.debug("Response done")
            if event.usage:
                self.record_usage(
                    UsageRecord.from_openai_realtime_usage(
                        event.usage,
                        provider="openai",
                        model=self.model or self.provider.model,
                        scope_id=event.response_id,
                    )
                )

        else:
            logger.debug(f"Event {event.type} received")
