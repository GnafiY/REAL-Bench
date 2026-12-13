"""DiscreteTimeAudioNativeAgent - Audio native agent with discrete-time tick semantics.

This agent uses a DiscreteTimeAdapter for tick-based interaction with audio native
APIs (e.g., OpenAI Realtime, xAI Grok Voice). It integrates with the FullDuplexOrchestrator
and handles tool calls through the standard orchestrator flow.

The agent is provider-agnostic - it works with any adapter implementing DiscreteTimeAdapter.

Key features:
- Tick-based audio exchange: one tick = one call to get_next_chunk()
- Proper audio timing: agent audio capped per tick, excess buffered
- Playback transcription: the evaluator observes only presented audio
- Tool support: tool calls returned to orchestrator for execution
- Interruption handling: client-side truncation on user speech
- Multi-provider support: OpenAI Realtime and xAI Grok Voice

Usage:
    # OpenAI Realtime (default)
    agent = DiscreteTimeAudioNativeAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        tick_duration_ms=1000,
    )

    # xAI Grok Voice
    agent = DiscreteTimeAudioNativeAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        tick_duration_ms=1000,
        provider="xai",
    )

    state = agent.get_init_state()

    # In orchestrator loop:
    agent_chunk, state = agent.get_next_chunk(state, user_chunk)

See docs/architecture/discrete_time_audio_native_agent.md for design details.
"""

import base64
from pathlib import Path
from typing import TYPE_CHECKING, List, Literal, Optional, Tuple, Union

from loguru import logger

if TYPE_CHECKING:
    from realbench.adapters.avartha_pipecat.config import AvarthaPipecatConfig
    from realbench.adapters.nova.provider import NovaVADConfig
    from realbench.adapters.openai.provider import OpenAIVADConfig
    from realbench.adapters.qwen.provider import QwenVADConfig
    from realbench.adapters.qwen_audio_agent.config import QwenAgentConfig
    from realbench.adapters.xai.provider import XAIVADConfig
    from realbench.data_model.cascaded import CascadedConfig
    from realbench.data_model.live_config import LiveConfig
    from realbench.voice.transcription.played_audio.observer import PlaybackObserver

from pydantic import ConfigDict, Field

from realbench.adapters.base import DiscreteTimeAdapter
from realbench.adapters.registry import (
    adapter_behavior,
    create_adapter,
    get_adapter_class,
)
from realbench.agent.base.streaming import StreamingState
from realbench.agent.base_agent import FullDuplexAgent, ValidAgentInputMessage
from realbench.config import (
    DEFAULT_AUDIO_NATIVE_MAX_INACTIVE_SECONDS,
    DEFAULT_AUDIO_NATIVE_PROVIDER,
    DEFAULT_SEND_AUDIO_INSTANT,
)
from realbench.data_model.audio import (
    TELEPHONY_AUDIO_FORMAT,
    AudioData,
    AudioEncoding,
    AudioFormat,
)
from realbench.data_model.message import (
    AssistantMessage,
    EnvironmentMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from realbench.data_model.usage import UsageRecord
from realbench.environment.tool import Tool
from realbench.utils.transcript.linearization import has_meaningful_content
from realbench.utils.utils import get_now
from realbench.voice.audio_native.tick_result import TickResult

# Provider type alias
AudioNativeProvider = Literal[
    "openai",
    "openai_live",
    "xai",
    "nova",
    "qwen",
    "qwen_agent",
    "avartha_pipecat",
    "phonic",
    "livekit",
    "launa",
]

# VAD config union type (string annotations for lazy resolution)
VADConfig = Union[
    "OpenAIVADConfig",
    "XAIVADConfig",
    "NovaVADConfig",
    "QwenVADConfig",
]


class DiscreteTimeAgentState(StreamingState[ValidAgentInputMessage, AssistantMessage]):
    """State for DiscreteTimeAudioNativeAgent.

    Tracks conversation history, tick information, and utterance transcripts.
    """

    # System messages (domain policy, etc.)
    system_messages: List[SystemMessage] = Field(default_factory=list)

    # Conversation history
    messages: List[Message] = Field(default_factory=list)

    # Tick tracking
    tick_count: int = 0
    total_user_audio_bytes: int = 0
    total_agent_audio_bytes: int = 0

    # Current tick result (for debugging/analysis)
    last_tick_result: Optional[TickResult] = None

    # Pending tool calls (detected but not yet returned)
    pending_tool_calls: List[ToolCall] = Field(default_factory=list)

    # Provider stall detection
    consecutive_inactive_ticks: int = 0

    model_config = ConfigDict(arbitrary_types_allowed=True)


class DiscreteTimeAudioNativeAgent(FullDuplexAgent[DiscreteTimeAgentState]):
    """Audio native agent with discrete-time tick semantics.

    Uses DiscreteTimeAdapter for tick-based API interaction. Supports multiple
    providers (OpenAI Realtime, xAI Grok Voice).

    Integrates with FullDuplexOrchestrator for tool handling and coordination.

    Each call to get_next_chunk() represents one tick of the simulation:
    1. Tool results (if any) are queued on the adapter
    2. User audio is extracted from participant_chunk
    3. Audio is sent to API via adapter.run_tick()
    4. Agent audio (capped) and text are returned in AssistantMessage
    5. Tool calls are detected and returned for orchestrator handling
    """

    STOP_TOKEN = "###STOP###"
    STOP_FUNCTION_NAME = "transfer_to_human_agents"

    def __init__(
        self,
        tools: List[Tool],
        domain_policy: str,
        tick_duration_ms: int = 1000,
        modality: str = "audio",
        adapter: Optional[DiscreteTimeAdapter] = None,
        vad_config: Optional[VADConfig] = None,
        send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
        audio_format: Optional[AudioFormat] = None,
        provider: AudioNativeProvider = DEFAULT_AUDIO_NATIVE_PROVIDER,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        max_inactive_seconds: float = DEFAULT_AUDIO_NATIVE_MAX_INACTIVE_SECONDS,
        use_xml_prompt: bool = False,
        cascaded_config: Optional["CascadedConfig"] = None,
        audio_taps_dir: Optional[Path] = None,
        voice: Optional[str] = None,
        transcription_language: Optional[str] = None,
        language: Optional[str] = None,
        agent_instruction_override: Optional[str] = None,
        additional_stop_tool_names: frozenset[str] = frozenset(),
        avartha_config: Optional["AvarthaPipecatConfig"] = None,
        qwen_agent_config: Optional["QwenAgentConfig"] = None,
        live_config: Optional["LiveConfig"] = None,
    ):
        """Initialize the discrete-time audio native agent.

        Args:
            tools: List of tools the agent can use.
            domain_policy: Domain policy (system prompt content).
            language: Resolved run language for supported provider session hints.
            tick_duration_ms: Duration of each tick in milliseconds.
            modality: "audio" or "audio_in_text_out".
            adapter: Optional adapter instance. Created if not provided.
            vad_config: VAD configuration. Type depends on provider:
                - OpenAI: OpenAIVADConfig (defaults to SERVER_VAD)
                - xAI: XAIVADConfig (defaults to automatic VAD)
            send_audio_instant: If True, send audio instantly (discrete-time mode).
            audio_format: Audio format for external communication. Defaults to
                telephony (8kHz μ-law); adapters convert provider-specific formats.
            provider: Audio native provider to use. Options:
                - "openai": OpenAI Realtime API (DEFAULT_AUDIO_NATIVE_PROVIDER)
                - "xai": xAI Grok Voice API
            model: Model to use. Defaults to None. If not provided, the default
                model for the provider will be used.
            max_inactive_seconds: Maximum seconds without provider activity before
                raising a stall error. Set to 0 to disable stall detection.
                Default is 30 seconds.
            use_xml_prompt: Whether to use XML tags in system prompt. Defaults to False (plain text).
                - True: Use XML tags
                - False: Use plain text (no XML tags)
            cascaded_config: Configuration for cascaded (STT→LLM→TTS) providers.
                Only used when provider="livekit". Ignored for other providers.
                Can be a CascadedConfig instance or None to use defaults.
            audio_taps_dir: Directory to save audio taps. Only used when audio_taps_dir is not None.
            avartha_config: Connection settings for a hosted Avartha agent. Only
                used when provider="avartha_pipecat".
        """
        self.tools = tools
        adapter_class = get_adapter_class(provider)
        self.domain_policy = domain_policy
        self.tick_duration_ms = tick_duration_ms
        self.modality = modality
        self.send_audio_instant = send_audio_instant
        self.provider = provider
        self.use_xml_prompt = use_xml_prompt
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_inactive_seconds = max_inactive_seconds
        self.cascaded_config = cascaded_config
        self.voice = voice
        self.transcription_language = transcription_language
        self.language = language
        self.agent_instruction_override = agent_instruction_override
        self.additional_stop_tool_names = additional_stop_tool_names
        self.avartha_config = avartha_config
        self.qwen_agent_config = qwen_agent_config
        self.live_config = live_config
        self.playback_observer: PlaybackObserver | None = None
        self.final_media = None
        self._diagnostics_enabled = False
        self._caller_upsampler = None
        self.adapter_behavior = adapter_behavior(
            provider, qwen_agent_config, audio_format
        )
        self._protocol_trace_path = (
            audio_taps_dir / "live.jsonl" if audio_taps_dir else None
        )

        # Audio format (defaults to telephony)
        self.audio_format = (
            audio_format
            or self.adapter_behavior.input_audio_format
            or TELEPHONY_AUDIO_FORMAT
        )
        # Calculate bytes_per_tick from audio format
        self.bytes_per_tick = int(
            self.audio_format.bytes_per_second * tick_duration_ms / 1000
        )

        self.vad_config = vad_config
        if self.vad_config is None and adapter_class.vad_config_type is not None:
            self.vad_config = adapter_class.vad_config_type()

        # Adapter instances are created lazily so prompt review needs no transport.
        self._adapter = adapter
        self._owns_adapter = adapter is None
        policy = (
            f"<policy>\n{domain_policy}\n</policy>" if use_xml_prompt else domain_policy
        )
        instructions = agent_instruction_override
        if instructions and use_xml_prompt:
            instructions = f"<instructions>\n{instructions}\n</instructions>"
        self.system_prompt = f"{instructions}\n\n{policy}" if instructions else policy

        self.done = False

        # Audio taps for recording audio at pipeline stages
        self._agent_input_tap: Optional["AudioTap"] = None
        self._agent_output_tap: Optional["AudioTap"] = None
        if audio_taps_dir is not None:
            from realbench.voice.utils.audio_tap import AudioTap

            audio_taps_dir.mkdir(parents=True, exist_ok=True)
            self._agent_input_tap = AudioTap(
                name="agent_user-input",
                output_dir=audio_taps_dir,
                sample_rate=self.audio_format.sample_rate,
                encoding=self.audio_format.encoding,
            )
            self._agent_output_tap = AudioTap(
                name="agent_output",
                output_dir=audio_taps_dir,
                sample_rate=self._get_output_audio_format().sample_rate,
                encoding=self._get_output_audio_format().encoding,
            )
            logger.info(f"Agent audio taps enabled, output dir: {audio_taps_dir}")

    @property
    def adapter(self) -> DiscreteTimeAdapter:
        """Get the adapter, creating it if needed based on provider."""
        if self._adapter is None:
            self._adapter, self.model = create_adapter(
                provider=self.provider,
                tick_duration_ms=self.tick_duration_ms,
                send_audio_instant=self.send_audio_instant,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                audio_format=self.audio_format,
                cascaded_config=self.cascaded_config,
                trace_path=self._protocol_trace_path,
                voice=self.voice,
                transcription_language=self.transcription_language,
                language=self.language,
                avartha_config=self.avartha_config,
                qwen_agent_config=self.qwen_agent_config,
                live_config=self.live_config,
            )
        if self._diagnostics_enabled:
            self._adapter.enable_diagnostics()
        return self._adapter

    def get_init_state(
        self,
        message_history: Optional[List[Message]] = None,
    ) -> DiscreteTimeAgentState:
        """Initialize agent state and connect to API.

        Args:
            message_history: Optional initial message history.

        Returns:
            Initialized agent state.
        """
        if message_history is None:
            message_history = []

        observer = self.playback_observer
        if self._caller_upsampler is not None:
            self._caller_upsampler.reset()
        if observer is not None:
            observer.validate_config()
        if not self.adapter.is_connected:
            self.adapter.connect(
                system_prompt=self.system_prompt,
                tools=self.tools,
                vad_config=self.vad_config,
                modality=self.modality,
            )
        if observer is not None:
            try:
                observer.connect()
            except BaseException:
                self.cleanup()
                raise

        return DiscreteTimeAgentState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=list(message_history),
        )

    def get_next_chunk(
        self,
        state: DiscreteTimeAgentState,
        participant_chunk: Optional[UserMessage] = None,
        tool_results: Optional[EnvironmentMessage] = None,
    ) -> Tuple[AssistantMessage, DiscreteTimeAgentState]:
        """Process one tick of the simulation.

        Each tick, the agent receives two independent channels:
        - participant_chunk: user audio/speech from the user simulator
        - tool_results: results from previously executed tool calls (if any)

        Tool results are queued on the adapter before running the tick, so
        the provider sees them alongside the new user audio in a single pass.

        Args:
            state: Current agent state.
            participant_chunk: User message with audio from the user simulator.
            tool_results: Tool results from the environment (ToolMessage or
                MultiToolMessage). None if no tool results are pending.

        Returns:
            Tuple of (AssistantMessage, updated state).
            The AssistantMessage may contain tool_calls if the agent
            requested tool execution.
        """
        # Queue tool results on the adapter so the provider sees them
        # at the start of run_tick, alongside the new user audio.
        if tool_results is not None:
            if isinstance(tool_results, ToolMessage):
                self._handle_tool_result(tool_results)
            elif isinstance(tool_results, MultiToolMessage):
                for i, tool_msg in enumerate(tool_results.tool_messages):
                    is_last = i == len(tool_results.tool_messages) - 1
                    self._handle_tool_result(tool_msg, request_response=is_last)

        state.tick_count += 1

        # Extract user audio from participant chunk
        user_audio = self._extract_user_audio(participant_chunk)
        state.total_user_audio_bytes += len(user_audio)

        if self._agent_input_tap:
            self._agent_input_tap.record(user_audio)

        # Run tick through adapter
        diagnostic_started = (
            __import__("time").monotonic()
            if getattr(self, "diagnostic_recorder", None)
            else None
        )
        duration = len(user_audio) / self.audio_format.bytes_per_second
        source = participant_chunk
        metadata = getattr(source, "raw_data", None) or {}
        known = metadata.get("speech_range_seconds")
        if known is None:
            known = (
                [0.0, duration]
                if getattr(source, "contains_speech", False)
                else [0.0, 0.0]
            )
        kind = metadata.get(
            "user_event_kind", "formal" if known[1] > known[0] else "background"
        )
        if kind in {"background", "control"}:
            known = [0.0, 0.0]
        self.adapter.diagnostic_recorder = getattr(self, "diagnostic_recorder", None)
        self.adapter._input_context = {
            "audio": user_audio,
            "duration": duration,
            "speech": known,
            "utterance_ids": getattr(source, "utterance_ids", None) or [],
            "event_kind": kind,
            "independent_events": metadata.get("independent_user_events", []),
            "diagnostic_stage": metadata.get("diagnostic_stage"),
        }
        if source is not None and hasattr(source, "contains_speech"):
            source.contains_speech = known[1] > known[0]
        try:
            tick_result = self.adapter.run_tick(
                user_audio=user_audio,
                tick_number=state.tick_count,
            )
        except RuntimeError as e:
            logger.error(f"Tick failed: {e}")
            # Re-raise to trigger proper error handling (retry, error.json, etc.)
            raise

        if self.playback_observer is not None:
            tick_result.live_transcript = self.playback_observer.observe(
                tick_result, tick_result.playback_audio_format or self.audio_format
            )
        state.last_tick_result = tick_result

        # Check for provider inactivity (warning only, does not raise)
        if tick_result.has_provider_activity:
            state.consecutive_inactive_ticks = 0
        else:
            state.consecutive_inactive_ticks += 1
            if self.max_inactive_seconds > 0:
                inactive_ms = state.consecutive_inactive_ticks * self.tick_duration_ms
                if inactive_ms >= self.max_inactive_seconds * 1000:
                    # Calculate conversation context for debugging
                    elapsed_ms = state.tick_count * self.tick_duration_ms
                    elapsed_sec = elapsed_ms / 1000
                    stall_start_tick = (
                        state.tick_count - state.consecutive_inactive_ticks
                    )
                    stall_start_sec = (stall_start_tick * self.tick_duration_ms) / 1000
                    inactive_sec = inactive_ms / 1000
                    logger.warning(
                        f"Provider inactivity detected: no activity for {inactive_sec:.1f}s "
                        f"({state.consecutive_inactive_ticks} consecutive ticks). "
                        f"Inactivity started at tick {stall_start_tick} ({stall_start_sec:.1f}s), "
                        f"current tick {state.tick_count} ({elapsed_sec:.1f}s). "
                        f"Audio so far: agent={state.total_agent_audio_bytes} bytes, "
                        f"user={state.total_user_audio_bytes} bytes"
                    )
                    # Reset counter to avoid spamming warnings every tick
                    state.consecutive_inactive_ticks = 0

        # Update audio tracking
        agent_audio = tick_result.get_played_agent_audio()
        state.total_agent_audio_bytes += len(agent_audio)

        if self._agent_output_tap:
            self._agent_output_tap.record(agent_audio)

        # Extract tool calls from events
        tool_calls = self._extract_tool_calls(tick_result)

        # Create response message
        response = self._create_response(tick_result, tool_calls)
        if diagnostic_started is not None:
            self.diagnostic_recorder.media(
                participant_chunk,
                response,
                diagnostic_started,
                __import__("time").monotonic(),
                self.tick_duration_ms / 1000,
                input_audio=user_audio,
                input_format=self.audio_format,
            )

        # Update speech timing
        if tick_result.speaking_now or response.is_tool_call():
            state.time_since_last_talk = 0
        else:
            state.time_since_last_talk += 1

        # Update input speech tracking
        if self.speech_detection(participant_chunk):
            state.time_since_last_other_talk = 0
        else:
            state.time_since_last_other_talk += 1

        # Record tick in history. Both channels recorded separately:
        # other_chunk for participant speech, env_chunk for tool results.
        state.record_tick(
            tick_id=state.tick_count,
            timestamp=get_now(),
            self_chunk=response if has_meaningful_content(response) else None,
            other_chunk=(
                participant_chunk if self.speech_detection(participant_chunk) else None
            ),
            env_chunk=tool_results,
        )

        # Append to message history
        if response.is_tool_call() or has_meaningful_content(response):
            state.messages.append(response)

        return response, state

    def _get_silence(self) -> bytes:
        """Get one tick of silence in the configured audio format."""
        if self.audio_format.encoding == AudioEncoding.ULAW:
            silence_byte = b"\x7f"  # μ-law silence
        elif self.audio_format.encoding == AudioEncoding.ALAW:
            silence_byte = b"\xd5"  # A-law silence
        else:
            # PCM16: 2 bytes of zeros per sample
            silence_byte = b"\x00\x00"
        return silence_byte * (self.bytes_per_tick // len(silence_byte))

    def _get_output_audio_format(self) -> AudioFormat:
        """Return the format used by the Agent playback channel."""
        if self._adapter is not None:
            playback = getattr(self._adapter, "playback_audio_format", None)
            if isinstance(playback, AudioFormat):
                return playback
        if self.adapter_behavior.playback_audio_format is not None:
            return self.adapter_behavior.playback_audio_format
        return self.audio_format

    def _get_output_silence(self) -> bytes:
        """Generate one tick of silence in the Agent playback format."""
        fmt = self._get_output_audio_format()
        if fmt.encoding == AudioEncoding.ULAW:
            value = b"\x7f"
        elif fmt.encoding == AudioEncoding.ALAW:
            value = b"\xd5"
        elif fmt.encoding == AudioEncoding.PCM_U8:
            value = b"\x80"
        else:
            value = b"\0" * fmt.sample_width
        size = int(fmt.bytes_per_second * self.tick_duration_ms / 1000)
        return value * (size // len(value))

    def _extract_user_audio(self, chunk: ValidAgentInputMessage) -> bytes:
        """Extract audio bytes from user message.

        Args:
            chunk: Incoming message (UserMessage, ToolMessage, etc.).

        Returns:
            Audio bytes in the configured audio format.
            Returns silence if no audio present.
        """
        if not isinstance(chunk, UserMessage):
            # Tool messages don't have audio - return silence
            return self._get_silence()

        if not chunk.is_audio or not chunk.audio_content:
            return self._get_silence()

        # Decode audio content
        audio_bytes = chunk.get_audio_bytes()
        if audio_bytes is None:
            return self._get_silence()

        source_format = chunk.audio_format
        if source_format is None:
            if self.adapter_behavior.input_audio_format is not None:
                raise ValueError("Agent input audio format is required")
            return audio_bytes
        if len(audio_bytes) % source_format.bytes_per_sample:
            raise ValueError("Agent input has an incomplete audio sample")
        if source_format == self.audio_format:
            return audio_bytes
        if self.audio_format.channels != 1 or not (
            self.audio_format.is_pcm16 or self.audio_format.is_ulaw
        ):
            raise ValueError(
                f"Cannot convert caller audio from {source_format} to {self.audio_format}"
            )

        if (
            source_format == TELEPHONY_AUDIO_FORMAT
            and self.audio_format.is_pcm16
            and self.audio_format.sample_rate > source_format.sample_rate
            and self.audio_format.sample_rate % source_format.sample_rate == 0
        ):
            from realbench.voice.audio_native.audio_converter import (
                CallerAudioUpsampler,
            )

            if self._caller_upsampler is None:
                self._caller_upsampler = CallerAudioUpsampler(
                    self.audio_format.sample_rate
                )
            return self._caller_upsampler.convert_input(audio_bytes)

        from realbench.voice.utils.audio_preprocessing import (
            convert_to_mono,
            convert_to_pcm16,
            convert_to_ulaw,
            resample_audio,
        )

        audio = convert_to_mono(
            convert_to_pcm16(AudioData(data=audio_bytes, format=source_format))
        )
        audio = resample_audio(audio, self.audio_format.sample_rate)
        return convert_to_ulaw(audio).data if self.audio_format.is_ulaw else audio.data

    def _handle_tool_result(
        self,
        tool_msg: ToolMessage,
        request_response: bool = True,
    ) -> None:
        """Send tool result to the API.

        Args:
            tool_msg: Tool result message from orchestrator.
            request_response: If True, request continuation after tool result.
        """
        self.adapter.send_tool_result(
            call_id=tool_msg.id,
            result=tool_msg.content or "",
            request_response=request_response,
            is_error=tool_msg.error,
        )

    def _extract_tool_calls(self, tick_result: TickResult) -> List[ToolCall]:
        """Extract tool calls from tick result.

        Tool calls are now populated by the adapter in a provider-agnostic way,
        so we simply return them from the TickResult.

        Args:
            tick_result: Result from adapter.run_tick().

        Returns:
            List of ToolCall objects (may be empty).
        """
        return tick_result.tool_calls

    def _create_response(
        self,
        tick_result: TickResult,
        tool_calls: List[ToolCall],
    ) -> AssistantMessage:
        """Create AssistantMessage from tick result.

        Args:
            tick_result: Result from adapter.run_tick().
            tool_calls: Extracted tool calls (may be empty).

        Returns:
            AssistantMessage with text content and audio for playback.
            Audio is always exactly bytes_per_tick (padded by TickResult).
        """
        # get_played_agent_audio() returns exactly bytes_per_tick, already padded
        agent_audio = tick_result.get_played_agent_audio()
        live = tick_result.live_transcript
        transcript = (
            "".join(fragment.text for fragment in live.fragments) if live else ""
        )

        # Use the configured audio format
        audio_format = tick_result.playback_audio_format or self.audio_format

        # Check if there was actual speech (not just silence padding)
        if tick_result.media_origin is not None:
            has_speech = bool(tick_result.speech_intervals)
        else:
            from realbench.voice.audio_activity import detect_speech
            from realbench.voice.utils.audio_preprocessing import convert_to_pcm16

            has_speech = bool(
                detect_speech(
                    convert_to_pcm16(
                        AudioData(data=agent_audio, format=audio_format)
                    ).data,
                    audio_format.sample_rate,
                )
            )

        audio_content = base64.b64encode(agent_audio).decode("utf-8")
        content = transcript if transcript else None

        usage_records = tick_result.usage_records
        usage = (
            {"records": [r.model_dump(exclude_none=True) for r in usage_records]}
            if usage_records
            else None
        )

        message = AssistantMessage(
            role="assistant",
            content=content,
            tool_calls=tool_calls if tool_calls else None,
            is_audio=False,  # Treat as text for orchestrator
            audio_content=audio_content,  # Always included for time alignment
            audio_format=audio_format,
            timestamp=get_now(),
            contains_speech=has_speech,
            raw_data=tick_result.model_dump(serialize_as_any=True),
            utterance_ids=tick_result.item_ids if tick_result.item_ids else None,
            usage=usage,
        )
        # Check if this is a stop message (done or transfer tool call)
        message = self._check_if_stop_toolcall(message)
        return message

    def _create_empty_response(self) -> AssistantMessage:
        """Create empty response for error cases."""
        # Text-mode message with silence audio (for time alignment)
        output_format = self._get_output_audio_format()
        silence = self._get_output_silence()
        message = AssistantMessage(
            role="assistant",
            content=None,
            is_audio=False,
            audio_content=base64.b64encode(silence).decode("utf-8"),
            audio_format=output_format,
            timestamp=get_now(),
            chunk_id=0,
            is_final_chunk=True,
            contains_speech=False,
        )
        # check if the message should be considered a stop message.
        message = self._check_if_stop_toolcall(message)
        return message

    def get_usage_records(self) -> List[UsageRecord]:
        """Provider usage records collected by the adapter.

        Safe to call after stop()/cleanup(): the adapter's usage ledger
        survives disconnect. Returns [] if no adapter was ever created.
        """
        if self._adapter is None:
            return []
        return self._adapter.get_usage_records()

    def create_initial_message(self, content: str | None = None) -> AssistantMessage:
        """Initialize the caller's audio clock with silence."""
        output_format = self._get_output_audio_format()
        silence = self._get_output_silence()
        return AssistantMessage(
            role="assistant",
            is_audio=False,
            audio_content=base64.b64encode(silence).decode("utf-8"),
            audio_format=output_format,
            timestamp=get_now(),
            chunk_id=0,
            is_final_chunk=True,
            contains_speech=False,
        )

    def speech_detection(self, chunk: Optional[ValidAgentInputMessage]) -> bool:
        """Check if incoming chunk contains speech.

        Args:
            chunk: Incoming message.

        Returns:
            True if chunk contains speech, False otherwise.
        """
        if not isinstance(chunk, UserMessage):
            return False
        return chunk.contains_speech or False

    def set_seed(self, seed: int) -> None:
        """Set random seed (for reproducibility).

        Note: Audio native APIs may not fully support seeded generation.
        """
        pass  # Audio native APIs don't support seeding

    def stop(
        self,
        participant_chunk: Optional[Message] = None,
        state: Optional[DiscreteTimeAgentState] = None,
        tool_results: Optional[EnvironmentMessage] = None,
    ) -> None:
        """Stop the agent and clean up resources.

        Called by the orchestrator at the end of the simulation.
        Disconnects from the audio native API (OpenAI Realtime or xAI Grok Voice).

        Args:
            participant_chunk: The last chunk from the user (unused).
            state: The final agent state (unused).
            tool_results: Completed tool results still awaiting delivery.
        """
        if self._agent_input_tap:
            self._agent_input_tap.save()
        if self._adapter is not None and tool_results is not None:
            messages = (
                tool_results.tool_messages
                if isinstance(tool_results, MultiToolMessage)
                else [tool_results]
            )
            for message in messages:
                self._handle_tool_result(message, request_response=False)
        if self._agent_output_tap:
            self._agent_output_tap.save()
            logger.info("Saved agent_input audio tap")
        self._close_session(deliver_tool_results=True)

    def cleanup(self) -> None:
        """Clean up resources (disconnect from API).

        Note: Prefer using stop() which is called automatically by the orchestrator.
        This method is kept for backwards compatibility and explicit cleanup.
        """
        self._close_session()

    def _close_session(self, *, deliver_tool_results: bool = False) -> None:
        tail = None
        try:
            if self._owns_adapter and self._adapter is not None:
                tail = self._adapter.finish_media()
                if tail is not None:
                    self.final_media = tail
        finally:
            try:
                if deliver_tool_results and self._adapter is not None:
                    self._adapter.flush_tool_results()
            finally:
                try:
                    if self._owns_adapter and self._adapter is not None:
                        self._adapter.disconnect()
                finally:
                    if self.playback_observer is not None:
                        self.playback_observer.close(tail)
                        if tail is not None:
                            tail["played_stream_end_ms"] = (
                                self.playback_observer.played_duration_ms
                            )

    @property
    def disconnect_reason(self) -> str | None:
        """Return the active transport closure reported by the adapter."""
        return getattr(self._adapter, "disconnect_reason", None)

    @property
    def has_pending_output(self) -> bool:
        """Whether known media/tool results still need transport before continuation."""
        return bool(self._adapter and self._adapter.has_pending_output)

    def signal_caller_speech(self, active: bool) -> None:
        signal = getattr(self.adapter, "signal_caller_speech", None)
        if signal is not None:
            signal(active)

    def cancel_in_progress_response(self) -> None:
        cancel = getattr(self.adapter, "cancel_in_progress_response", None)
        if cancel is not None:
            cancel()

    def enable_diagnostics(self):
        """Remember passive diagnostic setup without opening a connection."""
        self._diagnostics_enabled = True
        if self._adapter is not None:
            self._adapter.enable_diagnostics()

    def get_run_metadata(self):
        """Read public Agent and evaluator-observer provenance."""
        metadata = self._adapter.get_run_metadata() if self._adapter is not None else {}
        if self.playback_observer is not None:
            metadata.setdefault("system_metadata", {}).update(
                self.playback_observer.summary()
            )
        return metadata

    def get_diagnostic_evidence(self):
        """Read optional evidence without inspecting Provider internals."""
        return (
            self._adapter.get_diagnostic_evidence()
            if self._adapter is not None
            else {"status": "not_applicable"}
        )

    def recheck_heard_audio(self, evidence, fragments):
        """Recheck the public playback transcript using the shared recognizer."""
        if self.playback_observer is None:
            return {"status": "unavailable"}
        return self.playback_observer.recheck(evidence, fragments)

    def set_observer_stage(self, stage: int) -> None:
        """Advance evaluator-side staged ASR vocabulary after real speech starts."""
        if self.playback_observer is not None:
            self.playback_observer.activate_stage(stage)

    def get_async_evidence_source(self):
        """Return an optional passive evidence port implemented by the transport Adapter."""
        factory = getattr(self.adapter, "get_async_evidence_source", None)
        return factory() if factory else None

    def enable_backend_observation(self):
        """Compatibility entry point for native background observation."""
        source = self.get_async_evidence_source()
        if source is None:
            raise ValueError("Agent has no async evidence Adapter")
        source.enable()

    def drain_backend_observations(self):
        """Compatibility entry point; new integrations consume the public source."""
        source = self.get_async_evidence_source()
        return source.drain_events() if source else []

    def backend_observation_status(self):
        """Compatibility entry point for evidence-channel status."""
        source = self.get_async_evidence_source()
        return (
            source.get_status()
            if source
            else {
                "ready": False,
                "evidence_gap": False,
                "request_boundary": False,
                "capabilities": None,
                "final_drain_complete": False,
            }
        )

    def get_final_live_transcript(self):
        """Return observer text finalized during evaluator shutdown."""
        observer = self.playback_observer
        return (
            (observer.final_transcript, observer.final_error)
            if observer
            else (None, None)
        )

    def _check_if_stop_toolcall(self, message: AssistantMessage) -> AssistantMessage:
        """Check if the message is a stop message.
        If the message contains a tool call with the name STOP_FUNCTION_NAME,
        then the message is a stop message.
        """
        is_stop = False
        if message.tool_calls:
            for tool_call in message.tool_calls:
                if tool_call.invalid_arguments is None and (
                    tool_call.name == self.STOP_FUNCTION_NAME
                    or tool_call.name in self.additional_stop_tool_names
                ):
                    is_stop = True
                    break
        if is_stop:
            if message.content is None:
                message.content = self.STOP_TOKEN
            else:
                message.content += " " + self.STOP_TOKEN
        return message

    @classmethod
    def is_stop(cls, message: AssistantMessage) -> bool:
        """Check if the message is a stop message."""
        if message.content is None:
            return False
        return cls.STOP_TOKEN in message.content


# =============================================================================
# AGENT FACTORY FUNCTION
# =============================================================================


def create_discrete_time_audio_native_agent(tools, domain_policy, **kwargs):
    """Factory function for DiscreteTimeAudioNativeAgent.

    Args:
        tools: Environment tools the agent can call.
        domain_policy: Policy text the agent must follow.
        **kwargs: Additional arguments. Supports:
            - audio_native_config: AudioNativeConfig with provider settings.
              If provided, the following fields are extracted from it:
              tick_duration_ms, send_audio_instant, provider, model, use_xml_prompt.
            - Individual overrides for any of the above fields.
    """
    audio_native_config = kwargs.get("audio_native_config")
    audio_taps_dir = kwargs.get("audio_taps_dir")
    domain_kwargs = {
        "agent_instruction_override": kwargs.get("agent_instruction_override"),
        "additional_stop_tool_names": kwargs.get(
            "additional_stop_tool_names", frozenset()
        ),
    }
    if audio_native_config is not None:
        cascaded_config = audio_native_config.cascaded_config
        if audio_native_config.provider == "livekit" and cascaded_config is None:
            from realbench.data_model.cascaded import CascadedConfigRequest

            cascaded_config = (
                audio_native_config.cascaded_request or CascadedConfigRequest()
            ).resolve(audio_native_config.language)
        return DiscreteTimeAudioNativeAgent(
            tools=tools,
            domain_policy=domain_policy,
            tick_duration_ms=audio_native_config.tick_duration_ms,
            modality="audio",
            send_audio_instant=audio_native_config.send_audio_instant,
            provider=audio_native_config.provider,
            model=audio_native_config.model,
            reasoning_effort=audio_native_config.reasoning_effort,
            use_xml_prompt=audio_native_config.use_xml_prompt,
            cascaded_config=cascaded_config,
            audio_taps_dir=audio_taps_dir,
            **domain_kwargs,
            voice=audio_native_config.voice,
            transcription_language=audio_native_config.transcription_language,
            language=audio_native_config.language,
            avartha_config=audio_native_config.avartha_config,
            qwen_agent_config=audio_native_config.qwen_agent_config,
            live_config=audio_native_config.live_config,
        )
    else:
        # Fallback: use individual kwargs or defaults
        return DiscreteTimeAudioNativeAgent(
            tools=tools,
            domain_policy=domain_policy,
            tick_duration_ms=kwargs.get("tick_duration_ms", 1000),
            modality=kwargs.get("modality", "audio"),
            provider=kwargs.get("provider", DEFAULT_AUDIO_NATIVE_PROVIDER),
            model=kwargs.get("model"),
            live_config=kwargs.get("live_config"),
            language=kwargs.get("language"),
            audio_taps_dir=audio_taps_dir,
            **domain_kwargs,
        )
