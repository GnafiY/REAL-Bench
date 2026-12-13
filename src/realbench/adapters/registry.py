"""Lazy factories and static behavior for tested Agent adapters."""

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, ConfigDict

from realbench.config import (
    DEFAULT_AUDIO_NATIVE_MODELS,
    DEFAULT_AUDIO_NATIVE_REASONING_EFFORT,
    DEFAULT_SEND_AUDIO_INSTANT,
)
from realbench.data_model.audio import AudioFormat

if TYPE_CHECKING:
    from realbench.adapters.avartha_pipecat.config import AvarthaPipecatConfig
    from realbench.adapters.base import DiscreteTimeAdapter
    from realbench.adapters.qwen_audio_agent.config import QwenAgentConfig
    from realbench.data_model.live_config import LiveConfig


class AdapterBehavior(BaseModel):
    """Static integration choices; reading them must not open a session."""

    model_config = ConfigDict(frozen=True)
    input_audio_format: AudioFormat | None = None
    playback_audio_format: AudioFormat | None = None
    protocol_trace: bool = False


_ADAPTER_CLASSES = {
    "avartha_pipecat": (
        "avartha_pipecat.discrete_time_adapter",
        "DiscreteTimeAvarthaPipecatAdapter",
    ),
    "launa": ("launa.discrete_time_adapter", "DiscreteTimeLaunaAdapter"),
    "livekit": ("livekit.discrete_time_adapter", "LiveKitCascadedAdapter"),
    "nova": ("nova.discrete_time_adapter", "DiscreteTimeNovaAdapter"),
    "openai": ("openai.discrete_time_adapter", "DiscreteTimeOpenAIAdapter"),
    "openai_live": ("openai.live_adapter", "DiscreteTimeOpenAILiveAdapter"),
    "phonic": ("phonic.discrete_time_adapter", "DiscreteTimePhonicAdapter"),
    "qwen": ("qwen.discrete_time_adapter", "DiscreteTimeQwenAdapter"),
    "qwen_agent": ("qwen_audio_agent.adapter", "DiscreteTimeQwenAgentAdapter"),
    "xai": ("xai.discrete_time_adapter", "DiscreteTimeXAIAdapter"),
}


def get_adapter_class(provider: str) -> type["DiscreteTimeAdapter"]:
    """Load the selected integration without constructing or connecting it."""
    try:
        module, name = _ADAPTER_CLASSES[provider]
    except KeyError:
        raise ValueError(
            f"Audio provider {provider!r} is retired or unsupported"
        ) from None
    return getattr(import_module(f"realbench.adapters.{module}"), name)


_FACTORIES = {"qwen_agent": "realbench.adapters.qwen_audio_agent.factory"}


def adapter_module(provider):
    """Resolve only the selected adapter's construction module."""
    name = _FACTORIES.get(provider)
    return import_module(name) if name else None


def adapter_behavior(provider, config=None, audio_format=None):
    """Describe a selected Agent without constructing its transport."""
    module = adapter_module(provider)
    return module.behavior(config, audio_format) if module else AdapterBehavior()


def create_registered_adapter(provider, **kwargs):
    """Create a fresh selected adapter; no connected instances are cached."""
    module = adapter_module(provider)
    if module is None:
        raise ValueError(f"No registered adapter: {provider}")
    return module.create(**kwargs)


def prepare_adapter_config(provider, config, *, domain, notification_wait_seconds=None):
    """Supply only public environment parameters needed by a selected adapter."""
    module = adapter_module(provider)
    return (
        module.prepare_config(
            config, domain=domain, notification_wait_seconds=notification_wait_seconds
        )
        if module
        else config
    )


def create_adapter(
    provider: str,
    tick_duration_ms: int,
    send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    audio_format: Optional[AudioFormat] = None,
    cascaded_config: Any = None,
    trace_path: Optional[Path] = None,
    voice: Optional[str] = None,
    transcription_language: Optional[str] = None,
    language: Optional[str] = None,
    avartha_config: Optional["AvarthaPipecatConfig"] = None,
    qwen_agent_config: Optional["QwenAgentConfig"] = None,
    live_config: Optional["LiveConfig"] = None,
) -> tuple["DiscreteTimeAdapter", str]:
    """Create a discrete-time adapter for the given provider.

    Validates parameter/provider compatibility, resolves the model default,
    constructs the appropriate adapter subclass, and returns both the adapter
    and the resolved model name.

    Args:
        provider: Provider identifier (openai, openai_live, xai, nova, qwen,
            avartha_pipecat, phonic, livekit).
        tick_duration_ms: Duration of each tick in milliseconds.
        send_audio_instant: If True, send audio in one call per tick.
        model: Model identifier. If None, uses the provider's default.
        audio_format: Audio format for external communication. Defaults to
            telephony (8kHz μ-law).
        cascaded_config: Configuration for cascaded providers (livekit).
        trace_path: Optional private adapter protocol trace.
        language: Resolved run language for supported provider hints. OpenAI
            input transcription retains its explicit transcription_language setting.
        avartha_config: Connection settings for a hosted Avartha agent.
        live_config: Frontend and delegated backend settings for openai_live.

    Returns:
        Tuple of (adapter, resolved_model).

    Raises:
        ValueError: If the provider is unknown.
    """
    adapter_class = get_adapter_class(provider)
    if voice is not None and provider not in {"openai", "openai_live"}:
        raise ValueError("voice override requires openai or openai_live")
    if live_config is not None and provider != "openai_live":
        raise ValueError("live_config requires openai_live")
    # --- Resolve reasoning_effort default ---
    if reasoning_effort is None:
        reasoning_effort = DEFAULT_AUDIO_NATIVE_REASONING_EFFORT.get(provider)

    if provider == "livekit":
        from realbench.data_model.cascaded import CascadedConfig

        config = cascaded_config or CascadedConfig()
        return (
            adapter_class(
                tick_duration_ms=tick_duration_ms,
                cascaded_config=config,
                send_audio_instant=send_audio_instant,
                audio_format=audio_format,
            ),
            config.llm.model if model is None else model,
        )

    model = DEFAULT_AUDIO_NATIVE_MODELS[provider] if model is None else model
    if provider == "openai_live":
        from realbench.data_model.live_config import LiveConfig

        config = live_config or LiveConfig()
        if voice is not None:
            config = config.model_copy(update={"voice": voice})
        return (
            adapter_class(
                tick_duration_ms=tick_duration_ms,
                send_audio_instant=send_audio_instant,
                model=model,
                reasoning_effort=reasoning_effort,
                config=config,
                audio_format=audio_format,
                trace_path=trace_path,
            ),
            model,
        )
    if provider == "qwen_agent":
        return (
            create_registered_adapter(
                provider,
                tick_duration_ms=tick_duration_ms,
                send_audio_instant=send_audio_instant,
                qwen_agent_config=qwen_agent_config,
                model=model,
                reasoning_effort=reasoning_effort,
                audio_format=audio_format,
                language=language,
                trace_path=trace_path,
            ),
            model,
        )

    options = {}
    if provider == "openai":
        options.update(voice=voice, transcription_language=transcription_language)
    if provider == "xai":
        options["language"] = language
    if provider == "avartha_pipecat":
        options["avartha_config"] = avartha_config
    if provider not in {"xai", "nova", "qwen", "phonic"}:
        options["audio_format"] = audio_format
    return (
        adapter_class(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
            **options,
        ),
        model,
    )
