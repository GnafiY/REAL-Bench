"""Serializable settings for the complete Qwen Audio Agent system."""

import re
from typing import Any, Literal
from urllib.parse import urlencode, urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from realbench.config import (
    DEFAULT_API_CONFIG_DIR,
    DEFAULT_MIMO_API_BASE,
    DEFAULT_MIMO_API_KEY_ENV,
    DEFAULT_MIMO_ASR_MODEL,
    DEFAULT_MIMO_TTS_MODEL,
    DEFAULT_MIMO_TTS_VOICE,
    DEFAULT_PCM_SAMPLE_RATE,
    DEFAULT_QWEN_AGENT_BOOT_TIMEOUT_SECONDS,
    DEFAULT_QWEN_AGENT_IMAGE,
    DEFAULT_QWEN_AGENT_MAX_BUFFER_SECONDS,
    DEFAULT_QWEN_AGENT_TOOL_TIMEOUT_SECONDS,
    DEFAULT_QWEN_OUTPUT_SAMPLE_RATE,
)
from realbench.data_model.audio import AudioEncoding, AudioFormat
from realbench.utils.api_config import configuration_directory, get_api_configuration

# The evaluation harness supplies mono PCM16 at this rate. The adapter
# converts it to the provider's negotiated rate.
QWEN_AGENT_INPUT_AUDIO_FORMAT = AudioFormat(
    encoding=AudioEncoding.PCM_S16LE,
    sample_rate=DEFAULT_PCM_SAMPLE_RATE,
    channels=1,
)


class SpeechToSpeechConfig(BaseModel):
    """Managed native speech frontend; credentials remain dotenv references."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    llm_api_key_env: str = "LLM_API_KEY"
    llm_base_url_env: str = "LLM_API_URL"
    llm_model_env: str = "LLM_MODEL"
    llm_fallback_api_key_env: str | None = None
    llm_fallback_base_url_env: str | None = None
    mimo_api_key_env: str = DEFAULT_MIMO_API_KEY_ENV
    mimo_base_url: str = DEFAULT_MIMO_API_BASE
    asr_model: Literal["mimo-v2.5-asr", "qwen-audio-3.1-asr-flash"] = (
        DEFAULT_MIMO_ASR_MODEL
    )
    asr_provider_env: str = "QWEN_AUDIO_REALTIME_PROVIDER"
    asr_base_url_env: str = "QWEN_AUDIO_REALTIME_BASE_URL"
    asr_api_key_env: str = "DASHSCOPE_API_KEY3"
    tts_model: Literal["mimo-v2.5-tts"] = DEFAULT_MIMO_TTS_MODEL
    voice: Literal["Dean", "Chloe", "Mia", "Milo"] = DEFAULT_MIMO_TTS_VOICE
    language: str = "en"
    llm_api: Literal["responses-api"] = "responses-api"
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh", "max"] = "none"
    request_timeout_seconds: float = Field(default=60, gt=0)
    audio_max_retries: int = Field(default=1, ge=0, le=3)

    @field_validator(
        "llm_api_key_env",
        "llm_base_url_env",
        "llm_model_env",
        "mimo_api_key_env",
        "asr_provider_env",
        "asr_base_url_env",
        "asr_api_key_env",
        "llm_fallback_api_key_env",
        "llm_fallback_base_url_env",
    )
    @classmethod
    def references(cls, value):
        """Accept environment variable names only."""
        if value is not None and not re.fullmatch(r"[A-Z_][A-Z0-9_]*", value):
            raise ValueError(
                "Speech settings must reference environment variable names"
            )
        return value

    @model_validator(mode="after")
    def paired_fallback(self):
        """A fallback endpoint needs both its own URL and credential reference."""
        if (self.llm_fallback_api_key_env is None) != (
            self.llm_fallback_base_url_env is None
        ):
            raise ValueError(
                "Speech LLM fallback requires both key and base URL references"
            )
        return self


def _resolve_voice_frontend_url(base_url: str, *, provider: str, model: str) -> str:
    """Normalize a configured HTTP/WebSocket base URL for Qwen Audio Agent frontends."""
    raw = (base_url or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    if parsed.scheme in {"ws", "wss"} and (
        "/live/sessions" in parsed.path or "/realtime" in parsed.path
    ):
        return raw
    if provider != "openai":
        return raw
    base = raw.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base.removeprefix("https://")
    elif base.startswith("http://"):
        base = "ws://" + base.removeprefix("http://")
    api_root = base if base.endswith("/v1") else f"{base}/v1"
    endpoint = (
        f"{api_root}/live/sessions"
        if model.startswith("gpt-live")
        else f"{api_root}/realtime"
    )
    host = urlsplit(endpoint).hostname
    if host and host != "api.openai.com" and "model=" not in urlsplit(endpoint).query:
        sep = "&" if "?" in endpoint else "?"
        endpoint = f"{endpoint}{sep}{urlencode({'model': model})}"
    return endpoint


class VoiceFrontendConfig(BaseModel):
    """Explicit cloud voice frontend selection for Qwen Audio Agent Harness."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    provider: Literal["openai", "dashscope"] = "openai"
    model: str = "gpt-live-1"
    api_key_env: str = "OPENAI_LIVE_API_KEY"
    base_url_env: str | None = "OPENAI_LIVE_BASE_URL"
    voice: str = ""

    @field_validator("api_key_env", "base_url_env")
    @classmethod
    def env_references(cls, value):
        if value is not None and not re.fullmatch(r"[A-Z_][A-Z0-9_]*", value):
            raise ValueError(
                "Voice frontend settings must reference environment variable names"
            )
        return value


class QwenAgentConfig(BaseModel):
    """Launch one isolated system per call; credentials are environment references."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    image: str = DEFAULT_QWEN_AGENT_IMAGE
    runtime: Literal["docker", "local"] = "docker"
    qwen_root: str | None = None
    node_bin: str | None = None
    domain: str | None = Field(default=None, exclude=True)
    api_config_dir: str = DEFAULT_API_CONFIG_DIR

    @model_validator(mode="before")
    @classmethod
    def resolve_shared_api_settings(cls, value):
        """Select the shared Agent connection and optional speech frontend."""
        if not isinstance(value, dict):
            return value
        value = dict(value)
        directory = str(configuration_directory(value.get("api_config_dir")))
        value["api_config_dir"] = directory
        if value.get("speech_to_speech") == {}:
            frontend = get_api_configuration(directory, "qw")
            value["speech_to_speech"] = {
                "llm_api_key_env": "QWEN_S2S_LLM_API_KEY",
                "llm_base_url_env": "QWEN_S2S_LLM_BASE_URL",
                "llm_model_env": "QWEN_S2S_LLM_MODEL",
                **{
                    target: setting
                    for target, source in (
                        ("asr_model", "QWEN_S2S_ASR_MODEL"),
                        ("tts_model", "QWEN_S2S_TTS_MODEL"),
                        ("voice", "QWEN_S2S_VOICE"),
                        ("reasoning_effort", "QWEN_S2S_REASONING_EFFORT"),
                    )
                    if (setting := frontend.value(source)) is not None
                },
            }
        return value

    boot_timeout_seconds: float = Field(
        default=DEFAULT_QWEN_AGENT_BOOT_TIMEOUT_SECONDS, gt=0
    )
    tool_timeout_seconds: float = Field(
        default=DEFAULT_QWEN_AGENT_TOOL_TIMEOUT_SECONDS, gt=0
    )
    media_stall_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        allow_inf_nan=False,
        description="Maximum time a media tick may go without making progress.",
    )
    max_buffer_seconds: float = Field(
        default=DEFAULT_QWEN_AGENT_MAX_BUFFER_SECONDS, gt=0
    )
    speech_to_speech: SpeechToSpeechConfig | None = None
    voice_frontend: VoiceFrontendConfig | None = None
    mock_backend: bool = False
    mock_backend_controller: Any = Field(default=None, exclude=True, repr=False)
    playback_sample_rate: Literal[16000, 24000] = DEFAULT_QWEN_OUTPUT_SAMPLE_RATE

    @model_validator(mode="after")
    def _validate_frontend_selection(self):
        if self.speech_to_speech is not None and self.voice_frontend is not None:
            raise ValueError(
                "Configure either speech_to_speech or voice_frontend, not both"
            )
        return self

    @property
    def delegation_payload_source(self) -> Literal["native_c_del", "harness_transcript"]:
        if self.voice_frontend is not None and self.voice_frontend.model.startswith(
            "gpt-live"
        ):
            return "harness_transcript"
        return "native_c_del"

    def resolved_environment(self) -> dict[str, str]:
        """Resolve only the shared settings needed by the container."""
        api = get_api_configuration(self.api_config_dir, "qw")
        use_mock = bool(self.mock_backend or self.mock_backend_controller is not None)
        if not self.speech_to_speech and not self.voice_frontend:
            try:
                return api.agent_environment()
            except ValueError:
                if not use_mock:
                    raise
                result = {}
                for target, source in (
                    ("QWEN_AUDIO_REALTIME_PROVIDER", "QWEN_AUDIO_REALTIME_PROVIDER"),
                    ("QWEN_AUDIO_REALTIME_MODEL", "QWEN_AUDIO_REALTIME_MODEL"),
                    ("QWEN_AUDIO_REALTIME_URL", "QWEN_AUDIO_REALTIME_BASE_URL"),
                    ("QWEN_AUDIO_REALTIME_API_KEY", "DASHSCOPE_API_KEY"),
                ):
                    value = api.value(source)
                    if not value:
                        raise ValueError(f"Missing Agent setting {source}")
                    result[target] = value
                return result
        try:
            selected = api.agent_environment(include_realtime=False)
        except ValueError:
            if not use_mock:
                raise
            selected = {}

        def resolve(name):
            if name not in api.values:
                raise ValueError(f"Missing environment variable {name}")
            return api.value(name)

        if self.voice_frontend is not None:
            vf = self.voice_frontend
            api_key = resolve(vf.api_key_env)
            if not api_key:
                raise ValueError(f"Missing voice frontend setting {vf.api_key_env}")
            base_url = (
                api.value(vf.base_url_env, "") if vf.base_url_env is not None else ""
            ) or ""
            realtime_url = _resolve_voice_frontend_url(
                base_url, provider=vf.provider, model=vf.model
            )
            selected.update(
                QWEN_AUDIO_REALTIME_PROVIDER=vf.provider,
                QWEN_AUDIO_REALTIME_MODEL=vf.model,
                QWEN_AUDIO_REALTIME_API_KEY=api_key,
                QWEN_AUDIO_REALTIME_URL=realtime_url,
                QWEN_AUDIO_REALTIME_VOICE=vf.voice,
            )
            return selected

        if self.speech_to_speech:
            speech = self.speech_to_speech
            for target, source in {
                "REALBENCH_S2S_LLM_API_KEY": speech.llm_api_key_env,
                "REALBENCH_S2S_LLM_BASE_URL": speech.llm_base_url_env,
                "REALBENCH_S2S_LLM_MODEL": speech.llm_model_env,
                "REALBENCH_S2S_MIMO_API_KEY": speech.mimo_api_key_env,
            }.items():
                selected[target] = resolve(source)
                if not selected[target]:
                    raise ValueError(f"Missing speech setting {source}")
            if speech.asr_model == "qwen-audio-3.1-asr-flash":
                if resolve(speech.asr_provider_env) != "dashscope":
                    raise ValueError(
                        "Qwen frontend ASR requires the dashscope provider"
                    )
                for target, source in {
                    "REALBENCH_S2S_ASR_API_KEY": speech.asr_api_key_env,
                    "REALBENCH_S2S_ASR_BASE_URL": speech.asr_base_url_env,
                }.items():
                    selected[target] = resolve(source)
                    if not selected[target]:
                        raise ValueError(f"Missing speech setting {source}")
            if speech.llm_fallback_api_key_env is not None:
                for target, source in {
                    "REALBENCH_S2S_LLM_FALLBACK_API_KEY": speech.llm_fallback_api_key_env,
                    "REALBENCH_S2S_LLM_FALLBACK_BASE_URL": speech.llm_fallback_base_url_env,
                }.items():
                    selected[target] = resolve(source)
                    if not selected[target]:
                        raise ValueError(f"Missing speech setting {source}")
            selected.update(
                REALBENCH_S2S_CONFIG=speech.model_dump_json(),
                QWEN_AUDIO_REALTIME_PROVIDER="speech-to-speech",
                QWEN_AUDIO_REALTIME_URL="ws://127.0.0.1:8765/v1/realtime",
                QWEN_AUDIO_REALTIME_API_KEY="",
                QWEN_AUDIO_REALTIME_MODEL="",
                QWEN_AUDIO_REALTIME_VOICE="",
            )
        return selected

    @field_validator("image")
    @classmethod
    def image_reference(cls, value):
        """Reject Docker option strings; subprocesses never invoke a shell."""
        if not value or value.startswith("-") or any(c.isspace() for c in value):
            raise ValueError("image must be a Docker image reference")
        return value
