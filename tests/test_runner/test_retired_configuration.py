"""New runs reject removed settings while saved trajectories remain readable."""

import argparse

import pytest

from realbench.adapters.registry import create_adapter, get_adapter_class
from realbench.agent.discrete_time_audio_native_agent import (
    DiscreteTimeAudioNativeAgent,
)
from realbench.cli import add_run_args
from realbench.config import DEFAULT_OPENAI_LIVE_BACKEND_MODEL
from realbench.data_model.live_config import LiveConfig
from realbench.data_model.run_config import AudioNativeConfig
from realbench.data_model.simulation import Info, Results, TextRunConfig, VoiceRunConfig


def saved_results(provider):
    audio = {"provider": provider, "model": "historical-model"}
    if provider == "openai_live":
        audio["live_config"] = {"backend_model": "historical-backend"}
    return {
        "info": {
            "git_commit": "historical",
            "num_trials": 1,
            "max_steps": 10,
            "max_errors": 1,
            "agent_info": {"implementation": "audio_native"},
            "user_info": {"implementation": "voice"},
            "environment_info": {"domain_name": "gaia2", "policy": "policy"},
            "audio_native_config": audio,
            "retrieval_config": "historical-retrieval",
        },
        "tasks": [],
        "simulations": [],
    }


def test_retired_provider_cannot_load_or_start():
    provider = "gemini"
    with pytest.raises(ValueError, match="provider"):
        Results.model_validate(saved_results(provider))
    with pytest.raises(ValueError, match="provider"):
        AudioNativeConfig(provider=provider)
    with pytest.raises(ValueError, match="retired or unsupported"):
        create_adapter(provider, tick_duration_ms=200)
    with pytest.raises(ValueError, match="retired or unsupported"):
        DiscreteTimeAudioNativeAgent(tools=[], domain_policy="", provider=provider)


@pytest.mark.parametrize(
    "setting", ["retrieval_config", "retrieval_config_kwargs", "elicitation"]
)
def test_new_gaia2_runs_reject_old_domain_settings(setting):
    with pytest.raises(ValueError, match=setting):
        TextRunConfig.model_validate({setting: "obsolete"})


@pytest.mark.parametrize(
    "field,value",
    [
        ("live_config", {"backend_model": "historical"}),
        ("user_audio_renderer", "standard"),
    ],
)
def test_current_and_saved_audio_reject_retired_configuration(field, value):
    settings = {"provider": "openai", field: value}
    with pytest.raises(ValueError, match=field):
        AudioNativeConfig.model_validate(settings)
    with pytest.raises(ValueError, match=field):
        Info.model_validate({"audio_native_config": settings})


def test_saved_voice_trajectory_can_read_retired_yield_thresholds():
    saved = saved_results("openai")
    audio = saved["info"]["audio_native_config"]
    audio.update(
        yield_threshold_when_interrupted_seconds=1.0,
        yield_threshold_when_interrupting_seconds=5.0,
    )
    assert Results.model_validate(saved).info.audio_native_config.provider == "openai"
    with pytest.raises(ValueError, match="yield_threshold"):
        AudioNativeConfig.model_validate(audio)


def test_openai_live_config_round_trips():
    config = AudioNativeConfig(
        provider="openai_live",
        model="gpt-live-1",
        live_config=LiveConfig(
            backend_model="gpt-5.6-terra",
            backend_reasoning_effort="low",
        ),
    )
    assert config.model_dump()["live_config"]["backend_model"] == "gpt-5.6-terra"
    default = AudioNativeConfig(provider="openai_live")
    assert default.live_config.backend_model == DEFAULT_OPENAI_LIVE_BACKEND_MODEL
    assert default.live_config.delegation_mode == "client"


def test_openai_live_factory_defaults_to_the_client_and_preserves_voice_override():
    pytest.importorskip("aiortc")
    assert get_adapter_class("openai_live").__name__ == "DiscreteTimeOpenAILiveAdapter"
    adapter, _ = create_adapter("openai_live", tick_duration_ms=200)
    assert adapter._live_config.delegation_mode == "client"

    config = LiveConfig()
    adapter, _ = create_adapter(
        "openai_live",
        tick_duration_ms=200,
        voice="voice_saved",
        live_config=config,
    )
    assert adapter._live_config.voice == "voice_saved"
    assert config.voice == "marin"


def test_saved_live_trajectory_remains_readable():
    saved = saved_results("openai_live")
    results = Results.model_validate(saved)
    assert results.info.audio_native_config.live_config.backend_model == (
        "historical-backend"
    )


def test_cli_exposes_current_providers_and_live_config(tmp_path):
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    actions = {action.dest: action for action in parser._actions}
    providers = actions["audio_native_provider"].choices
    assert {"openai", "openai_live", "qwen_agent"} <= set(providers)
    assert "gemini" not in providers
    assert "live_config" in actions
    value = '{"delegation_mode":"responses","voice":"voice_saved"}'
    path = tmp_path / "live.json"
    path.write_text(value)
    saved_config = parser.parse_args(["--live-config", str(path)]).live_config
    assert saved_config == parser.parse_args(["--live-config", value]).live_config
    assert saved_config.delegation_mode == "responses"
    assert not {"retrieval_config", "retrieval_config_kwargs"} & actions.keys()
    assert VoiceRunConfig(audio_native_config=AudioNativeConfig(provider="openai"))
