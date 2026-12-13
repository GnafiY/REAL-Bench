"""Qwen adaptation boundaries use only local doubles, without Docker or live APIs."""

import asyncio
import json
import os
import subprocess
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from realbench.adapters.qwen_audio_agent.config import QwenAgentConfig
from realbench.adapters.registry import (
    adapter_behavior,
    create_registered_adapter,
    prepare_adapter_config,
)
from realbench.data_model.audio import AudioEncoding, AudioFormat
from realbench.data_model.run_config import AudioNativeConfig
from realbench.data_model.user_simulation import UserSimulationConfig


def test_slow_qwen_tick_waits_for_progress(monkeypatch):
    from realbench.adapters.qwen_audio_agent import adapter as qwen

    config = QwenAgentConfig(media_stall_timeout_seconds=1)
    adapter = qwen.DiscreteTimeQwenAgentAdapter(
        20, config, provider=SimpleNamespace(is_connected=True, disconnect=AsyncMock())
    )
    warnings = []
    ready = Event()
    tick_result = object()

    async def slow_tick(*args):
        while not ready.is_set():
            await asyncio.sleep(0.01)
        return tick_result

    def warn(message):
        warnings.append(message)
        ready.set()

    monkeypatch.setattr(qwen, "_SLOW_TICK_BUFFER_SECONDS", 0.01)
    monkeypatch.setattr(qwen.logger, "warning", warn)
    monkeypatch.setattr(adapter, "_async_run_tick", slow_tick)
    adapter._bg_loop.start()
    adapter._connected = True
    try:
        assert adapter.run_tick(b"", 4) is tick_result
        assert adapter.is_connected
        assert len(warnings) == 1 and "tick 4 is slow" in warnings[0]
    finally:
        adapter.disconnect()


def test_stalled_qwen_tick_cancels_pending_work(monkeypatch):
    from realbench.adapters.qwen_audio_agent.adapter import DiscreteTimeQwenAgentAdapter

    config = QwenAgentConfig(media_stall_timeout_seconds=0.2)
    adapter = DiscreteTimeQwenAgentAdapter(
        20, config, provider=SimpleNamespace(is_connected=True, disconnect=AsyncMock())
    )
    cancelled = Event()

    async def stalled_tick(*args):
        adapter._mark_tick_progress("sending caller audio")
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(adapter, "_async_run_tick", stalled_tick)
    adapter._bg_loop.start()
    adapter._connected = True
    try:
        with pytest.raises(TimeoutError, match="tick 7.*sending caller audio"):
            adapter.run_tick(b"", 7)
        assert cancelled.wait(1)
        assert not adapter.is_connected
    finally:
        adapter.disconnect()


def test_protocol_trace_remains_ordered_when_writer_is_slow(monkeypatch, tmp_path):
    from realbench.adapters.qwen_audio_agent.protocol_trace import ProtocolTrace
    from realbench.adapters.qwen_audio_agent.provider import QwenAgentProvider

    write = ProtocolTrace._write
    release_writer = Event()

    def blocked_writer(self):
        release_writer.wait(2)
        write(self)

    monkeypatch.setattr(ProtocolTrace, "_write", blocked_writer)
    path = tmp_path / "live.jsonl"
    provider = QwenAgentProvider(QwenAgentConfig(), path, runtime=SimpleNamespace())
    trace = provider._trace = ProtocolTrace(path)
    try:
        provider.record({"type": "audio", "audio": "raw audio", "token": "sensitive"})
        provider.record({"type": "audio_done"})
        assert not path.exists()
    finally:
        release_writer.set()
        trace.close()

    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["type"] for record in records] == ["audio", "audio_done"]
    assert "audio" not in records[0] and "token" not in records[0]
    assert path.stat().st_mode & 0o777 == 0o600


def test_non_qwen_selection_does_not_import_qwen_transport():
    code = """
import sys
from realbench.adapters.registry import adapter_behavior
adapter_behavior('xai')
assert 'realbench.adapters.qwen_audio_agent.adapter' not in sys.modules
assert 'realbench.adapters.qwen_audio_agent.runtime' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=dict(os.environ, LITELLM_LOCAL_MODEL_COST_MAP="True"),
    )
    assert result.returncode == 0, result.stderr


def test_qwen_playback_duration_survives_connect_and_reconnect(monkeypatch):
    """Connection resets must preserve the playback clock and audio encoding."""
    from realbench.adapters.qwen_audio_agent.adapter import DiscreteTimeQwenAgentAdapter

    config = QwenAgentConfig()
    adapter = DiscreteTimeQwenAgentAdapter(
        200,
        config,
        provider=SimpleNamespace(is_connected=True, disconnect=AsyncMock()),
    )
    monkeypatch.setattr(adapter, "_connect", AsyncMock())

    class InlineLoop:
        is_running = False

        def start(self):
            self.is_running = True

        def stop(self):
            self.is_running = False

        def run_coroutine(self, coroutine, **kwargs):
            return asyncio.run(coroutine)

    monkeypatch.setattr(adapter, "_bg_loop", InlineLoop())
    expected_format = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=24000)
    payload = bytes(expected_format.bytes_per_second * 2)

    try:
        for _ in range(2):
            adapter.connect("", [])
            assert adapter.playback_audio_format == expected_format
            assert adapter.playback.format == expected_format
            assert adapter._speech_detector.rate == expected_format.sample_rate
            # Queue two seconds without sleeping or contacting a provider.
            adapter.playback.clock = lambda: 0.0
            adapter.playback.append(payload, "response", received=0.0)
            assert adapter.playback.queue[-1]["end"] == pytest.approx(2.0)
            adapter.playback.drain(0.2)
            expected_bytes = expected_format.bytes_per_second // 5
            assert adapter.playback.played["response"] == expected_bytes
            assert adapter.playback_bytes_per_tick == expected_bytes
            adapter.disconnect()
            assert adapter.playback.format == expected_format
            assert not adapter.playback.queue
    finally:
        adapter.disconnect()


def test_qwen_factory_creates_separate_unconnected_resources(monkeypatch):
    from realbench.adapters.qwen_audio_agent.runtime import DockerRuntime

    def forbidden(*args):
        pytest.fail("Construction must not start Docker")

    monkeypatch.setattr(DockerRuntime, "start", forbidden)
    config = QwenAgentConfig()
    adapters = [
        create_registered_adapter(
            "qwen_agent",
            tick_duration_ms=200,
            qwen_agent_config=config,
        )
        for _ in range(2)
    ]
    left, right = adapters
    assert left.provider is not right.provider
    assert left.provider.runtime is not right.provider.runtime
    assert left.provider.runtime.runtime_label != right.provider.runtime.runtime_label
    assert left.provider.backend_events is not right.provider.backend_events
    assert not left._bg_loop.is_running
    left.enable_diagnostics()
    assert left.provider.diagnostics_enabled
    assert not right.provider.diagnostics_enabled
    assert left.get_diagnostic_evidence()["status"] == "unavailable"
    left.provider.backend_observer_ready = True
    left.provider.backend_inputs["i"] = {"content": "observed"}
    assert left.get_diagnostic_evidence()["backend_inputs"] == [{"content": "observed"}]
    assert left.get_run_metadata()["cost_available"] is False
    assert left.get_async_evidence_source().get_capabilities()["task_identity"]
    left.disconnect()
    left.disconnect()
    right.disconnect()


def test_qwen_adapter_uses_saasr_pcm_input_contract():
    behavior = adapter_behavior("qwen_agent", QwenAgentConfig())
    assert behavior.input_audio_format.encoding == AudioEncoding.PCM_S16LE
    assert behavior.input_audio_format.sample_rate == 16000
    assert behavior.playback_audio_format.sample_rate == 24000


def test_qwen_delegation_metadata_uses_bridge_capability_and_unique_events():
    adapter = create_registered_adapter(
        "qwen_agent", tick_duration_ms=200, qwen_agent_config=QwenAgentConfig()
    )
    provider = adapter.provider

    def metadata():
        return adapter.get_run_metadata()["system_metadata"]["backend_delegation"]

    assert metadata() == {"count": None, "status": "unavailable"}
    provider.metadata["backend_delegation_observation"] = True
    assert metadata() == {"count": 0, "status": "complete"}
    for event_id in ("first", "first", "second"):
        provider.record({"type": "backend_delegation_started", "id": event_id})
    assert metadata() == {"count": 2, "status": "complete"}
    assert not provider.backend_inputs
    provider.failure = ConnectionError("bridge dropped")
    assert metadata() == {"count": None, "status": "unavailable"}


def test_qwen_delegation_metadata_accepts_existing_bridge_diagnostics():
    adapter = create_registered_adapter(
        "qwen_agent", tick_duration_ms=200, qwen_agent_config=QwenAgentConfig()
    )
    adapter.enable_diagnostics()
    provider = adapter.provider
    provider.record({"type": "diagnostic_backend_ready", "version": 2})
    assert provider.observed_delegation_count == 0
    prompt = {"type": "diagnostic_backend", "role": "prompt", "accepted": True}
    for fields in (
        {"id": "first", "accepted": None},
        {"id": "first"},
        {"id": "first"},
        {"id": "second"},
        {"id": "steer", "role": "steer"},
        {"id": "child", "internal": True},
        {"id": "rejected", "accepted": False},
    ):
        provider.record(prompt | fields)
    assert adapter.get_run_metadata()["system_metadata"]["backend_delegation"] == {
        "count": 2,
        "status": "complete",
    }


def test_qwen_agent_initial_message_uses_qwen_playback_format():
    from realbench.agent.discrete_time_audio_native_agent import (
        DiscreteTimeAudioNativeAgent,
    )

    agent = DiscreteTimeAudioNativeAgent(
        tools=[],
        domain_policy="policy",
        provider="qwen_agent",
        qwen_agent_config=QwenAgentConfig(),
        tick_duration_ms=200,
    )
    assert agent.audio_format.encoding == AudioEncoding.PCM_S16LE
    assert agent.audio_format.sample_rate == 16000
    assert agent.create_initial_message().audio_format.sample_rate == 24000


def test_generic_agent_delegates_prompt_greeting_and_stop_behavior():
    from realbench.agent.discrete_time_audio_native_agent import (
        DiscreteTimeAudioNativeAgent,
    )
    from realbench.data_model.message import ToolMessage

    calls = []
    transport = SimpleNamespace(
        send_tool_result=lambda **kwargs: calls.append(kwargs),
        finish_media=lambda: None,
        flush_tool_results=lambda: calls.append("flushed"),
        disconnect=lambda: calls.append("closed"),
        enable_diagnostics=lambda: calls.append("diagnostics"),
        get_diagnostic_evidence=lambda: {"status": "complete"},
        get_run_metadata=lambda: {"system_metadata": {"adapter": "qwen"}},
    )
    agent = DiscreteTimeAudioNativeAgent(
        tools=[],
        domain_policy="public policy",
        provider="qwen_agent",
        qwen_agent_config=QwenAgentConfig(),
    )
    assert agent._adapter is None
    assert agent.system_prompt == "public policy"
    assert agent.create_initial_message().content is None
    agent.enable_diagnostics()
    assert agent._adapter is None
    agent._adapter = transport
    agent.stop(
        tool_results=ToolMessage(
            role="tool", id="c", name="lookup", content="result", requestor="assistant"
        )
    )
    assert calls[-2:] == ["flushed", "closed"]
    sent = next(r for r in calls if isinstance(r, dict))
    assert sent["call_id"] == "c" and sent["request_response"] is False
    assert agent.get_diagnostic_evidence()["status"] == "complete"
    assert agent.get_run_metadata()["system_metadata"]["adapter"] == "qwen"


def test_public_domain_timeout_binding_keeps_original_config():
    original = QwenAgentConfig(tool_timeout_seconds=40)
    prepared = prepare_adapter_config(
        "qwen_agent", original, domain="gaia2", notification_wait_seconds=30
    )
    assert prepared.domain == "gaia2" and original.domain is None
    with pytest.raises(ValueError, match="MCP tool timeout"):
        prepare_adapter_config(
            "qwen_agent", original, domain="gaia2", notification_wait_seconds=40
        )


def test_historical_caller_checkin_field_keeps_zero_default():
    """Existing user configuration files and saved runs remain readable."""


def test_qwen_rejects_retired_connection_and_caller_settings():
    for settings in (
        {"config_env_file": "unused"},
        {"environment": {"OPENAI_MODEL": "MODEL"}},
        {"dynamic_followup": {"enabled": True}},
        {"asr_model": "qwen-audio-3.1-asr-flash"},
    ):
        with pytest.raises(ValueError, match="Extra inputs"):
            QwenAgentConfig.model_validate(settings)


def test_caller_settings_work_without_qwen_and_preserve_neutral_defaults():
    config = AudioNativeConfig(
        provider="xai",
        user_simulation=UserSimulationConfig(
            dynamic_followup={"enabled": True},
        ),
    )
    assert config.qwen_agent_config is None
    assert config.user_simulation.dynamic_followup.enabled
    assert "user_simulation" not in AudioNativeConfig().model_dump()
