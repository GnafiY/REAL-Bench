import asyncio
import base64

import pytest

from realbench.adapters.openai.events import AudioDeltaEvent
from realbench.adapters.openai.live_adapter import DiscreteTimeOpenAILiveAdapter
from realbench.adapters.openai.live_provider import (
    LiveInputTranscriptDelta,
    LiveTranscriptDelta,
    OpenAILiveProvider,
)
from realbench.config import (
    DEFAULT_OPENAI_LIVE_BACKEND_MODEL,
    DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
    TELEPHONY_ULAW_SILENCE,
)
from realbench.data_model.live_config import LiveConfig
from realbench.voice.audio_native.tick_result import TickResult


def _adapter():
    provider = OpenAILiveProvider(
        model="gpt-live-1",
        config=LiveConfig(backend_model="gpt-5.6-terra"),
        api_key="test-key",
    )
    return DiscreteTimeOpenAILiveAdapter(
        tick_duration_ms=200,
        model="gpt-live-1",
        config=provider.config,
        provider=provider,
    )


def _tick():
    return TickResult(tick_number=1, audio_sent_bytes=0, audio_sent_duration_ms=0)


def test_default_audio_native_config_uses_gpt_live_setup():
    from realbench.data_model.run_config import AudioNativeConfig

    assert AudioNativeConfig().provider == "openai"
    config = AudioNativeConfig(provider="openai_live")

    assert config.provider == "openai_live"
    assert config.model == "gpt-live-1"
    assert config.live_config is not None
    assert config.live_config.delegation_mode == "client"
    assert config.live_config.backend_model == DEFAULT_OPENAI_LIVE_BACKEND_MODEL
    assert config.live_config.backend_reasoning_effort == "low"
    assert config.live_config.voice == "marin"

    realtime = AudioNativeConfig(provider="openai")
    assert realtime.model == "gpt-realtime-1.5"
    assert realtime.live_config is None


def test_live_adapter_keeps_realtime_input_pacing():
    adapter = _adapter()
    assert adapter.realtime_pacing is True
    assert adapter.send_audio_instant is False


def test_live_adapter_converts_telephony_input_to_pcm16():
    adapter = _adapter()
    converted = adapter._converter.convert_input(TELEPHONY_ULAW_SILENCE * 80)
    assert len(converted) == 80 * DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE // 8000 * 2


def test_live_adapter_paces_converted_pcm_at_provider_sample_rate(monkeypatch):
    adapter = _adapter()
    calls = []

    async def send_audio_chunked(audio, send_fn, *, pcm_sample_rate=None):
        calls.append((len(audio), pcm_sample_rate))

    monkeypatch.setattr(adapter, "_start_media_receiver", lambda *args: None)
    monkeypatch.setattr(adapter, "_send_audio_chunked", send_audio_chunked)

    asyncio.run(adapter._execute_tick(TELEPHONY_ULAW_SILENCE * 1600, 1, _tick(), 0.0))

    assert calls == [(1600 * DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE // 8000 * 2, 24000)]


def test_live_adapter_converts_provider_audio_to_telephony():
    adapter = _adapter()
    pcm16 = b"\x00\x00" * DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE
    converted = adapter._converter.convert_output(pcm16)
    assert len(converted) == 8000
    assert converted == b"\xff" * 8000


def test_live_input_transcript_maps_to_speech_started():
    adapter = _adapter()
    tick = _tick()
    event = LiveInputTranscriptDelta(
        type="session.input_transcript.delta", delta="hello", start_ms=0, end_ms=100
    )

    asyncio.run(adapter._process_event(tick, event))

    assert tick.events == [event]
    assert tick.vad_events == ["speech_started"]
    assert tick.generated_text == []


def test_live_transcript_is_kept_as_diagnostic_text():
    adapter = _adapter()
    tick = _tick()
    event = LiveTranscriptDelta(
        type="response.output_audio_transcript.delta",
        delta="hello",
        response_id="resp_1",
        item_id="item_1",
        audio_position_bytes=0,
        start_ms=0,
        end_ms=100,
        received_monotonic=123.0,
    )

    asyncio.run(adapter._process_event(tick, event))

    assert tick.events == [event]
    assert tick.vad_events == []
    assert tick.generated_text == [
        {
            "response_id": "resp_1",
            "text": "hello",
            "source": "live_response_transcript",
            "received_monotonic": 123.0,
            "final": False,
        }
    ]


def test_live_audio_delta_is_converted_before_playback():
    adapter = _adapter()
    tick = _tick()
    pcm16 = b"\x00\x00" * DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE
    event = AudioDeltaEvent(
        type="response.output_audio.delta",
        delta=base64.b64encode(pcm16).decode("ascii"),
        response_id="resp_1",
        item_id="item_1",
    )

    asyncio.run(adapter._process_event(tick, event))

    assert tick.agent_audio_chunks == [(b"\xff" * 8000, "item_1")]
    assert tick.generated_text == []


def test_live_caller_speech_and_barge_in_are_forwarded(monkeypatch):
    adapter = _adapter()
    adapter._live_config.caller_boundary_mode = "signalled"
    monkeypatch.setattr(type(adapter), "is_connected", property(lambda self: True))
    calls = []
    monkeypatch.setattr(adapter.provider, "signal_caller_speech", calls.append)
    monkeypatch.setattr(
        adapter.provider, "cancel_in_progress_response", lambda: calls.append("cancel")
    )

    adapter.signal_caller_speech(True)
    adapter.signal_caller_speech(False)
    adapter.cancel_in_progress_response()

    assert calls == [True, False, "cancel"]


def test_barge_discards_queue_and_old_anonymous_audio_but_plays_next_phrase():
    async def run():
        adapter = _adapter()
        tick = _tick()
        adapter._stream_result = tick
        pcm = b"\x00\x40" * 2400

        def packet(at):
            return AudioDeltaEvent(
                type="response.output_audio.delta",
                delta=base64.b64encode(pcm).decode(),
                received_monotonic=at,
            )

        now = adapter.playback.clock()
        await adapter._media_event(adapter._process_event, packet(now))
        adapter._set_caller_active(True)
        assert not adapter.playback.pending_chunks()
        await adapter._media_event(adapter._process_event, packet(now + 0.1))
        adapter._set_caller_active(False)
        await adapter._media_event(adapter._process_event, packet(now + 0.2))
        assert not adapter.playback.pending_chunks()
        assert adapter.barge_discarded_bytes >= 1600
        await adapter._media_event(adapter._process_event, packet(now + 0.8))
        assert adapter.playback.pending_chunks()

    asyncio.run(run())


def test_audio_only_ignores_simulator_boundary_and_barge_in(monkeypatch):
    adapter = _adapter()
    adapter._live_config.delegation_mode = "client"
    monkeypatch.setattr(type(adapter), "is_connected", property(lambda _: True))
    monkeypatch.setattr(
        adapter.provider, "_send_event", lambda _: pytest.fail("sent boundary")
    )
    adapter.signal_caller_speech(True)
    adapter.cancel_in_progress_response()
    adapter.signal_caller_speech(False)
    assert not adapter._caller_active and adapter.barge_discarded_bytes == 0


@pytest.mark.parametrize("identified", [True, False])
def test_only_explicit_output_cancel_cuts_live_playback(identified):
    async def run():
        adapter = _adapter()
        adapter._stream_result = _tick()
        clock = [100.0]
        adapter.playback.clock = lambda: clock[0]

        async def receive(raw):
            for event in adapter.provider._normalize_event(raw):
                await adapter._media_event(adapter._process_event, event)

        def audio(response):
            return {
                "type": "live.media.audio",
                "audio": base64.b64encode(b"\x00\x40" * 2400).decode(),
                "received_monotonic": clock[0],
                **({"response_id": response} if identified else {}),
            }

        await receive(audio("r1"))
        queued = adapter.playback.pending_chunks()
        assert queued
        await receive({"type": "session.input_audio.muted"})
        assert adapter.playback.pending_chunks() == queued
        if identified:
            await receive(audio("r2"))
        await receive(
            {
                "type": "response.cancelled",
                **({"response_id": "r1"} if identified else {}),
            }
        )
        assert adapter.barge_discarded_bytes == len(queued[0][0])
        assert [item for _, item in adapter.playback.pending_chunks()] == (
            ["r2"] if identified else []
        )
        await receive(audio("r1"))
        assert adapter.barge_discarded_bytes > len(queued[0][0])
        clock[0] += 1.0
        await receive(audio("r3"))
        assert adapter.playback.pending_chunks()

    asyncio.run(run())
