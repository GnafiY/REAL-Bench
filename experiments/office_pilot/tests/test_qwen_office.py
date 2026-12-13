"""Exercise the fixed Mandarin voice recipe without a container or API."""

import base64
import json
import wave
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from office_pilot import run_live
from office_pilot.fixtures import DATA_DIR


@pytest.mark.parametrize(
    "six_turn_gate", [None, "assistant_speech_then_silence", "timeout"]
)
def test_office_qwen_uses_audio_and_real_tool_events(
    tmp_path, monkeypatch, six_turn_gate
):
    pilot = DATA_DIR / ("office24-six-turn" if six_turn_gate else "travel-duo")
    case = "office24_01" if six_turn_gate else "seed_0001"
    script = json.loads((pilot / case / "case.json").read_text())["user_script"]

    clock = [0.0]
    monkeypatch.setattr(
        run_live,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0]),
    )
    caller = Mock(pending=None, caught_up=True, revision=0)
    caller.opening.return_value = SimpleNamespace(text="查九月报销", audio=bytes(1600))
    caller.advance.return_value = []
    caller.poll.side_effect = lambda: (
        (SimpleNamespace(text=run_live.STOP), False) if caller.request.called else None
    )
    caller.profile.model = caller.tts.model_id = caller.tts.voice_id = "test"
    caller.api.value.return_value = "test-asr"
    monkeypatch.setattr(run_live, "OnlineCaller", lambda _: caller)
    adapter = Mock()
    adapter.get_diagnostic_evidence.return_value = {
        "status": "complete",
        "reason": None,
        "backend_inputs": [],
    }
    adapter.provider.runtime.redact.side_effect = lambda content: content
    adapter.audio_format.sample_rate = 16000
    adapter.playback_audio_format.sample_rate = 24000
    adapter.playback.pending_chunks.return_value = 0
    adapter.provider.metadata = dict(
        frontend_model="front", backend_model="back", locale="zh-CN"
    )
    factory = Mock(return_value=adapter)
    monkeypatch.setattr(run_live, "DiscreteTimeQwenAgentAdapter", factory)
    monkeypatch.setattr(run_live, "load_provider_environment", lambda: None)
    call = SimpleNamespace(
        name="get_expense_report", id="query", arguments={"month": "2026-09"}
    )

    def tick(pcm):
        assert len(pcm) == 6400
        before = clock[0]
        clock[0] = round(before + 0.2, 2)
        playback = []
        play = before == 13
        if six_turn_gate:
            play = False
            if (
                six_turn_gate == "assistant_speech_then_silence"
                and caller.spoke.call_count == 3
            ):
                third_start = caller.spoke.call_args.args[0]
                lag = before * 1000 - third_start - script[2]["duration_ms"]
                play = 800 <= lag < 1000
        if play:
            audio = base64.b64encode(b"\x00\x20" * 4800).decode()
            playback.append(dict(role="agent", start=before, audio=audio))
        return SimpleNamespace(
            media_timeline=playback,
            contains_speech=bool(playback),
            events=[{"type": "gateway_event"}],
            tool_calls=[call] if not six_turn_gate and before == 3 else [],
        )

    adapter.run_tick.side_effect = tick
    path = tmp_path / "qwen.json"
    path.write_text("{}")
    out = tmp_path / "calls"
    args = SimpleNamespace(
        pilot=pilot,
        case=case,
        output=out,
        qwen_agent_config=path,
        timeout=70,
        trigger_wait=20,
        final_wait=20,
        office_noise_snr_db=15 if six_turn_gate == "timeout" else None,
    )
    run_live.run(args)
    assert factory.call_args.kwargs["language"] == "zh-CN"
    assert factory.call_args.kwargs["config"].domain == "office_pilot"
    rows = [
        json.loads(line)
        for line in (out / args.case / "events.jsonl").read_text().splitlines()
    ]
    starts = [r for r in rows if r["event"] == "user_start"]
    assert len(starts) == len(script)
    if six_turn_gate:
        assert starts[3]["trigger_resolution"] == six_turn_gate
        assert all(r["source"] == "timed_fixture" for r in starts)
        assert [r["utterance"] for r in starts] == [t["utterance"] for t in script]
        ends = [r for r in rows if r["event"] == "user_end"]
        assert ends[-1]["audio_end_ms"] <= rows[-1]["at_ms"]
    else:
        assert adapter.send_tool_result.call_args.args[0] == "query"
        assert json.loads(adapter.send_tool_result.call_args.args[1])["ok"]
        second = next(r for r in rows if r["event"] == "user_start" and r["step"] == 2)
        assert (
            next(r for r in rows if r["event"] == "tool_start")["at_ms"] + 2000
            == second["at_ms"]
        )
        assert (
            second["at_ms"] < next(r for r in rows if r["event"] == "tool_end")["at_ms"]
        )
        with wave.open(str(out / args.case / "call.wav")) as stream:
            assert stream.getnchannels() == 2
            stream.setpos(13 * 8000)
            assert any(stream.readframes(1600)[2::4])
    if six_turn_gate == "timeout":
        with (
            wave.open(str(out / case / "caller-clean.wav")) as clean,
            wave.open(str(out / case / "call.wav")) as mixed,
        ):
            assert clean.getnframes() == mixed.getnframes()
            assert not any(clean.readframes(1600))
            preamble = mixed.readframes(1600)
            assert any(preamble[0::4]) or any(preamble[1::4])
            assert not any(preamble[2::4]) and not any(preamble[3::4])
    result = json.loads((out / args.case / "run.json").read_text())
    assert (
        result["frontend"],
        result["backend_model"],
        result["turns_sent"],
        result["stop"],
    ) == ("front", "back", len(script), "simulated_user_hangup")
