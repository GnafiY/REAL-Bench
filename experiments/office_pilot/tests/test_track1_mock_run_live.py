"""Offline run_live.py integration tests for Track 1 mock backend and new triggers."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from office_pilot import run_live
from office_pilot.fixtures import DATA_DIR

SMOKE_PACK = DATA_DIR / "track1-mock-smoke"


def _make_stub_caller(run_live_module):
    caller = Mock(pending=None, caught_up=True, revision=0)
    caller.opening.side_effect = lambda text: SimpleNamespace(
        text=text,
        audio=b"\x7f" * (1600 * 10),  # 2.0s of 8kHz u-law audio
    )
    caller.advance.return_value = []
    caller.poll.side_effect = lambda: (
        (SimpleNamespace(text=run_live_module.STOP), False)
        if caller.request.called
        else None
    )
    caller.profile.model = caller.tts.model_id = caller.tts.voice_id = "test"
    caller.api.value.return_value = "test-asr"
    return caller


def test_run_live_a4_1_smoke_triggers_and_canonical_events(
    tmp_path: Path, monkeypatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr(
        run_live,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0]),
    )
    caller = _make_stub_caller(run_live)
    monkeypatch.setattr(run_live, "OnlineCaller", lambda _: caller)
    monkeypatch.setattr(run_live, "load_provider_environment", lambda: None)

    captured_config = {}
    adapter = Mock()
    adapter.model = "gpt-live-1"
    adapter.playback.pending_chunks.return_value = 0
    adapter.provider.client_backend_busy = False

    def make_adapter(**kwargs):
        captured_config["config"] = kwargs["config"]
        return adapter

    monkeypatch.setattr(run_live, "DiscreteTimeOpenAILiveAdapter", make_adapter)

    delegated = set()

    def run_tick(_audio):
        before_ms = round(clock[0] * 1000)
        clock[0] = round(clock[0] + 0.2, 2)
        controller = captured_config["config"].mock_backend_controller
        events = []

        # Simulate frontend delegating R1 right after R1 starts (t=2600ms)
        if before_ms == 2600 and "d1" not in delegated:
            delegated.add("d1")
            events.append(
                SimpleNamespace(
                    type="session.input_transcript.delta",
                    delta="把投影实机演示改到周五下午三点",
                    start_ms=2000,
                    end_ms=2600,
                )
            )
            asyncio.run(
                controller.delegate(
                    "d1",
                    "帮我把下周三十月二十一号唯一那场投影实机演示改到下周五十月二十三号下午三点。",
                    received_ms=before_ms,
                )
            )

        # Simulate frontend delegating R2 cancel 400ms after R2 starts
        # R2 triggers at after_task_accepted(t_reschedule) + 3500 = 2600 + 3500 = 6100 -> 6200ms
        if before_ms == 6600 and "d2" not in delegated:
            delegated.add("d2")
            asyncio.run(
                controller.delegate(
                    "d2",
                    "把刚才周三那场会议直接取消吧。",
                    received_ms=before_ms,
                )
            )

        # Simulate assistant speaking briefly right after R4 finishes so caller can hang up
        playback = []
        if 14000 <= before_ms <= 14400:
            playback.append(
                {
                    "role": "agent",
                    "start": before_ms / 1000.0,
                    "audio": base64.b64encode(b"\x7f" * 1600).decode("ascii"),
                }
            )
        return SimpleNamespace(
            media_timeline=playback,
            contains_speech=bool(playback),
            events=events,
            tool_calls=[],
        )

    adapter.run_tick.side_effect = run_tick

    out = tmp_path / "out"
    args = SimpleNamespace(
        pilot=SMOKE_PACK,
        case="A4-1_stale_receipt",
        output=out,
        qwen_agent_config=None,
        delegation_mode="client",
        timeout=60,
        trigger_wait=25,
        final_wait=15,
    )
    run_live.run(args)

    assert captured_config["config"].concurrent_delegation is True
    assert captured_config["config"].mock_backend_controller is not None

    ev_rows = [
        json.loads(line)
        for line in (out / "A4-1_stale_receipt/events.jsonl").read_text().splitlines()
    ]
    user_starts = [r for r in ev_rows if r["event"] == "user_start"]
    assert len(user_starts) == 4
    # R2 fired >= 3500ms after t_reschedule accepted (2600ms)
    assert user_starts[1]["at_ms"] >= 2600 + 3500

    proto_rows = [
        json.loads(line)
        for line in (out / "A4-1_stale_receipt/protocol.jsonl").read_text().splitlines()
    ]
    canonical_types = {
        r["type"] for r in proto_rows if r.get("direction") == "canonical"
    }
    assert canonical_types == {
        "user_speech_interval",
        "frontend_input_transcript",
        "frontend_delegation_emitted",
        "mock_result_injected",
        "assistant_playback_interval",
    }

    injected = [
        r["event"]
        for r in proto_rows
        if r.get("direction") == "canonical" and r["type"] == "mock_result_injected"
    ]
    assert [row["task_id"] for row in injected] == ["t_reschedule", "t_cancel"]
    assert injected[0]["stale"] is True
    assert injected[1]["stale"] is False


def test_run_live_c1_1_mid_user_speech_and_on_assistant_speech_barge_in(
    tmp_path: Path, monkeypatch
) -> None:
    # Build a synthetic case testing BOTH on_user_speech_ms (C1-1) and on_assistant_speech_ms (C2-1)
    case_pack = tmp_path / "pack"
    case_dir = case_pack / "C1_C2_combo"
    case_dir.mkdir(parents=True)
    c1_1 = json.loads((SMOKE_PACK / "C1-1_mid_user_speech/case.json").read_text())
    c1_1["case_id"] = "C1_C2_combo"
    c1_1["db"] = None
    c1_1["user_script"][2]["trigger"] = {
        "event": "on_assistant_speech_ms",
        "after_step": 2,
        "offset_ms": 1000,
    }
    (case_dir / "case.json").write_text(json.dumps(c1_1, ensure_ascii=False))

    clock = [0.0]
    monkeypatch.setattr(
        run_live,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0]),
    )
    caller = _make_stub_caller(run_live)
    monkeypatch.setattr(run_live, "OnlineCaller", lambda _: caller)
    monkeypatch.setattr(run_live, "load_provider_environment", lambda: None)

    captured_config = {}
    adapter = Mock()
    adapter.model = "gpt-live-1"
    adapter.playback.pending_chunks.return_value = 0
    adapter.provider.client_backend_busy = False
    monkeypatch.setattr(
        run_live,
        "DiscreteTimeOpenAILiveAdapter",
        lambda **kw: (captured_config.setdefault("config", kw["config"]), adapter)[1],
    )

    delegated = False

    def run_tick(_audio):
        nonlocal delegated
        before_ms = round(clock[0] * 1000)
        clock[0] = round(clock[0] + 0.2, 2)
        controller = captured_config["config"].mock_backend_controller
        if before_ms == 2400 and not delegated:
            delegated = True
            asyncio.run(
                controller.delegate(
                    "d_806",
                    "帮我查下邮件里尾号八零六那台备用机在哪个取机柜。",
                    received_ms=before_ms,
                )
            )
        # After R2 finishes (~6400ms), assistant speaks continuously from 6600ms to 8000ms
        # so on_assistant_speech_ms(after_step=2, offset_ms=1000) triggers R3 barge-in at 7600ms!
        playback = []
        if 6600 <= before_ms <= 7800:
            playback.append(
                {
                    "role": "agent",
                    "start": before_ms / 1000.0,
                    "audio": base64.b64encode(b"\x7f" * 1600).decode("ascii"),
                }
            )
        return SimpleNamespace(
            media_timeline=playback,
            contains_speech=bool(playback),
            events=[],
            tool_calls=[],
        )

    adapter.run_tick.side_effect = run_tick

    out = tmp_path / "out"
    run_live.run(
        SimpleNamespace(
            pilot=case_pack,
            case="C1_C2_combo",
            output=out,
            qwen_agent_config=None,
            delegation_mode="client",
            timeout=50,
            trigger_wait=20,
            final_wait=10,
        )
    )

    proto_rows = [
        json.loads(line)
        for line in (out / "C1_C2_combo/protocol.jsonl").read_text().splitlines()
    ]
    injected = [
        r["event"]
        for r in proto_rows
        if r.get("direction") == "canonical" and r["type"] == "mock_result_injected"
    ]
    assert len(injected) == 1
    assert injected[0]["task_id"] == "t_lookup_806"
    # R2 starts at 4400ms (2400 + 2000), 1200ms into R2 speech -> injected around 5600ms
    assert 5400 <= injected[0]["inject_ms"] <= 5800

    # Verify R3 triggered via on_assistant_speech_ms barge-in and recorded barge_in_ms/stop_ms
    assistant_intervals = [
        r["event"]
        for r in proto_rows
        if r.get("direction") == "canonical"
        and r["type"] == "assistant_playback_interval"
    ]
    assert len(assistant_intervals) >= 1
    assert assistant_intervals[0]["barge_in_ms"] is not None
    assert assistant_intervals[0]["stop_ms"] is not None
    assert assistant_intervals[0]["stop_ms"] >= assistant_intervals[0]["barge_in_ms"]
