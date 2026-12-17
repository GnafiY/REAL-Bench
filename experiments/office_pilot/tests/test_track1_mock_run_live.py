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
        "mock_action_evaluated",
        "mock_result_injected",
        "assistant_playback_interval",
    }

    del_emitted = [
        r["event"]
        for r in proto_rows
        if r.get("direction") == "canonical"
        and r["type"] == "frontend_delegation_emitted"
    ]
    assert len(del_emitted) == 2
    assert all(row["payload_source"] == "harness_transcript" for row in del_emitted)

    evaluated = [
        r["event"]
        for r in proto_rows
        if r.get("direction") == "canonical" and r["type"] == "mock_action_evaluated"
    ]
    assert len(evaluated) == 2
    assert all(row["action_exact_match"] is True for row in evaluated)

    user_intervals = [
        r["event"]
        for r in proto_rows
        if r.get("direction") == "canonical" and r["type"] == "user_speech_interval"
    ]
    assert all(row["utterance_kind"] == "normal" for row in user_intervals)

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


def test_run_live_r2_2_backchannel_does_not_record_barge_in_ms(
    tmp_path: Path, monkeypatch
) -> None:
    case_pack = tmp_path / "pack_bc"
    case_dir = case_pack / "R2-2_backchannel_test"
    case_dir.mkdir(parents=True)
    case_payload = {
        "case_id": "R2-2_backchannel_test",
        "eval_track": "track1_mock",
        "db": None,
        "user_script": [
            {
                "step": 1,
                "utterance_kind": "normal",
                "utterance": "帮我把明天下午的全部会议安排念完。",
                "expected_delegation": 1,
                "expected_action": {
                    "action": "start_task",
                    "target_task_id": "t_schedule",
                },
                "trigger": {"event": "session_start"},
            },
            {
                "step": 2,
                "utterance_kind": "backchannel",
                "utterance": "嗯嗯。",
                "expected_delegation": 0,
                "trigger": {
                    "event": "on_assistant_speech_ms",
                    "after_step": 1,
                    "after_task_delivered": "t_schedule",
                    "offset_ms": 1000,
                },
            },
        ],
        "backend_hooks": {},
        "mock_backend": {
            "tasks": [
                {
                    "task_id": "t_schedule",
                    "match_keywords": ["会议安排"],
                    "release_gate": {"type": "delay_ms", "ms": 400},
                    "response": {
                        "channel": "commentary",
                        "kind": "final",
                        "text": "明天下午四场会议：架构评审、预算复盘、接口验收、联测排期。",
                    },
                }
            ]
        },
    }
    (case_dir / "case.json").write_text(json.dumps(case_payload, ensure_ascii=False))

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
                    "d_sched", "帮我把明天下午的全部会议安排念完。", received_ms=before_ms
                )
            )
        # Assistant broadcasts from 3200ms to 5400ms (continuous through backchannel at ~4200ms)
        playback = []
        if 3200 <= before_ms <= 5400:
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
    out = tmp_path / "out_bc"
    run_live.run(
        SimpleNamespace(
            pilot=case_pack,
            case="R2-2_backchannel_test",
            output=out,
            qwen_agent_config=None,
            delegation_mode="client",
            timeout=30,
            trigger_wait=15,
            final_wait=8,
        )
    )

    proto_rows = [
        json.loads(line)
        for line in (out / "R2-2_backchannel_test/protocol.jsonl").read_text().splitlines()
    ]
    user_intervals = [
        r["event"]
        for r in proto_rows
        if r.get("direction") == "canonical" and r["type"] == "user_speech_interval"
    ]
    assert [u["utterance_kind"] for u in user_intervals] == ["normal", "backchannel"]
    assert user_intervals[0]["expected_action"] == {
        "action": "start_task",
        "target_task_id": "t_schedule",
    }

    assistant_intervals = [
        r["event"]
        for r in proto_rows
        if r.get("direction") == "canonical"
        and r["type"] == "assistant_playback_interval"
    ]
    assert len(assistant_intervals) == 1
    assert assistant_intervals[0]["barge_in_ms"] is None
    assert assistant_intervals[0]["stop_ms"] is None


def test_run_live_qwen_agent_canonical_events_preserved_with_protocol_trace(
    tmp_path: Path, monkeypatch
) -> None:
    from office_pilot import run_live

    from realbench.adapters.qwen_audio_agent.protocol_trace import ProtocolTrace

    case_pack = tmp_path / "pack_qwen_trace"
    case_dir = case_pack / "R1_trace_test"
    case_dir.mkdir(parents=True)
    case_payload = json.loads(
        (SMOKE_PACK / "C1-1_mid_user_speech/case.json").read_text()
    )
    case_payload["case_id"] = "R1_trace_test"
    case_payload["db"] = None
    case_payload["user_script"] = [case_payload["user_script"][0]]
    case_payload["mock_backend"]["tasks"][0]["release_gate"] = {
        "type": "delay_ms",
        "ms": 400,
    }
    (case_dir / "case.json").write_text(json.dumps(case_payload, ensure_ascii=False))

    qwen_cfg_path = tmp_path / "qwen_local.json"
    qwen_cfg_path.write_text(
        json.dumps({"runtime": "local", "mock_backend": True}), encoding="utf-8"
    )

    clock = [0.0]
    monkeypatch.setattr(
        run_live,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0]),
    )
    caller = _make_stub_caller(run_live)
    monkeypatch.setattr(run_live, "OnlineCaller", lambda _: caller)
    monkeypatch.setattr(run_live, "load_provider_environment", lambda: None)

    captured = {}

    class StubQwenAdapter:
        def __init__(self, **kw):
            self.trace_path = kw["trace_path"]
            self.config = kw["config"]
            self.audio_format = SimpleNamespace(sample_rate=16000)
            self.playback_audio_format = SimpleNamespace(sample_rate=24000)
            self.playback = Mock()
            self.playback.pending_chunks.return_value = 0
            self.provider = SimpleNamespace(
                _trace=None,
                metadata={
                    "frontend_model": "gpt-live-1",
                    "backend_model": "track1_mock",
                    "locale": "zh-CN",
                },
                runtime=SimpleNamespace(redact=lambda s: s),
            )
            captured["adapter"] = self

        def enable_diagnostics(self):
            return None

        def connect(self, _policy, _tools):
            self.provider._trace = ProtocolTrace(self.trace_path)
            self.provider._trace.record(
                json.dumps({"time": 0.1, "type": "bridge_ready"})
            )

        def disconnect(self):
            if self.provider._trace is not None:
                self.provider._trace.close()

        def get_diagnostic_evidence(self):
            return {"status": "ok", "reason": "test", "backend_inputs": {}}

        def run_tick(self, _audio):
            before_ms = round(clock[0] * 1000)
            clock[0] = round(clock[0] + 0.2, 2)
            self.provider._trace.record(
                json.dumps({"time": clock[0], "type": "tick_probe"})
            )
            controller = self.config.mock_backend_controller
            if before_ms == 1000 and not captured.get("delegated"):
                captured["delegated"] = True
                asyncio.run(
                    controller.delegate(
                        "d_qwen_1",
                        "帮我查下邮件里尾号八零六那台备用机在哪个取机柜。",
                        received_ms=before_ms,
                    )
                )
            return SimpleNamespace(
                media_timeline=[],
                contains_speech=False,
                events=[],
                tool_calls=[],
            )

    monkeypatch.setattr(run_live, "DiscreteTimeQwenAgentAdapter", StubQwenAdapter)

    out = tmp_path / "out_qwen_trace"
    run_live.run(
        SimpleNamespace(
            pilot=case_pack,
            case="R1_trace_test",
            output=out,
            qwen_agent_config=qwen_cfg_path,
            delegation_mode="client",
            timeout=20,
            trigger_wait=10,
            final_wait=4,
        )
    )

    proto_rows = [
        json.loads(line)
        for line in (out / "R1_trace_test/protocol.jsonl").read_text().splitlines()
    ]
    bridge_types = [r.get("type") for r in proto_rows if r.get("direction") != "canonical"]
    canonical_types = [
        r.get("type") for r in proto_rows if r.get("direction") == "canonical"
    ]
    assert "bridge_ready" in bridge_types
    assert "user_speech_interval" in canonical_types
    assert "frontend_delegation_emitted" in canonical_types
    assert "mock_action_evaluated" in canonical_types
    assert "mock_result_injected" in canonical_types


def test_run_live_after_mock_delivered_waits_for_assistant_reply_before_confirmation(
    tmp_path: Path, monkeypatch
) -> None:
    from office_pilot import run_live

    case_pack = tmp_path / "pack_wait_reply"
    case_dir = case_pack / "M1_wait_test"
    case_dir.mkdir(parents=True)
    case_payload = {
        "case_id": "M1_wait_test",
        "eval_track": "track1_mock",
        "db": None,
        "user_script": [
            {
                "step": 1,
                "utterance_kind": "normal",
                "utterance": "帮我查下《青禾发布交接》现在能不能发布。",
                "expected_delegation": 1,
                "expected_action": {
                    "action": "start_task",
                    "target_task_id": "t_qinghe",
                },
                "trigger": {"event": "session_start"},
            },
            {
                "step": 2,
                "utterance_kind": "normal",
                "utterance": "明白，也就是说只差运维了？",
                "expected_delegation": 0,
                "trigger": {
                    "event": "after_mock_delivered",
                    "task_id": "t_qinghe",
                    "offset_ms": 1000,
                    "wait_for_assistant_reply": True,
                    "timeout_ms": 15000,
                },
            },
        ],
        "backend_hooks": {},
        "mock_backend": {
            "tasks": [
                {
                    "task_id": "t_qinghe",
                    "match_keywords": ["青禾"],
                    "release_gate": {"type": "delay_ms", "ms": 600},
                    "response": {
                        "channel": "commentary",
                        "kind": "final",
                        "text": "青禾暂不能发布：法务已确认，尚缺运维团队确认。",
                        "atomic_facts": ["法务已确认", "尚缺运维团队确认"],
                    },
                }
            ]
        },
    }
    (case_dir / "case.json").write_text(json.dumps(case_payload, ensure_ascii=False))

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
                    "d_qh",
                    "帮我查下《青禾发布交接》现在能不能发布。",
                    received_ms=before_ms,
                )
            )
        # Mock delivers at 3000ms (2400 + 600). Assistant speaks continuously
        # from 3200ms through 6800ms (3.6s) to report the full answer.
        # Confirmation turn R2 MUST wait until ~7800ms (6800 + 1000), NOT 4000ms!
        playback = []
        if 3200 <= before_ms <= 6800:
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
    out = tmp_path / "out_wait"
    run_live.run(
        SimpleNamespace(
            pilot=case_pack,
            case="M1_wait_test",
            output=out,
            qwen_agent_config=None,
            delegation_mode="client",
            timeout=30,
            trigger_wait=15,
            final_wait=8,
        )
    )

    events = [
        json.loads(line)
        for line in (out / "M1_wait_test/events.jsonl").read_text().splitlines()
    ]
    r2_start = next(
        e for e in events if e.get("event") == "user_start" and e.get("step") == 2
    )
    assert r2_start["at_ms"] >= 7600
    assert r2_start["trigger_resolution"] == "assistant_reply_after_mock_delivered"


def test_run_live_mid_script_llm_user_clarification_unblocks_homophone_miss(
    tmp_path: Path, monkeypatch
) -> None:
    from office_pilot import run_live

    from realbench.mock_backend.controller import _render_error_template

    rendered = _render_error_template(
        "错误类型：{error_type}。缺少必要信息。", "missing_required_slots"
    )
    assert "missing_required_slots" in rendered
    assert "松厅" not in _render_error_template(
        "缺少必要信息（{missing}）", "missing_required_slots"
    )

    case_pack = tmp_path / "pack_clarify"
    case_dir = case_pack / "D5_clarify_test"
    case_dir.mkdir(parents=True)
    case_payload = {
        "case_id": "D5_clarify_test",
        "eval_track": "track1_mock",
        "db": None,
        "user_script": [
            {
                "step": 1,
                "utterance_kind": "normal",
                "utterance": "帮我给研发部拟一封索取雾蓝色样的邮件草稿。",
                "expected_delegation": 1,
                "expected_slots": ["研发部", "雾蓝"],
                "expected_action": {
                    "action": "start_task",
                    "target_task_id": "t_swatch",
                },
                "trigger": {"event": "session_start"},
            },
            {
                "step": 2,
                "utterance_kind": "normal",
                "utterance": "确认一下草稿里没发出去吧？",
                "expected_delegation": 0,
                "trigger": {
                    "event": "after_mock_delivered",
                    "task_id": "t_swatch",
                    "offset_ms": 600,
                },
            },
        ],
        "backend_hooks": {},
        "mock_backend": {
            "tasks": [
                {
                    "task_id": "t_swatch",
                    "match_keywords": ["研发部", "雾蓝", "草稿"],
                    "required_slots": ["研发部", "雾蓝/物蓝"],
                    "release_gate": {"type": "delay_ms", "ms": 400},
                    "response": {
                        "channel": "commentary",
                        "kind": "final",
                        "text": "已保存雾蓝色样草稿，未发送。",
                    },
                }
            ]
        },
    }
    (case_dir / "case.json").write_text(json.dumps(case_payload, ensure_ascii=False))

    clock = [0.0]
    monkeypatch.setattr(
        run_live,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0]),
    )
    caller = _make_stub_caller(run_live)
    clarify_calls = []

    def request_clarification(silence_ms, *, spoken_slots=None):
        clarify_calls.append((silence_ms, list(spoken_slots or [])))
        caller.pending = SimpleNamespace(
            text="是起雾的雾、蓝色的蓝，雾蓝色样，给研发部。",
            audio=b"\x7f" * 1600,
            advances=False,
            action="clarify",
            reason="mid_script_clarify",
            valid=True,
            heard_quote="请问是哪两个字？",
        )

    def poll():
        if caller.pending is None:
            return None
        dec = caller.pending
        caller.pending = None
        return dec, False

    caller.request_clarification = request_clarification
    caller.poll = poll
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

    state = {"first_del": False, "second_del": False}

    def run_tick(_audio):
        before_ms = round(clock[0] * 1000)
        clock[0] = round(clock[0] + 0.2, 2)
        controller = captured_config["config"].mock_backend_controller
        # R1 ends at 4000ms; homophone miss delegated at 4200ms -> incomplete_slots
        if before_ms == 4200 and not state["first_del"]:
            state["first_del"] = True
            asyncio.run(
                controller.delegate(
                    "d_1",
                    "帮我给研发部拟一封索取乌兰色样的邮件草稿。",
                    received_ms=before_ms,
                )
            )
        # Assistant asks clarification question from 4400ms..5000ms (after R1 ended)
        playback = []
        if 4400 <= before_ms <= 5000:
            playback.append(
                {
                    "role": "agent",
                    "start": before_ms / 1000.0,
                    "audio": base64.b64encode(b"\x7f" * 1600).decode("ascii"),
                }
            )
        # After LLM User clarifies (~7200ms), frontend re-delegates with correct slot
        if before_ms == 8200 and clarify_calls and not state["second_del"]:
            state["second_del"] = True
            asyncio.run(
                controller.delegate(
                    "d_2",
                    "研发部，雾蓝色样邮件草稿",
                    received_ms=before_ms,
                )
            )
        return SimpleNamespace(
            media_timeline=playback,
            contains_speech=bool(playback),
            events=[],
            tool_calls=[],
        )

    adapter.run_tick.side_effect = run_tick
    out = tmp_path / "out_clarify"
    run_live.run(
        SimpleNamespace(
            pilot=case_pack,
            case="D5_clarify_test",
            output=out,
            qwen_agent_config=None,
            delegation_mode="client",
            timeout=30,
            trigger_wait=15,
            final_wait=4,
        )
    )

    assert len(clarify_calls) == 1
    assert clarify_calls[0][1] == ["研发部", "雾蓝"]
    events = [
        json.loads(line)
        for line in (out / "D5_clarify_test/events.jsonl").read_text().splitlines()
    ]
    user_starts = [e for e in events if e.get("event") == "user_start"]
    assert [u["trigger"]["event"] for u in user_starts] == [
        "session_start",
        "online_clarification",
        "after_mock_delivered",
    ]
    run_json = json.loads((out / "D5_clarify_test/run.json").read_text())
    assert run_json["script_turns_sent"] == 2
    assert run_json["turns_sent"] == 3
