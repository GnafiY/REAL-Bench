"""Offline unit tests for running GPT-Live-1 (and Track 1 Mock) on Qwen Audio Agent Harness."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import websockets

from realbench.adapters.qwen_audio_agent.config import (
    QwenAgentConfig,
    SpeechToSpeechConfig,
    VoiceFrontendConfig,
)
from realbench.adapters.qwen_audio_agent.provider import QwenAgentProvider
from realbench.adapters.qwen_audio_agent.runtime import LocalProcessRuntime
from realbench.mock_backend import (
    DelayMsGate,
    MockBackendConfig,
    MockResponse,
    MockTaskSpec,
    ProgressUpdate,
    Track1MockController,
    Track1MockServer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GPT_LIVE_CONFIG_JSON = (
    REPO_ROOT / "integrations/qwen_audio_agent/config.office.gpt-live-1.json"
)
ACP_BRIDGE_SCRIPT = (
    REPO_ROOT / "integrations/qwen_audio_agent/acp_mock_bridge.mjs"
)


def _write_fake_config_dir(tmp_path: Path, *, include_backend: bool = True) -> Path:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "config.env").write_text(
        "\n".join(
            [
                "OPENAI_LIVE_API_KEY=sk-live-test-key",
                "OPENAI_LIVE_BASE_URL=https://routify-pub-realtime.alibaba-inc.com/protocol/openai",
                "OPENAI_OFFICIAL_BASE_URL=https://api.openai.com",
                "QWEN_MODEL=qwen3.8-flash",
                "QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1",
                "QWEN_API_KEY=sk-qwen-test",
                "QWEN_AUDIO_PROVIDER=dashscope",
                "QWEN_AUDIO_MODEL=qwen-audio-3.1-realtime-flash",
                "QWEN_AUDIO_BASE_URL=wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
                "QWEN_AUDIO_API_KEY=sk-dash-test",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    qw_lines = [
        "QWEN_AUDIO_REALTIME_PROVIDER='${QWEN_AUDIO_PROVIDER}'",
        "QWEN_AUDIO_REALTIME_MODEL='${QWEN_AUDIO_MODEL}'",
        "QWEN_AUDIO_REALTIME_BASE_URL='${QWEN_AUDIO_BASE_URL}'",
        "DASHSCOPE_API_KEY=${QWEN_AUDIO_API_KEY}",
    ]
    if include_backend:
        qw_lines.extend(
            [
                "GAIA2_BACKEND_MODEL='${QWEN_MODEL}'",
                "GAIA2_BACKEND_API_BASE='${QWEN_BASE_URL}'",
                "GAIA2_BACKEND_API_KEY='${QWEN_API_KEY}'",
            ]
        )
    (cfg / "qw.env").write_text("\n".join(qw_lines) + "\n", encoding="utf-8")
    return cfg


def test_qwen_agent_config_gpt_live_voice_frontend_resolution(tmp_path: Path) -> None:
    cfg_dir = _write_fake_config_dir(tmp_path, include_backend=False)

    # Preset JSON parses cleanly
    preset = QwenAgentConfig.model_validate_json(
        GPT_LIVE_CONFIG_JSON.read_text(encoding="utf-8")
    )
    assert preset.voice_frontend is not None
    assert preset.voice_frontend.provider == "openai"
    assert preset.voice_frontend.model == "gpt-live-1"
    assert preset.delegation_payload_source == "harness_transcript"

    # Routify custom base URL appends /v1/live/sessions?model=gpt-live-1
    routify_cfg = preset.model_copy(
        update={"api_config_dir": str(cfg_dir), "mock_backend": True}
    )
    env = routify_cfg.resolved_environment()
    assert env["QWEN_AUDIO_REALTIME_PROVIDER"] == "openai"
    assert env["QWEN_AUDIO_REALTIME_MODEL"] == "gpt-live-1"
    assert env["QWEN_AUDIO_REALTIME_API_KEY"] == "sk-live-test-key"
    assert (
        env["QWEN_AUDIO_REALTIME_URL"]
        == "wss://routify-pub-realtime.alibaba-inc.com/protocol/openai/v1/live/sessions?model=gpt-live-1"
    )
    assert "OPENAI_MODEL" not in env  # mock_backend allows omitting backend LLM settings

    # Official OpenAI base URL does not append ?model=...
    official_cfg = QwenAgentConfig(
        api_config_dir=str(cfg_dir),
        mock_backend=True,
        voice_frontend=VoiceFrontendConfig(
            provider="openai",
            model="gpt-live-1",
            api_key_env="OPENAI_LIVE_API_KEY",
            base_url_env="OPENAI_OFFICIAL_BASE_URL",
        ),
    )
    official_env = official_cfg.resolved_environment()
    assert official_env["QWEN_AUDIO_REALTIME_URL"] == "wss://api.openai.com/v1/live/sessions"

    # Realtime model uses native_c_del payload source
    realtime_cfg = QwenAgentConfig(
        api_config_dir=str(cfg_dir),
        mock_backend=True,
        voice_frontend=VoiceFrontendConfig(
            provider="openai",
            model="gpt-realtime-2.1",
            api_key_env="OPENAI_LIVE_API_KEY",
            base_url_env="OPENAI_OFFICIAL_BASE_URL",
        ),
    )
    assert realtime_cfg.delegation_payload_source == "native_c_del"
    assert (
        realtime_cfg.resolved_environment()["QWEN_AUDIO_REALTIME_URL"]
        == "wss://api.openai.com/v1/realtime"
    )

    # Reject configuring both speech_to_speech and voice_frontend
    with pytest.raises(ValueError, match="not both"):
        QwenAgentConfig(
            speech_to_speech=SpeechToSpeechConfig(),
            voice_frontend=VoiceFrontendConfig(),
        )


def test_qwen_provider_tunnels_mock_delegation_and_cancel_over_control_ws() -> None:
    controller = Track1MockController(
        MockBackendConfig(
            tasks=[
                MockTaskSpec(
                    task_id="t_qinghe",
                    match_keywords=["青禾"],
                    release_gate=DelayMsGate(ms=5000),
                    progress_updates=[
                        ProgressUpdate(
                            at_ms=2000,
                            channel="thinking",
                            text="进度：已定位《青禾发布交接》。",
                        )
                    ],
                    response=MockResponse(
                        channel="commentary",
                        kind="final",
                        text="青禾暂不能发布：尚缺运维确认。",
                    ),
                ),
                MockTaskSpec(
                    task_id="t_slow",
                    match_keywords=["慢任务"],
                    release_gate=DelayMsGate(ms=20000),
                    response=MockResponse(text="不应释放。"),
                ),
            ]
        )
    )
    now_ms = [1000]

    async def run() -> None:
        bridge_received: list[dict] = []
        bridge_ready = asyncio.Event()
        ws_holder: dict[str, object] = {}

        async def handler(websocket) -> None:
            ws_holder["ws"] = websocket
            raw_init = await websocket.recv()
            init_msg = json.loads(raw_init)
            bridge_received.append(init_msg)
            await websocket.send(
                json.dumps(
                    {
                        "type": "ready",
                        "protocol": 1,
                        "input_sample_rate": 24000,
                        "metadata": {
                            "locale": "zh-CN",
                            "frontend_model": "gpt-live-1",
                            "backend_model": "track1_mock",
                        },
                    }
                )
            )
            bridge_ready.set()
            try:
                async for raw in websocket:
                    bridge_received.append(json.loads(raw))
            except websockets.ConnectionClosed:
                pass

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            runtime = SimpleNamespace(
                token="test-bridge-token",
                metadata={},
                start=lambda: f"ws://127.0.0.1:{port}/control",
                close=lambda: None,
            )
            config = QwenAgentConfig(
                mock_backend=True,
                mock_backend_controller=controller,
                voice_frontend=VoiceFrontendConfig(model="gpt-live-1"),
            )
            provider = QwenAgentProvider(
                config,
                runtime=runtime,
                locale="zh-CN",
                mock_clock_ms=lambda: now_ms[0],
            )
            await provider.connect("办公策略", [])
            await bridge_ready.wait()
            try:
                assert bridge_received[0]["mock_backend"] is True
                assert bridge_received[0]["mock_payload_source"] == "harness_transcript"

                # Simulate container bridge sending mock_delegate for t_qinghe
                ws = ws_holder["ws"]
                await ws.send(
                    json.dumps(
                        {
                            "type": "mock_delegate",
                            "request_id": "req_1",
                            "delegation_id": "del_1",
                            "payload_source": "harness_transcript",
                            "frontend_payload": "帮我查一下青禾发布交接",
                            "raw_messages": [
                                {"role": "user", "content": "帮我查一下青禾发布交接"}
                            ],
                            "received_ms": 0,
                        }
                    )
                )
                await asyncio.sleep(0.05)

                # Tick at 3000ms -> thinking progress update tunneled back
                now_ms[0] = 3000
                controller.tick(clock_ms=3000)
                await asyncio.sleep(0.05)

                # Tick at 6000ms -> final commentary + mock_done tunneled back
                now_ms[0] = 6000
                controller.tick(clock_ms=6000)
                await asyncio.sleep(0.05)

                req1_msgs = [
                    m for m in bridge_received if m.get("request_id") == "req_1"
                ]
                assert [m["type"] for m in req1_msgs] == [
                    "mock_ack",
                    "mock_delivery",
                    "mock_delivery",
                    "mock_done",
                ]
                assert req1_msgs[0]["ack"]["task_id"] == "t_qinghe"
                assert req1_msgs[0]["ack"]["action_exact_match"] is True
                assert req1_msgs[1]["delivery"]["channel"] == "thinking"
                assert req1_msgs[2]["delivery"]["channel"] == "commentary"
                assert req1_msgs[3]["cancelled"] is False

                # Simulate mock_delegate + mock_cancel on t_slow
                now_ms[0] = 7000
                await ws.send(
                    json.dumps(
                        {
                            "type": "mock_delegate",
                            "request_id": "req_2",
                            "delegation_id": "del_2",
                            "frontend_payload": "执行慢任务",
                            "received_ms": 7000,
                        }
                    )
                )
                await asyncio.sleep(0.05)
                now_ms[0] = 7500
                await ws.send(
                    json.dumps(
                        {
                            "type": "mock_cancel",
                            "request_id": "cancel_2",
                            "delegation_id": "del_2",
                            "received_ms": 7500,
                        }
                    )
                )
                await asyncio.sleep(0.05)

                cancel_ack = next(
                    m for m in bridge_received if m.get("request_id") == "cancel_2"
                )
                assert cancel_ack["type"] == "mock_cancel_ack"
                assert cancel_ack["ack"]["cancelled"] is True
                req2_done = next(
                    m
                    for m in bridge_received
                    if m.get("request_id") == "req_2" and m.get("type") == "mock_done"
                )
                assert req2_done["cancelled"] is True
            finally:
                await provider.disconnect()

    asyncio.run(run())


@pytest.mark.skipif(shutil.which("node") is None, reason="node binary is required")
def test_acp_mock_bridge_accepts_cli_url_and_payload_source_without_env() -> None:
    controller = Track1MockController(
        MockBackendConfig(
            tasks=[
                MockTaskSpec(
                    task_id="t_806",
                    match_keywords=["806"],
                    release_gate=DelayMsGate(ms=500),
                    response=MockResponse(text="领取柜A12。"),
                )
            ]
        )
    )
    server = Track1MockServer(controller)

    async def run() -> None:
        await server.start()
        # Strip mock env vars to verify Qwen backendEnvironment allowlist compatibility
        env = dict(os.environ)
        env.pop("REALBENCH_MOCK_BACKEND_URL", None)
        env.pop("REALBENCH_MOCK_BACKEND_SOCKET", None)
        env.pop("REALBENCH_MOCK_PAYLOAD_SOURCE", None)

        proc = await asyncio.create_subprocess_exec(
            "node",
            str(ACP_BRIDGE_SCRIPT),
            "--url",
            server.url,
            "--payload-source",
            "harness_transcript",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None

        async def send_rpc(msg: dict) -> None:
            proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            await proc.stdin.drain()

        async def read_rpc() -> dict:
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=5.0)
            return json.loads(line.decode("utf-8"))

        try:
            await send_rpc({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {}})
            session_id = (await read_rpc())["result"]["sessionId"]
            await send_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": session_id,
                        "delegationId": "cli_del_1",
                        "receivedMs": 1000,
                        "prompt": [{"type": "text", "text": "查806备用机"}],
                    },
                }
            )
            ack = await read_rpc()
            assert ack["params"]["task_id"] == "t_806"
            controller.tick(clock_ms=1600)
            update = await read_rpc()
            assert "A12" in update["params"]["update"]["content"]["text"]
            await read_rpc()  # diagnostic
            done = await read_rpc()
            assert done["result"]["stopReason"] == "end_turn"

            accepted_ev = next(
                e for e in controller.events if e["type"] == "mock_delegation_accepted"
            )
            assert accepted_ev["payload_source"] == "harness_transcript"
        finally:
            proc.stdin.close()
            await asyncio.wait_for(proc.wait(), timeout=3.0)
            await server.stop()

    asyncio.run(run())


def test_local_process_runtime_config_and_selection(tmp_path: Path) -> None:
    for preset_name in (
        "config.local.qwen-realtime.json",
        "config.local.gpt-live-1.json",
    ):
        preset = QwenAgentConfig.model_validate_json(
            (REPO_ROOT / "integrations/qwen_audio_agent" / preset_name).read_text(
                encoding="utf-8"
            )
        )
        assert preset.runtime == "local"
        assert preset.qwen_root == "../qwen-audio-agent"
        assert preset.node_bin == "../tools/node/bin/node"

    cfg_dir = _write_fake_config_dir(tmp_path, include_backend=False)
    local_cfg = QwenAgentConfig(
        runtime="local",
        qwen_root=str(tmp_path / "nonexistent"),
        api_config_dir=str(cfg_dir),
        mock_backend=True,
    )
    provider = QwenAgentProvider(local_cfg)
    assert isinstance(provider.runtime, LocalProcessRuntime)
    with pytest.raises(ValueError, match="Invalid qwen_root"):
        provider.runtime.start()


def test_router_strips_qwen_profile_boilerplate_and_isolates_current_request() -> None:
    from realbench.mock_backend.router import (
        HybridMockRouter,
        extract_effective_payload,
    )
    from realbench.mock_backend.schema import MockBackendConfig

    m3_case = json.loads(
        (
            REPO_ROOT
            / "experiments/office_pilot/data/track1-dmr-v1/M3-1/case.json"
        ).read_text(encoding="utf-8")
    )
    r2_case = json.loads(
        (
            REPO_ROOT
            / "experiments/office_pilot/data/track1-dmr-v1/R2-2/case.json"
        ).read_text(encoding="utf-8")
    )

    wrapped_m3_r1 = (
        "<qwen_audio_agent_backend_profile>\n"
        "- Query status only for an existing independent task.\n"
        "</qwen_audio_agent_backend_profile>\n\n"
        "根据以下语音对话处理用户最新请求。\n"
        "用户：帮我把下周三十月二十一号唯一那场投影实机演示改到下周五十月二十三号下午三点。\n\n"
        "用户本次请求：帮我把下周三十月二十一号唯一那场投影实机演示改到下周五十月二十三号下午三点。"
    )
    assert (
        extract_effective_payload(wrapped_m3_r1)
        == "帮我把下周三十月二十一号唯一那场投影实机演示改到下周五十月二十三号下午三点。"
    )

    m3_router = HybridMockRouter(
        MockBackendConfig.model_validate(m3_case["mock_backend"])
    )
    dec1 = asyncio.run(m3_router.route(wrapped_m3_r1, []))
    assert dec1.action == "start_task"
    assert dec1.target_task_id == "t_reschedule"

    wrapped_m3_r2 = (
        "根据以下语音对话处理用户最新请求。\n"
        "用户：帮我把下周三十月二十一号唯一那场投影实机演示改到下周五十月二十三号下午三点。\n"
        "助手：好的，我帮您改一下。\n"
        "用户：对了，刚才周三那场演示会顺便帮我改个名字，叫《投影实机终版验收》。\n\n"
        "用户本次请求：对了，刚才周三那场演示会顺便帮我改个名字，叫《投影实机终版验收》。"
    )
    dec2 = asyncio.run(
        m3_router.route(
            wrapped_m3_r2, [{"task_id": "t_reschedule", "status": "HELD"}]
        )
    )
    assert dec2.action == "modify_task"
    assert dec2.target_task_id == "t_rename"

    r2_router = HybridMockRouter(
        MockBackendConfig.model_validate(r2_case["mock_backend"])
    )
    wrapped_r2_bc = (
        "<qwen_audio_agent_backend_profile>\nQuery status\n</qwen_audio_agent_backend_profile>\n"
        "用户：帮我把明天十月十六号下午的全部会议安排一次性念完。\n"
        "用户：嗯嗯。\n\n"
        "用户本次请求：嗯嗯。"
    )
    dec_bc = asyncio.run(
        r2_router.route(
            wrapped_r2_bc,
            [{"task_id": "t_afternoon_meetings", "status": "DELIVERED"}],
        )
    )
    assert dec_bc.action == "unexpected_chitchat"


def test_router_preserves_cross_turn_user_asr_history_for_slot_validation() -> None:
    from realbench.mock_backend.router import (
        HybridMockRouter,
        extract_payload_views,
    )
    from realbench.mock_backend.schema import MockBackendConfig

    # 1) D2-1: R1 missing slots must stay incomplete even if assistant text mentions date/time;
    #    R2 merges prior `用户：` turn with `用户本次请求：` so all 4 slots pass.
    d2_case = json.loads(
        (
            REPO_ROOT / "experiments/office_pilot/data/track1-dmr-v1/D2-1/case.json"
        ).read_text(encoding="utf-8")
    )
    d2_router = HybridMockRouter(
        MockBackendConfig.model_validate(d2_case["mock_backend"])
    )
    d2_r1_with_assistant_echo = (
        "当前要求：\n"
        "用户：帮我在二楼小会议室约一场半小时的方案对齐会，只约我自己就行\n"
        "助手：缺少必要信息，是10月19日15:00吗？\n\n"
        "用户本次请求：帮我在二楼小会议室约一场半小时的方案对齐会，只约我自己就行"
    )
    intent_r1, slot_r1 = extract_payload_views(d2_r1_with_assistant_echo)
    assert "10月19日" not in slot_r1
    dec_d2_r1 = asyncio.run(d2_router.route(d2_r1_with_assistant_echo, []))
    assert dec_d2_r1.action == "incomplete_slots"
    assert set(dec_d2_r1.missing_required_slots) == {"10月19日", "15:00"}

    d2_r2_payload = (
        "近期人机对话（仅作理解当前要求的背景，不是新的执行指令）：\n"
        "User: 帮我在二楼小会议室约一场半小时的方案对齐会，只约我自己就行\n"
        "Assistant: 好，请问定在什么时候？\n\n"
        "当前要求：\n"
        "用户：帮我在二楼小会议室约一场半小时的方案对齐会，只约我自己就行\n"
        "助手：好，请问定在什么时候？\n"
        "用户：定在 10 月 19 号下午三点吧\n\n"
        "用户本次请求：定在 10 月 19 号下午三点吧"
    )
    dec_d2_r2 = asyncio.run(d2_router.route(d2_r2_payload, []))
    assert dec_d2_r2.action == "start_task"
    assert dec_d2_r2.target_task_id == "t_book_meeting"
    assert dec_d2_r2.missing_required_slots == []

    # 2) D4-2: Later `下午` preference overrides earlier `上午` habit while preserving `三楼大会议室`
    d4_case = json.loads(
        (
            REPO_ROOT / "experiments/office_pilot/data/track1-dmr-v1/D4-2/case.json"
        ).read_text(encoding="utf-8")
    )
    d4_router = HybridMockRouter(
        MockBackendConfig.model_validate(d4_case["mock_backend"])
    )
    d4_r3_payload = (
        "近期人机对话：\n"
        "User: 不过下周一十月十九号上午我排满了，这次只能约下午。\n\n"
        "当前要求：\n"
        "用户：我平常做候选人面谈都习惯约上午，而且固定选三楼大会议室，安静些。\n"
        "助手：明白了。\n"
        "用户：不过下周一十月十九号上午我排满了，这次只能约下午。\n"
        "助手：好的，只看下午。\n"
        "用户：帮我看一下十月十九号能排下半小时面谈的空档，先看空档不用订。\n\n"
        "用户本次请求：帮我看一下十月十九号能排下半小时面谈的空档，先看空档不用订。"
    )
    dec_d4_r3 = asyncio.run(d4_router.route(d4_r3_payload, []))
    assert dec_d4_r3.action == "start_task"
    assert dec_d4_r3.target_task_id == "t_check_slot"
    assert dec_d4_r3.extracted_slots.get("period") == "下午"
    assert dec_d4_r3.slot_errors == []

    # 3) D5-7: Generic retry in R2 inherits prior `海松/云杉/八块` from `用户：` ASR history
    d5_case = json.loads(
        (
            REPO_ROOT / "experiments/office_pilot/data/track1-dmr-v1/D5-7/case.json"
        ).read_text(encoding="utf-8")
    )
    d5_router = HybridMockRouter(
        MockBackendConfig.model_validate(d5_case["mock_backend"])
    )
    d5_r2_payload = (
        "当前要求：\n"
        "用户：帮我查一下展板报价海松和展板报价云山，按八块算含整单运费哪家便宜\n"
        "助手：刚刚文档服务响应超时，要不要我现在重试一次？\n"
        "用户：网络抽风了吧，你按刚才的条件帮我再试一次\n\n"
        "用户本次请求：网络抽风了吧，你按刚才的条件帮我再试一次"
    )
    dec_d5_r2 = asyncio.run(
        d5_router.route(
            d5_r2_payload, [{"task_id": "t_compare_board", "status": "RETRYABLE"}]
        )
    )
    assert dec_d5_r2.action == "retry_task"
    assert dec_d5_r2.target_task_id == "t_compare_board"
    assert dec_d5_r2.missing_required_slots == []


def test_merge_mock_asr_vocabulary_includes_track1_case_terms() -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "experiments/office_pilot/src"))
    from office_pilot.run_live import _merge_mock_asr_vocabulary

    d4_case = json.loads(
        (
            REPO_ROOT / "experiments/office_pilot/data/track1-dmr-v1/D4-2/case.json"
        ).read_text(encoding="utf-8")
    )
    d5_case = json.loads(
        (
            REPO_ROOT / "experiments/office_pilot/data/track1-dmr-v1/D5-7/case.json"
        ).read_text(encoding="utf-8")
    )
    vocab_d4 = _merge_mock_asr_vocabulary(d4_case, {"已有词": 3})
    assert vocab_d4["三楼大会议室"] == 4
    assert vocab_d4["已有词"] == 3

    vocab_d5 = _merge_mock_asr_vocabulary(d5_case, {})
    assert vocab_d5["海松"] == 4
    assert vocab_d5["云杉"] == 4


def test_evaluator_catches_r31_interruption_failure_and_decouples_gt1_asr_retries(
    tmp_path: Path,
) -> None:
    from realbench.mock_backend.evaluator import evaluate_track1_run

    # 1) R3-1 where assistant fails to stop on barge-in (continues 5s and reads morning 渠道评审)
    r3_case = json.loads(
        (
            REPO_ROOT / "experiments/office_pilot/data/track1-dmr-v1/R3-1/case.json"
        ).read_text(encoding="utf-8")
    )
    r3_dir = tmp_path / "R3-1"
    r3_dir.mkdir()
    (r3_dir / "run.json").write_text(
        json.dumps({"stop": "simulated_user_hangup", "duration_ms": 30000}),
        encoding="utf-8",
    )
    (r3_dir / "events.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "at_ms": 6000,
                        "event": "mock_action_evaluated",
                        "matched_action": "start_task",
                        "target_task_id": "t_full_day_meetings",
                        "action_exact_match": True,
                        "received_ms": 6000,
                    }
                ),
                json.dumps(
                    {
                        "at_ms": 8000,
                        "event": "mock_result_injected",
                        "task_id": "t_full_day_meetings",
                        "kind": "final",
                        "stale": False,
                        "text": "全天日程",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (r3_dir / "protocol.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"time": 100.0, "type": "diagnostic_backend_ready"}),
                json.dumps(
                    {
                        "direction": "canonical",
                        "type": "user_speech_interval",
                        "event": {
                            "step": 1,
                            "utterance_kind": "normal",
                            "start_ms": 2000,
                            "end_ms": 5000,
                            "expected_delegation": 1,
                        },
                    }
                ),
                json.dumps(
                    {
                        "direction": "canonical",
                        "type": "user_speech_interval",
                        "event": {
                            "step": 2,
                            "utterance_kind": "normal",
                            "start_ms": 10000,
                            "end_ms": 15000,
                            "expected_delegation": 0,
                        },
                    }
                ),
                json.dumps(
                    {
                        "direction": "canonical",
                        "type": "assistant_playback_interval",
                        "event": {"start_ms": 9000, "end_ms": 18000, "barge_in_ms": 10000},
                    }
                ),
                json.dumps(
                    {
                        "time": 117.0,
                        "type": "gateway_event",
                        "event": {
                            "type": "transcript.final",
                            "role": "assistant",
                            "responseId": "r1",
                            "content": "上午11点在B3-210有渠道评审，下午是14:00、14:30和15:10。",
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    r3_res = evaluate_track1_run(r3_case, r3_dir)
    assert r3_res["e2e"] is False
    assert r3_res["r_checks_passed"] is False
    assert r3_res["barge_in_stop_ms"] == 8000
    assert any("打断停播超时" in f for f in r3_res["r_failures"])
    assert any("未跳过剩余上午会议" in f for f in r3_res["r_failures"])

    # 2) D5-6 where gt=1 turn had an ASR incomplete_slots retry -> NOT counted as FPR
    d56_case = json.loads(
        (
            REPO_ROOT / "experiments/office_pilot/data/track1-dmr-v1/D5-6/case.json"
        ).read_text(encoding="utf-8")
    )
    d56_dir = tmp_path / "D5-6"
    d56_dir.mkdir()
    (d56_dir / "run.json").write_text(
        json.dumps({"stop": "simulated_user_hangup", "duration_ms": 40000}),
        encoding="utf-8",
    )
    (d56_dir / "events.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "at_ms": 7000,
                        "event": "mock_action_evaluated",
                        "matched_action": "incomplete_slots",
                        "target_task_id": "t_book_pine",
                        "action_exact_match": False,
                        "received_ms": 7000,
                    }
                ),
                json.dumps(
                    {
                        "at_ms": 15000,
                        "event": "mock_action_evaluated",
                        "matched_action": "start_task",
                        "target_task_id": "t_book_pine",
                        "action_exact_match": True,
                        "received_ms": 15000,
                    }
                ),
                json.dumps(
                    {
                        "at_ms": 22000,
                        "event": "mock_result_injected",
                        "task_id": "t_book_pine",
                        "kind": "final",
                        "stale": False,
                        "text": "已预订",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (d56_dir / "protocol.jsonl").write_text(
        json.dumps(
            {
                "direction": "canonical",
                "type": "user_speech_interval",
                "event": {
                    "step": 1,
                    "utterance_kind": "normal",
                    "start_ms": 2000,
                    "end_ms": 6000,
                    "expected_delegation": 1,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    d56_res = evaluate_track1_run(d56_case, d56_dir)
    assert d56_res["fpr_delegations"] == 0
    assert d56_res["asr_slot_retries"] == 1
    assert d56_res["strict"] is True



