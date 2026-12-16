"""Subprocess integration tests for acp_mock_bridge.mjs against Track1MockServer."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest

from realbench.mock_backend import (
    DelayMsGate,
    MockBackendConfig,
    MockResponse,
    MockTaskSpec,
    ProgressUpdate,
    Track1MockController,
    Track1MockServer,
)

BRIDGE_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "src/realbench/adapters/qwen_audio_agent/mock_bridge/acp_mock_bridge.mjs"
)


@pytest.mark.skipif(shutil.which("node") is None, reason="node binary is required")
@pytest.mark.parametrize("transport", ["http", "unix"])
def test_acp_mock_bridge_lifecycle_release_and_cancel(
    tmp_path: Path, transport: str
) -> None:
    config = MockBackendConfig(
        tasks=[
            MockTaskSpec(
                task_id="t_lookup",
                match_keywords=["806", "备用机"],
                release_gate=DelayMsGate(ms=2000),
                progress_updates=[
                    ProgressUpdate(
                        at_ms=800,
                        channel="thinking",
                        text="正在查询806备用机取机柜。",
                    )
                ],
                response=MockResponse(
                    channel="commentary",
                    text="备用机尾号806：领取柜A12。",
                    atomic_facts=["806", "A12"],
                ),
            ),
            MockTaskSpec(
                task_id="t_slow",
                match_keywords=["慢任务"],
                release_gate=DelayMsGate(ms=10000),
                response=MockResponse(text="不应该被释放。"),
            ),
        ]
    )
    controller = Track1MockController(config)
    socket_path = tmp_path / "track1_mock.sock" if transport == "unix" else None
    server = Track1MockServer(controller, unix_socket=socket_path)

    async def run() -> None:
        await server.start()
        env = dict(os.environ)
        env.pop("REALBENCH_MOCK_BACKEND_URL", None)
        env.pop("REALBENCH_MOCK_BACKEND_SOCKET", None)
        if transport == "unix":
            assert socket_path is not None
            env["REALBENCH_MOCK_BACKEND_SOCKET"] = str(socket_path)
        else:
            env["REALBENCH_MOCK_BACKEND_URL"] = server.url

        proc = await asyncio.create_subprocess_exec(
            "node",
            str(BRIDGE_SCRIPT),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None

        async def send_rpc(msg: dict) -> None:
            proc.stdin.write(
                (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
            )
            await proc.stdin.drain()

        async def read_rpc() -> dict:
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=5.0)
            assert line, "ACP mock bridge exited unexpectedly"
            return json.loads(line.decode("utf-8"))

        try:
            # 1. initialize
            await send_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 1},
                }
            )
            init_resp = await read_rpc()
            assert init_resp["id"] == 1
            assert init_resp["result"]["agentInfo"]["name"] == "track1-mock-backend"

            # 2. session/new
            await send_rpc(
                {"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {}}
            )
            sess_resp = await read_rpc()
            assert sess_resp["id"] == 2
            session_id = sess_resp["result"]["sessionId"]

            # 3. session/prompt -> ack -> progress update -> final release -> end_turn
            await send_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": session_id,
                        "delegationId": "acp_del_1",
                        "receivedMs": 1000,
                        "prompt": [
                            {"type": "text", "text": "查一下806备用机在哪个柜子"}
                        ],
                    },
                }
            )
            ack_diag = await read_rpc()
            assert ack_diag["method"] == "realbench/diagnostic"
            assert ack_diag["params"]["type"] == "mock_delegation_accepted"
            assert ack_diag["params"]["task_id"] == "t_lookup"

            # Release progress update at 1800ms
            controller.tick(clock_ms=1800)
            prog_update = await read_rpc()
            assert prog_update["method"] == "session/update"
            assert (
                prog_update["params"]["update"]["sessionUpdate"]
                == "agent_thought_chunk"
            )
            assert "正在查询806" in prog_update["params"]["update"]["content"]["text"]
            prog_diag = await read_rpc()
            assert prog_diag["params"]["type"] == "mock_result_injected"

            # Release final delivery at 3000ms
            controller.tick(clock_ms=3000)
            final_update = await read_rpc()
            assert final_update["method"] == "session/update"
            assert (
                final_update["params"]["update"]["sessionUpdate"]
                == "agent_message_chunk"
            )
            assert "A12" in final_update["params"]["update"]["content"]["text"]
            final_diag = await read_rpc()
            assert final_diag["params"]["type"] == "mock_result_injected"

            prompt_resp = await read_rpc()
            assert prompt_resp["id"] == 3
            assert prompt_resp["result"]["stopReason"] == "end_turn"

            # 4. session/prompt + session/cancel before release
            await send_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": session_id,
                        "delegationId": "acp_del_2",
                        "receivedMs": 4000,
                        "prompt": [{"type": "text", "text": "执行一个慢任务"}],
                    },
                }
            )
            slow_ack = await read_rpc()
            assert slow_ack["params"]["task_id"] == "t_slow"

            await send_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/cancel",
                    "params": {"sessionId": session_id, "receivedMs": 4500},
                }
            )

            # Collect responses for id=4 (prompt cancelled) and id=5 (cancel ack)
            responses: dict[int, dict] = {}
            while len(responses) < 2:
                msg = await read_rpc()
                if "id" in msg:
                    responses[msg["id"]] = msg
            assert responses[4]["result"]["stopReason"] == "cancelled"
            assert responses[5]["result"]["cancelled"] is True
            assert controller.task_table.get("t_slow").status == "CANCELLED"
            assert controller.tick(clock_ms=20000) == []
        finally:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                proc.kill()
                await proc.wait()
            await server.stop()

    asyncio.run(run())
