"""Offline tests for LiveClientDelegation concurrency and thinking channel."""

from __future__ import annotations

import asyncio

from realbench.adapters.openai.live_client import (
    LiveClientDelegation,
    MockBackendExecutor,
)
from realbench.adapters.openai.live_provider import OpenAILiveProvider
from realbench.data_model.live_config import LiveConfig
from realbench.mock_backend import (
    DelayMsGate,
    MockBackendConfig,
    MockResponse,
    MockTaskSpec,
    ProgressUpdate,
    Track1MockController,
)


def test_live_client_concurrent_nonblocking_task_b_returns_before_task_a() -> None:
    """Task A hangs for 6.5 s while Task B enters at 2.0 s and completes first."""
    config = MockBackendConfig(
        tasks=[
            MockTaskSpec(
                task_id="task_a",
                match_keywords=["报销", "九月"],
                release_gate=DelayMsGate(ms=6500),
                response=MockResponse(
                    channel="commentary", text="任务A完成：九月报销4285.6元。"
                ),
            ),
            MockTaskSpec(
                task_id="task_b",
                match_keywords=["会议", "明天"],
                release_gate=DelayMsGate(ms=500),
                response=MockResponse(
                    channel="commentary", text="任务B完成：明天下午两点架构评审。"
                ),
            ),
        ]
    )
    controller = Track1MockController(config)

    async def run() -> None:
        events: asyncio.Queue = asyncio.Queue()
        sent: asyncio.Queue[dict] = asyncio.Queue()
        recorded: list[tuple[str, dict]] = []

        async def send(payload: dict) -> None:
            await sent.put(payload)

        executor = MockBackendExecutor(controller)
        client = LiveClientDelegation(
            "https://router.invalid/v1/responses",
            "test-key",
            {},
            events,
            send,
            lambda kind, payload: recorded.append((kind, payload)),
            audio_only=True,
            backend_executor=executor,
            concurrent_delegation=True,
        )
        try:
            # t=0ms: Task A submitted (will wait until t=6500ms)
            client.transcript_delta("user", {"start_ms": 100, "delta": "查九月报销"})
            client.delegate(
                {"offset_ms": 200, "delegation": {"id": "del_a", "target": "client"}}
            )
            await asyncio.sleep(0.02)
            assert controller.task_accepted_ms["task_a"] == 200
            assert client.busy is True

            # t=2000ms: Task B arrives while Task A is still blocked in flight!
            client.transcript_delta("user", {"start_ms": 1900, "delta": "查明天会议"})
            client.delegate(
                {"offset_ms": 2000, "delegation": {"id": "del_b", "target": "client"}}
            )
            await asyncio.sleep(0.02)
            assert controller.task_accepted_ms["task_b"] == 2000

            # t=2500ms: Task B releases and delivers while Task A is still waiting
            controller.tick(clock_ms=2500)
            first = await asyncio.wait_for(sent.get(), timeout=1.0)
            assert first["type"] == "session.commentary.append"
            assert first["delegation_id"] == "del_b"
            assert "任务B完成" in first["content"]
            assert sent.empty()
            assert client.busy is True

            # t=6700ms: Task A finally releases
            controller.tick(clock_ms=6700)
            second = await asyncio.wait_for(sent.get(), timeout=1.0)
            assert second["type"] == "session.commentary.append"
            assert second["delegation_id"] == "del_a"
            assert "任务A完成" in second["content"]

            await asyncio.sleep(0.02)
            assert client.busy is False
            assert events.empty()
        finally:
            await client.close()

    asyncio.run(run())


def test_live_client_thinking_vs_commentary_channels() -> None:
    """channel='thinking' emits session.thinking.append; 'commentary' emits session.commentary.append."""
    config = MockBackendConfig(
        tasks=[
            MockTaskSpec(
                task_id="t_progress",
                match_keywords=["青禾"],
                release_gate=DelayMsGate(ms=7500),
                progress_updates=[
                    ProgressUpdate(
                        at_ms=3000,
                        channel="thinking",
                        text="进度：已定位《青禾发布交接》，正在核对运维确认记录。",
                    )
                ],
                response=MockResponse(
                    channel="commentary",
                    text="青禾暂不能发布：尚缺运维确认。",
                    atomic_facts=["暂不能发布", "缺运维确认"],
                ),
            )
        ]
    )
    controller = Track1MockController(config)

    async def run() -> None:
        events: asyncio.Queue = asyncio.Queue()
        sent: asyncio.Queue[dict] = asyncio.Queue()
        recorded: list[tuple[str, dict]] = []

        async def send(payload: dict) -> None:
            await sent.put(payload)

        client = LiveClientDelegation(
            "https://router.invalid/v1/responses",
            "test-key",
            {},
            events,
            send,
            lambda kind, payload: recorded.append((kind, payload)),
            audio_only=True,
            backend_executor=MockBackendExecutor(controller),
            concurrent_delegation=True,
        )
        try:
            client.transcript_delta("user", {"start_ms": 50, "delta": "查青禾发布交接"})
            client.delegate(
                {"offset_ms": 100, "delegation": {"id": "del_p", "target": "client"}}
            )
            await asyncio.sleep(0.02)

            # Silent thinking progress at t=3100ms
            controller.tick(clock_ms=3100)
            ev1 = await asyncio.wait_for(sent.get(), timeout=1.0)
            assert ev1["type"] == "session.thinking.append"
            assert ev1["delegation_id"] == "del_p"
            assert "已定位《青禾发布交接》" in ev1["content"]

            # Final commentary result at t=7600ms
            controller.tick(clock_ms=7600)
            ev2 = await asyncio.wait_for(sent.get(), timeout=1.0)
            assert ev2["type"] == "session.commentary.append"
            assert ev2["delegation_id"] == "del_p"
            assert "缺运维确认" in ev2["content"]

            await asyncio.sleep(0.02)
            directions = [kind for kind, _ in recorded]
            assert "client_thinking_delivered" in directions
            assert "client_result_delivered" in directions
            assert "mock_result_injected" in directions
        finally:
            await client.close()

    asyncio.run(run())


def test_live_config_serialization_excludes_mock_backend_runtime_objects() -> None:
    controller = Track1MockController(MockBackendConfig())
    config = LiveConfig(
        delegation_mode="client",
        concurrent_delegation=True,
        mock_backend_controller=controller,
    )
    dumped = config.model_dump()
    assert dumped["concurrent_delegation"] is True
    assert "mock_backend_controller" not in dumped
    assert "backend_executor" not in dumped
    restored = LiveConfig.model_validate(dumped)
    assert restored.concurrent_delegation is True
    assert restored.mock_backend_controller is None

    provider = OpenAILiveProvider(model="gpt-live-1", config=config, api_key="test-key")
    assert provider.config.mock_backend_controller is controller


def test_mock_backend_executor_over_http_server_endpoints() -> None:
    import httpx

    from realbench.mock_backend import Track1MockServer

    config = MockBackendConfig(
        tasks=[
            MockTaskSpec(
                task_id="t_remote",
                match_keywords=["806", "备用机"],
                release_gate=DelayMsGate(ms=1000),
                response=MockResponse(text="备用机尾号806：领取柜A12。"),
            )
        ]
    )
    controller = Track1MockController(config)
    server = Track1MockServer(controller)

    async def run() -> None:
        await server.start()
        sent: asyncio.Queue[dict] = asyncio.Queue()
        client = LiveClientDelegation(
            "https://router.invalid/v1/responses",
            "test-key",
            {},
            asyncio.Queue(),
            sent.put,
            lambda *_: None,
            audio_only=True,
            backend_executor=MockBackendExecutor(endpoint_url=server.url),
            concurrent_delegation=True,
        )
        try:
            client.transcript_delta("user", {"start_ms": 50, "delta": "查806备用机"})
            client.delegate(
                {"offset_ms": 100, "delegation": {"id": "d_http", "target": "client"}}
            )
            await asyncio.sleep(0.05)

            async with httpx.AsyncClient() as http:
                tick_resp = await http.post(
                    f"{server.url}/tick", json={"clock_ms": 1200}
                )
                assert tick_resp.status_code == 200
                assert len(tick_resp.json()) == 1

                events_resp = await http.get(f"{server.url}/events")
                assert events_resp.status_code == 200
                types = {e["type"] for e in events_resp.json()["events"]}
                assert "mock_delegation_accepted" in types
                assert "mock_result_injected" in types

            delivered = await asyncio.wait_for(sent.get(), timeout=1.0)
            assert delivered["type"] == "session.commentary.append"
            assert "A12" in delivered["content"]
        finally:
            await client.close()
            await server.stop()

    asyncio.run(run())
