"""Exercise the Live websocket and shared adapter without provider credentials."""

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest
import websockets

from realbench.adapters.registry import create_adapter
from realbench.agent.discrete_time_audio_native_agent import (
    DiscreteTimeAudioNativeAgent,
)
from realbench.data_model.live_config import LiveConfig
from realbench.data_model.message import UserMessage
from realbench.data_model.run_config import AudioNativeConfig
from realbench.data_model.simulation import TerminationReason, VoiceRunConfig
from realbench.data_model.tasks import Task, UserScenario
from realbench.environment.db import DB
from realbench.environment.environment import Environment
from realbench.environment.tool import Tool
from realbench.environment.toolkit import ToolKitBase, is_tool
from realbench.evaluator.outcome import can_grade
from realbench.orchestrator.full_duplex_orchestrator import FullDuplexOrchestrator


def lookup(number: str, limit: int | None = None) -> str:
    """Look up a number.

    Args:
        number: Number to look up.
        limit: Result limit.
    """
    return number


def backend(event_type, **fields):
    return {
        "type": "response.event",
        "delegation_id": "delegation",
        "event": {"type": event_type, **fields},
    }


def response(status, response_id):
    return backend(f"response.{status}", response={"id": response_id})


def tool_item(call_id, response_id=None):
    return backend(
        "response.output_item.done",
        response_id=response_id,
        item={
            "type": "function_call",
            "call_id": call_id,
            "name": "lookup",
            "arguments": '{"number":"123"}',
        },
    )


async def emit(ws, *events):
    for event in events:
        await ws.send(json.dumps(event))


async def start(ws):
    request = json.loads(await ws.recv())
    assert request["type"] == "session.start"
    await emit(ws, {"type": "session.started", "session": {"id": "test-session"}})
    return request["session"]


async def until(ws, event_type):
    async with asyncio.timeout(3):
        async for raw in ws:
            event = json.loads(raw)
            if event["type"] == event_type:
                return event
    raise AssertionError(f"Socket closed before receiving {event_type}")


async def with_server(monkeypatch, handler, run):
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setenv("OPENAI_LIVE_BASE_URL", f"http://127.0.0.1:{port}/gateway")
        monkeypatch.setenv("OPENAI_LIVE_TRANSPORT", "ws")
        monkeypatch.setenv("OPENAI_LIVE_API_KEY", "offline-key")
        return await asyncio.to_thread(run)


def test_defaults_and_saved_live_config():
    audio = AudioNativeConfig(provider="openai_live")
    config = VoiceRunConfig(audio_native_config=audio)
    assert audio.model == "gpt-live-1"
    assert config.audio_taps and config.max_retries == 0
    assert config == VoiceRunConfig.model_validate(config.model_dump())
    assert (
        VoiceRunConfig(
            audio_native_config=audio, audio_taps=False, max_retries=2
        ).max_retries
        == 2
    )


def test_delegations_count_unique_starts_through_session_close(monkeypatch):
    async def handler(ws):
        await start(ws)
        await until(ws, "session.close")
        first = {
            "type": "session.delegation.created",
            "delegation_id": "first",
            "event_id": "event-first",
        }
        second = {
            "type": "session.delegation.created",
            "event_id": "event-second",
        }
        await emit(
            ws,
            first,
            first | {"event_id": "repeated-first"},
            second,
            second,
            response("created", "backend-response"),
            {"type": "session.closed"},
        )

    def call():
        adapter, _ = create_adapter("openai_live", 100)
        assert adapter.get_run_metadata()["system_metadata"]["backend_delegation"] == {
            "count": None,
            "status": "unavailable",
        }
        adapter.connect("", [], None)
        try:
            assert adapter.get_run_metadata()["system_metadata"][
                "backend_delegation"
            ] == {"count": 0, "status": "complete"}
        finally:
            adapter.disconnect()
        metadata = adapter.get_run_metadata()["system_metadata"]
        assert metadata["backend_delegation"] == {"count": 2, "status": "complete"}
        assert metadata["openai_live"]["delegation_count"] == 2

    asyncio.run(with_server(monkeypatch, handler, call))


@pytest.mark.parametrize("explicit_close", [True, False])
def test_disconnect_preserves_final_media_and_tool_call_for_grading(
    monkeypatch, explicit_close
):
    async def handler(ws):
        await start(ws)
        await until(ws, "session.input_audio.append")
        pcm = base64.b64encode(b"\x00\x20" * 2400).decode()
        await emit(
            ws,
            response("in_progress", "round-1"),
            tool_item("final-tool"),
            response("completed", "round-1"),
            {"type": "session.output_audio.delta", "delta": pcm},
        )
        if explicit_close:
            await emit(ws, {"type": "session.closed"})
        else:
            await ws.close(code=1011, reason="offline transport drop")

    def call():
        agent = DiscreteTimeAudioNativeAgent(
            [Tool(lookup)],
            "Policy",
            provider="openai_live",
            live_config=LiveConfig(delegation_mode="responses"),
            tick_duration_ms=200,
        )
        user = SimpleNamespace(
            get_init_state=lambda: None,
            get_next_chunk=lambda *args, **kwargs: (
                UserMessage(role="user", content=None, contains_speech=False),
                None,
            ),
            stop=lambda *args, **kwargs: None,
        )

        class Toolkit(ToolKitBase):
            @is_tool()
            def lookup(self, number: str) -> str:
                """Return the requested number.

                Args:
                    number: Number to return.
                """
                return number

        environment = Environment("mock", "Policy", Toolkit(DB()))
        result = FullDuplexOrchestrator(
            "mock",
            agent,
            user,
            environment,
            Task(id="offline-live", user_scenario=UserScenario(instructions="Wait.")),
            max_steps=10,
            tick_duration_seconds=0.2,
        ).run()

        delegation = agent.get_run_metadata()["system_metadata"]["backend_delegation"]
        return result, delegation

    result, delegation = asyncio.run(with_server(monkeypatch, handler, call))
    assert delegation == (
        {"count": 0, "status": "complete"}
        if explicit_close
        else {"count": None, "status": "unavailable"}
    )
    assert result.termination_reason == TerminationReason.CALL_DISCONNECTED
    assert result.provider_session_id == "test-session"
    assert can_grade(result.termination_reason)
    assert any(
        tick.agent_chunk.contains_speech for tick in result.ticks if tick.agent_chunk
    )
    assert [
        (output.id, output.content, output.error)
        for tick in result.ticks
        for output in tick.agent_tool_results
    ] == [("final-tool", "123", False)]
