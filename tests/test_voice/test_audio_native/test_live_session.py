"""Offline contract tests for the OpenAI Live session payload and continuations."""

import asyncio
import json
from io import StringIO

import pytest

from realbench.adapters.openai.live_provider import OpenAILiveProvider
from realbench.data_model.live_config import LiveConfig
from realbench.environment.tool import Tool


def lookup_contact(phone: str, limit: int | None = None) -> str:
    """Look up a contact by phone number.

    Args:
        phone: Phone number digits.
        limit: Maximum number of results.
    """
    return "[]"


def _provider(config: LiveConfig | None = None, reasoning_effort: str | None = None):
    provider = OpenAILiveProvider(
        model="gpt-live-1",
        config=config
        or LiveConfig(delegation_mode="responses", backend_model="gpt-5.6-terra"),
        reasoning_effort=reasoning_effort,
        api_key="test-key",
    )
    provider._ws_transport = False
    return provider


class _FakeChannel:
    readyState = "open"

    def __init__(self) -> None:
        self.sent: list[dict] = []

    def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))


class _FakeWS:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))


def _ws_provider(delay: float):
    provider = _provider(
        LiveConfig(
            delegation_mode="responses",
            backend_model="m",
            turn_end_unmute_delay_seconds=delay,
        )
    )
    provider._ws_transport = True
    provider._ws = _FakeWS()
    provider._ws_closed = False
    return provider


async def _flush_ws_sends() -> None:
    # run_coroutine_threadsafe schedules via call_soon_threadsafe, so the queued
    # coroutine needs a couple of loop iterations before the fake records it.
    await asyncio.sleep(0)
    await asyncio.sleep(0)


def test_live_provider_uses_configured_model_router(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_LIVE_BASE_URL", "https://router.invalid/protocol/openai")

    provider = _provider()

    assert provider._sessions_url == (
        "https://router.invalid/protocol/openai/v1/live/sessions?model=gpt-live-1"
    )
    session = provider._build_session("SYSTEM", [])
    assert session["delegation"]["responses"]["model"] == "gpt-5.6-terra"


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/"])
def test_public_live_uses_session_model_without_query(monkeypatch, suffix) -> None:
    monkeypatch.setenv("OPENAI_LIVE_BASE_URL", "https://api.openai.com" + suffix)
    provider = _provider()
    assert provider._sessions_url == "https://api.openai.com/v1/live/sessions"
    assert provider._build_session("SYSTEM", [])["model"] == "gpt-live-1"


def test_live_provider_uses_configured_default_when_env_unset(monkeypatch) -> None:
    base = "https://routify-pub-realtime.alibaba-inc.com/protocol/openai"
    monkeypatch.delenv("OPENAI_LIVE_BASE_URL", raising=False)
    monkeypatch.setattr(
        "realbench.adapters.openai.live_provider.DEFAULT_OPENAI_LIVE_BASE_URL", base
    )
    assert _provider()._sessions_url == f"{base}/v1/live/sessions?model=gpt-live-1"


def test_caller_turn_end_sends_mute_with_hold_semantics() -> None:
    async def run() -> None:
        provider = _ws_provider(0.0)
        provider._loop = asyncio.get_running_loop()
        provider.signal_caller_speech(True)
        await _flush_ws_sends()
        provider.signal_caller_speech(False)
        await _flush_ws_sends()
        provider.signal_caller_speech(False)  # idempotent
        provider.signal_caller_speech(True)  # unmute again
        await _flush_ws_sends()
        types = [event["type"] for event in provider._ws.sent]
        assert types == [
            "session.input_audio.unmute",
            "session.input_audio.mute",
            "session.input_audio.unmute",
        ]

    asyncio.run(run())


def test_turn_end_blip_unmutes_after_the_configured_delay() -> None:
    async def run() -> None:
        provider = _ws_provider(0.05)
        provider._loop = asyncio.get_running_loop()
        provider.signal_caller_speech(False)
        await _flush_ws_sends()
        assert [event["type"] for event in provider._ws.sent] == [
            "session.input_audio.mute"
        ]
        await asyncio.sleep(0.15)
        await _flush_ws_sends()
        assert [event["type"] for event in provider._ws.sent] == [
            "session.input_audio.mute",
            "session.input_audio.unmute",
        ]

    asyncio.run(run())


def test_disabled_turn_signaling_sends_nothing() -> None:
    provider = _ws_provider(-1.0)
    provider.signal_caller_speech(True)
    provider.signal_caller_speech(False)
    assert provider._ws.sent == []


def test_barge_advises_frontend_and_tolerates_legacy_cancel_rejection() -> None:
    async def run() -> None:
        provider = _ws_provider(0.3)
        provider._loop = asyncio.get_running_loop()
        provider.cancel_in_progress_response()
        await _flush_ws_sends()
        assert [event["type"] for event in provider._ws.sent] == [
            "session.instructions.append"
        ]
        assert (
            provider._normalize_event(
                {
                    "type": "error",
                    "error": {
                        "code": "invalid_value",
                        "message": "Unknown event type",
                        "client_event_id": "event_cancel_barge",
                    },
                }
            )
            == []
        )

    asyncio.run(run())


def test_non_barge_live_errors_still_raise() -> None:
    provider = _provider()
    with pytest.raises(RuntimeError, match="client_event_id"):
        provider._normalize_event(
            {
                "type": "error",
                "error": {"code": "unknown_event", "client_event_id": "other_event"},
            }
        )


def test_late_continuation_rejection_is_benign() -> None:
    provider = _provider()
    assert (
        provider._normalize_event(
            {
                "type": "error",
                "error": {
                    "code": "invalid_request_error",
                    "message": "Responses handoff incomplete.",
                    "client_event_id": "continue_resp_abc123",
                },
            }
        )
        == []
    )
    # The gateway also emits it without a client_event_id.
    assert (
        provider._normalize_event(
            {
                "type": "error",
                "error": {
                    "code": "invalid_request_error",
                    "message": "Responses handoff incomplete.",
                    "param": None,
                },
            }
        )
        == []
    )
    with pytest.raises(RuntimeError):
        provider._normalize_event(
            {
                "type": "error",
                "error": {
                    "code": "invalid_request_error",
                    "message": "Something else broke.",
                },
            }
        )


def test_session_matches_live_alpha_contract() -> None:
    session = _provider()._build_session("SYSTEM POLICY", [Tool(lookup_contact)])
    assert session["model"] == "gpt-live-1"
    assert session["audio"] == {
        "format": {"type": "audio/pcm", "rate": 24000},
        "output": {"voice": "marin"},
    }
    assert session["instructions"].endswith("\n\nSYSTEM POLICY")

    delegation = session["delegation"]["responses"]
    assert delegation["parallel_tool_calls"] is True
    assert delegation["reasoning"] == {"effort": "low"}
    assert delegation["max_output_tokens"] == 1000
    assert delegation["text"] == {"verbosity": "low"}
    assert delegation["instructions"] == "SYSTEM POLICY"

    parameters = delegation["tools"][0]["parameters"]
    assert parameters["additionalProperties"] is False
    assert parameters["required"] == ["phone", "limit"]
    assert parameters["properties"]["phone"]["type"] == "string"
    assert parameters["properties"]["limit"]["anyOf"][1] == {"type": "null"}


def test_cli_reasoning_effort_overrides_config_default() -> None:
    session = _provider(reasoning_effort="medium")._build_session("SYSTEM", [])
    assert session["delegation"]["responses"]["reasoning"] == {"effort": "medium"}


def test_disabled_backend_options_are_omitted() -> None:
    config = LiveConfig(
        delegation_mode="responses",
        backend_model="gpt-4.1",
        backend_reasoning_effort=None,
        backend_max_output_tokens=None,
        backend_verbosity=None,
    )
    delegation = _provider(config)._build_session("SYSTEM", [])["delegation"][
        "responses"
    ]
    assert "reasoning" not in delegation
    assert "max_output_tokens" not in delegation
    assert "text" not in delegation


def test_voice_ids_use_id_objects() -> None:
    session = _provider(
        LiveConfig(backend_model="m", voice="voice_marin")
    )._build_session("SYSTEM", [])
    assert session["audio"]["output"]["voice"] == {"id": "voice_marin"}


def test_tool_output_and_continuation_carry_event_ids() -> None:
    provider = _provider()
    provider._channel = _FakeChannel()
    provider._pending["resp_1"] = {"call_1"}
    asyncio.run(provider.send_tool_result("call_1", "[]"))
    assert provider._channel.sent == [
        {
            "type": "response.item.create",
            "event_id": "event_tool_output_call_1",
            "item": {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "[]",
            },
        },
        {"type": "response.create", "event_id": "continue_resp_1"},
    ]
    assert provider._continuation_response_ids == {"continue_resp_1": "resp_1"}


def test_tool_calls_are_surfaced_only_after_response_completion() -> None:
    provider = _provider()
    provider._channel = _FakeChannel()
    provider._response_ids["dlg_1"] = "resp_1"
    assert (
        provider._normalize_event(
            {
                "type": "response.event",
                "delegation_id": "dlg_1",
                "event": {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "lookup_contact",
                        "arguments": "{}",
                    },
                },
            }
        )
        == []
    )
    surfaced = provider._normalize_event(
        {
            "type": "response.event",
            "delegation_id": "dlg_1",
            "event": {"type": "response.completed", "response": {"id": "resp_1"}},
        }
    )
    assert [event.type for event in surfaced] == [
        "response.function_call_arguments.done"
    ]
    asyncio.run(provider.send_tool_result("call_1", "[]"))
    types = [event["type"] for event in provider._channel.sent]
    assert types == ["response.item.create", "response.create"]


def test_parallel_tool_batch_survives_receive_deadlines() -> None:
    async def run() -> None:
        provider = _provider()
        provider._ws_transport = True
        provider._ws = object()
        provider._ws_closed = False
        provider._response_ids["dlg_1"] = "resp_1"
        call_ids = [f"call_{index}" for index in range(14)]
        for call_id in call_ids:
            provider._events.put_nowait(
                {
                    "type": "response.event",
                    "delegation_id": "dlg_1",
                    "event": {
                        "type": "response.output_item.done",
                        "item": {
                            "type": "function_call",
                            "call_id": call_id,
                            "name": "lookup_contact",
                            "arguments": "{}",
                        },
                    },
                }
            )
        provider._events.put_nowait(
            {
                "type": "response.event",
                "delegation_id": "dlg_1",
                "event": {
                    "type": "response.completed",
                    "response": {"id": "resp_1"},
                },
            }
        )

        surfaced = []
        for _ in range(len(call_ids)):
            surfaced.extend(await provider.receive_events_for_duration(0))
        assert [event.call_id for event in surfaced] == call_ids
        assert provider._pending == {"resp_1": set(call_ids)}
        assert not provider._normalized_events

    asyncio.run(run())


def test_old_handoff_incomplete_preserves_current_response_tool_calls() -> None:
    provider = _provider()
    provider._channel = _FakeChannel()
    provider._response_ids["dlg_1"] = "resp_4"
    provider._continuation_response_ids["continue_resp_older"] = "resp_older"

    def tool_item(call_id: str) -> None:
        assert (
            provider._normalize_event(
                {
                    "type": "response.event",
                    "delegation_id": "dlg_1",
                    "event": {
                        "type": "response.output_item.done",
                        "item": {
                            "type": "function_call",
                            "call_id": call_id,
                            "name": "lookup_contact",
                            "arguments": "{}",
                        },
                    },
                }
            )
            == []
        )

    call_ids = [f"call_{index}" for index in range(16)]
    for call_id in call_ids:
        tool_item(call_id)
    assert (
        provider._normalize_event(
            {
                "type": "error",
                "error": {
                    "code": "invalid_request_error",
                    "message": "Responses handoff incomplete.",
                    "client_event_id": "continue_resp_older",
                },
            }
        )
        == []
    )

    assert provider._tool_calls == {"resp_4": set(call_ids)}
    assert set(provider._response_tool_items["resp_4"]) == set(call_ids)
    surfaced = provider._normalize_event(
        {
            "type": "response.event",
            "delegation_id": "dlg_1",
            "event": {"type": "response.completed", "response": {"id": "resp_4"}},
        }
    )
    assert [event.call_id for event in surfaced] == call_ids
    assert provider._pending == {"resp_4": set(call_ids)}


def test_handoff_incomplete_without_event_id_preserves_current_calls() -> None:
    provider = _provider()
    provider._response_ids["dlg_1"] = "resp_4"
    provider._normalize_event(
        {
            "type": "response.event",
            "delegation_id": "dlg_1",
            "event": {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup_contact",
                    "arguments": "{}",
                },
            },
        }
    )

    assert (
        provider._normalize_event(
            {
                "type": "error",
                "error": {
                    "code": "invalid_request_error",
                    "message": "Responses handoff incomplete.",
                },
            }
        )
        == []
    )
    assert provider._tool_calls == {"resp_4": {"call_1"}}


def test_handoff_incomplete_discards_referenced_response_calls() -> None:
    provider = _provider()
    provider._channel = _FakeChannel()
    provider._response_ids["dlg_1"] = "resp_4"
    provider._continuation_response_ids["continue_resp_4"] = "resp_4"
    provider._normalize_event(
        {
            "type": "response.event",
            "delegation_id": "dlg_1",
            "event": {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup_contact",
                    "arguments": "{}",
                },
            },
        }
    )

    assert (
        provider._normalize_event(
            {
                "type": "error",
                "error": {
                    "code": "invalid_request_error",
                    "message": "Responses handoff incomplete.",
                    "client_event_id": "continue_resp_4",
                },
            }
        )
        == []
    )

    assert provider._tool_calls == {}
    assert provider._response_tool_items == {}
    assert provider._surfaced == set()
    asyncio.run(provider.send_tool_result("call_1", "[]"))
    provider._normalize_event(
        {
            "type": "response.event",
            "delegation_id": "dlg_1",
            "event": {"type": "response.completed", "response": {"id": "resp_4"}},
        }
    )
    assert provider._pending == {}
    assert provider._channel.sent == []


@pytest.mark.parametrize("terminal_type", ["response.failed", "response.incomplete"])
def test_terminal_response_discards_uncommitted_tool_calls(terminal_type) -> None:
    provider = _provider()
    provider._response_ids["dlg_1"] = "resp_1"
    provider._normalize_event(
        {
            "type": "response.event",
            "delegation_id": "dlg_1",
            "event": {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup_contact",
                    "arguments": "{}",
                },
            },
        }
    )
    with pytest.raises(RuntimeError, match="Live backend failed"):
        provider._normalize_event(
            {
                "type": "response.event",
                "delegation_id": "dlg_1",
                "event": {
                    "type": terminal_type,
                    "response": {"id": "resp_1"},
                },
            }
        )
    assert provider._tool_calls == {}
    assert provider._surfaced == set()


def test_response_in_progress_tracks_a_continuation_without_response_created() -> None:
    """Continued responses may omit response.created on some gateways."""
    provider = _provider()
    provider._channel = _FakeChannel()

    def normalize(event: dict) -> None:
        provider._normalize_event(
            {
                "type": "response.event",
                "delegation_id": "dlg_1",
                "event": event,
            }
        )

    normalize({"type": "response.created", "response": {"id": "resp_1"}})
    normalize({"type": "response.completed", "response": {"id": "resp_1"}})
    normalize({"type": "response.in_progress", "response": {"id": "resp_2"}})
    normalize(
        {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "call_id": "call_2",
                "name": "lookup_contact",
                "arguments": "{}",
            },
        }
    )
    normalize({"type": "response.completed", "response": {"id": "resp_2"}})

    asyncio.run(provider.send_tool_result("call_2", "[]"))

    assert provider._response_ids["dlg_1"] == "resp_2"
    assert provider._channel.sent[-1] == {
        "type": "response.create",
        "event_id": "continue_resp_2",
    }


def test_small_tool_output_is_sent_compact_and_untruncated() -> None:
    provider = _provider()
    provider._channel = _FakeChannel()
    asyncio.run(provider.send_tool_result("call_1", '{"ok": true, "n": 1}'))
    assert provider._channel.sent[0]["item"]["output"] == '{"ok":true,"n":1}'
    assert provider.backend_history_summary()["frame_clamped_outputs"] == 0


def test_oversized_tool_output_is_truncated_to_frame_limit() -> None:
    from realbench.adapters.openai.live_provider import (
        WS_MAX_FRAME_BYTES,
        _truncate_tool_output,
    )

    event = {
        "type": "response.item.create",
        "event_id": "event_tool_output_call_1",
        "item": {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "x" * (WS_MAX_FRAME_BYTES * 2),
        },
    }
    event, original, kept = _truncate_tool_output(event)
    assert original == WS_MAX_FRAME_BYTES * 2
    assert kept < original
    assert len(json.dumps(event).encode("utf-8")) <= WS_MAX_FRAME_BYTES
    output = event["item"]["output"]
    assert output.startswith("x")
    assert "[truncated" in output


def test_frontend_prompt_requires_spoken_backend_results() -> None:
    instructions = LiveConfig(backend_model="m").render_frontend_prompt("POLICY")
    assert "Every backend result must be spoken" in instructions
    assert "never leave a backend result unspoken" in instructions
    assert instructions.index(
        "Every backend result must be spoken"
    ) < instructions.index("# Evaluation business environment")
    assert instructions.endswith("\n\nPOLICY")
    assert instructions.count("POLICY") == 1


@pytest.mark.parametrize("append", [True, False])
def test_live_custom_prompt_composition(append: bool) -> None:
    policy = "Use the scenario clock.\nKeep {user} literal."
    config = LiveConfig(
        delegation_mode="responses",
        frontend_prompt="VOICE",
        backend_prompt="EXECUTE",
        append_system_prompt=append,
    )
    session = _provider(config)._build_session(policy, [])
    frontend = session["instructions"]
    backend = session["delegation"]["responses"]["instructions"]
    if append:
        assert frontend.startswith("VOICE\n\n# Evaluation business environment")
        assert frontend.endswith("\n\n" + policy)
        assert frontend.count(policy) == 1
        assert backend == "EXECUTE\n\n" + policy
    else:
        assert frontend == "VOICE"
        assert backend == "EXECUTE"


def test_large_tool_output_survives_when_the_backend_accepts_it() -> None:
    """A ~50 KiB result is legal; only the transport frame is capped."""
    provider = _provider()
    provider._channel = _FakeChannel()
    result = json.dumps({"rows": ["x" * 200] * 250})
    asyncio.run(provider.send_tool_result("call_1", result))
    output = provider._channel.sent[0]["item"]["output"]
    assert "[truncated" not in output
    summary = provider.backend_history_summary()
    assert summary["frame_clamped_outputs"] == 0
    assert summary["tool_output_bytes"] == len(output.encode("utf-8"))


def test_full_input_buffer_resends_a_shortened_tool_output() -> None:
    from realbench.adapters.openai.live_provider import BUFFER_FULL_RETRY_BYTES

    provider = _provider()
    provider._channel = _FakeChannel()

    def normalize(event: dict) -> None:
        provider._normalize_event(
            {
                "type": "response.event",
                "delegation_id": "dlg_1",
                "event": event,
            }
        )

    normalize({"type": "response.created", "response": {"id": "resp_1"}})
    normalize(
        {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup_contact",
                "arguments": "{}",
            },
        }
    )
    normalize({"type": "response.completed", "response": {"id": "resp_1"}})
    assert provider._tool_calls == {}

    result = json.dumps({"rows": ["x" * 200] * 100})
    asyncio.run(provider.send_tool_result("call_1", result))
    before = len(provider._channel.sent)

    events = provider._normalize_event(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "code": "response_input_buffer_full",
                "client_event_id": "event_tool_output_call_1",
            },
        }
    )

    assert events == []
    resent = provider._channel.sent[before:]
    assert [event["type"] for event in resent] == [
        "response.item.create",
        "response.create",
    ]
    output = resent[0]["item"]["output"]
    assert len(output.encode("utf-8")) <= BUFFER_FULL_RETRY_BYTES
    assert "[truncated" in output
    assert resent[1]["event_id"] == "continue_resp_1_shortened"
    assert provider._continuation_response_ids["continue_resp_1_shortened"] == "resp_1"
    assert provider.backend_history_summary()["buffer_full_recoveries"] == 1


def test_repeated_full_input_buffer_for_the_same_call_raises() -> None:
    provider = _provider()
    provider._channel = _FakeChannel()
    asyncio.run(provider.send_tool_result("call_1", json.dumps({"a": 1})))
    error = {
        "type": "error",
        "error": {
            "code": "response_input_buffer_full",
            "client_event_id": "event_tool_output_call_1",
        },
    }
    assert provider._normalize_event(error) == []
    with pytest.raises(RuntimeError, match="response_input_buffer_full"):
        provider._normalize_event(error)


def test_live_trace_redacts_credentials_without_mutating_session():
    provider = _provider()
    provider._trace = StringIO()
    session = {"id": "example-session", "client_secret": {"value": "example-ephemeral"}}
    provider._record(
        "created", {"session": session, "detail": f"echo {provider.api_key}"}
    )
    trace = json.loads(provider._trace.getvalue())
    assert trace["event"]["session"] == {
        "id": "example-session",
        "client_secret": "[REDACTED]",
    }
    assert trace["event"]["detail"] == "echo [REDACTED]"
    assert session["client_secret"]["value"] == "example-ephemeral"


def test_client_delegation_tool_roundtrip_and_next_turn(monkeypatch):
    import httpx

    async def run():
        settings = LiveConfig(
            caller_boundary_mode="signalled",
            backend_model="gpt-5.6-terra",
        )
        provider = _provider(settings, reasoning_effort="medium")
        provider._ws_transport = True
        provider._ws = _FakeWS()
        provider._loop = asyncio.get_running_loop()
        provider._started.set()
        tools = [Tool(lookup_contact)]
        prompt = "SYSTEM POLICY"
        reference = _provider(
            settings.model_copy(update={"delegation_mode": "responses"}), "medium"
        )
        expected = reference._build_session(prompt, tools)
        await provider.configure_session(prompt, tools, None)
        session = provider._ws.sent[0]["session"]
        assert "say every candidate's distinguishing name" in session["instructions"]
        assert (
            "say every candidate's distinguishing name" not in expected["instructions"]
        )
        assert session == {
            **expected,
            "instructions": settings.render_frontend_prompt(prompt),
            "delegation": {"type": "client"},
        }
        requests = []
        updates = asyncio.Queue()
        original_send = provider._client.send

        async def send(event):
            await original_send(event)
            updates.put_nowait(event)

        provider._client.send = send
        giant = "a" * 80000

        async def post(url, *, json):
            import copy

            assert url == provider._responses_url
            reference_settings = expected["delegation"]["responses"]
            for key, value in reference_settings.items():
                if key == "instructions":
                    assert json[key].startswith(value)
                elif key == "tools":
                    assert json[key][:-1] == value
                    assert json[key][-1]["name"] == "deliver_partial_result"
                else:
                    assert json[key] == value
            requests.append(copy.deepcopy(json["input"]))
            if len(requests) == 1:
                output = [
                    {"type": "reasoning", "encrypted_content": "opaque", "summary": []}
                ] + [
                    {
                        "type": "function_call",
                        "call_id": key,
                        "name": "lookup_contact",
                        "arguments": "{}",
                    }
                    for key in ["one", "two"]
                ]
            else:
                output = [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Done."}],
                    }
                ]
            return httpx.Response(
                200, json={"id": "resp", "status": "completed", "output": output}
            )

        monkeypatch.setattr(provider._client.http, "post", post)

        def transcript(speaker, delta, start):
            provider._normalize_event(
                {
                    "type": f"session.{speaker}_transcript.delta",
                    "delta": delta,
                    "start_ms": start,
                    "end_ms": start + 10,
                    "audio_position_bytes": 0,
                }
            )

        def delegate(identifier, time):
            provider._normalize_event(
                {
                    "type": "session.delegation.created",
                    "delegation": {"id": identifier, "target": "client"},
                    "offset_ms": time,
                }
            )

        try:
            transcript("output", "Hello.", 0)
            delegate("d1", 40)
            await asyncio.sleep(0)
            transcript("input", "Look", 20)
            transcript("input", " up.", 40)
            transcript("input", "Second request.", 120)
            delegate("d1", 40)
            delegate("d2", 140)
            async with asyncio.timeout(3):
                for key in ["one", "two"]:
                    (event,) = provider._normalize_event(await provider._events.get())
                    assert event.call_id == key
                await provider.send_tool_result("two", "second")
                await provider.send_tool_result("two", "duplicate")
                assert len(requests) == 1
                await provider.send_tool_result("one", giant)
                for key in ["d1", "d2"]:
                    event = await updates.get()
                    assert (
                        event["type"],
                        event["delegation_id"],
                        event["content"],
                    ) == ("session.commentary.append", key, "Done.")
            assert len(requests) == 3
            assert requests[0] == [
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": "Look up."},
            ]
            assert requests[1][-2:] == [
                {"type": "function_call_output", "call_id": "one", "output": giant},
                {"type": "function_call_output", "call_id": "two", "output": "second"},
            ]
            assert requests[1][2]["encrypted_content"] == "opaque"
            assert requests[2][-1] == {"role": "user", "content": "Second request."}
            assert provider.backend_history_summary()["tool_output_items"] == 2
            await _flush_ws_sends()
            assert [event["type"] for event in provider._ws.sent] == [
                "session.start",
                "session.commentary.append",
                "session.commentary.append",
            ]
        finally:
            await provider._client.close()
        assert provider._client.worker.done()

    asyncio.run(run())


def test_client_commentary_preserves_long_unicode_reply():
    from realbench.adapters.openai.live_client import _commentary_parts

    reply = "这是测试🌿" * 120 + " followed by English." * 100
    parts = list(_commentary_parts(reply))
    assert "".join(parts) == reply
    assert all(0 < len(part.encode()) <= 500 for part in parts)


def test_client_surfaces_backend_failure_without_speaking_or_executing(monkeypatch):
    import httpx

    from realbench.adapters.openai.live_client import LiveClientDelegation

    async def run():
        events = asyncio.Queue()
        client = LiveClientDelegation(
            "https://router.invalid/v1/responses",
            "fake-private-key",
            {},
            events,
            None,
            lambda *_: None,
        )

        async def failed_post(*args, **kwargs):
            return httpx.Response(429, text="rate limit fake-private-key")

        monkeypatch.setattr(client.http, "post", failed_post)
        try:
            client.transcript_delta("user", {"start_ms": 0, "delta": "lookup"})
            client.delegate(
                {"offset_ms": 10, "delegation": {"id": "d", "target": "client"}}
            )
            event = await asyncio.wait_for(events.get(), timeout=1)
            assert event["error"]["code"] == "live_client_backend_failed"
            assert "429" in event["error"]["message"]
            assert client.key not in event["error"]["message"]
            assert client.pending == {}
        finally:
            await client.close()

    asyncio.run(run())


def test_client_collects_one_complete_caller_turn(monkeypatch):
    from realbench.adapters.openai import live_client

    async def run():
        monkeypatch.setattr(live_client, "TRANSCRIPT_TAIL_SECONDS", 0.01)
        requests = []
        replies = asyncio.Queue()

        async def send(event):
            await replies.put(event)

        client = live_client.LiveClientDelegation(
            "https://router.invalid", "test", {}, asyncio.Queue(), send, lambda *_: None
        )

        async def reply(identifier):
            requests.append([dict(msg) for msg in client.history])
            return identifier, identifier

        monkeypatch.setattr(client, "_reply", reply)

        def delegate(identifier, cutoff):
            client.delegate(
                {
                    "delegation": {"target": "client", "id": identifier},
                    "offset_ms": cutoff,
                }
            )

        def say(t, text):
            client.transcript_delta("user", {"start_ms": t, "delta": text})

        try:
            client.caller_speech(True)
            say(100, "Identify the countries")
            delegate("first", 200)
            await asyncio.sleep(0)
            assert not requests
            client.caller_speech(False)
            say(260, " and each country's youngest contact.")
            delegate("same-turn", 260)
            client.caller_speech(True)
            say(400, "Move the photos.")
            delegate("second", 450)
            client.caller_speech(False)
            async with asyncio.timeout(1):
                assert (await replies.get())["content"] == "first"
                assert (await replies.get())["content"] == "second"
            assert len(requests) == 2
            assert requests[0] == [
                {
                    "role": "user",
                    "content": "Identify the countries and each country's youngest contact.",
                }
            ]
            assert requests[1][-1]["content"] == "Move the photos."
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("audio_only", [True, False])
def test_client_includes_completed_correction_with_tool_output(delayed, audio_only):
    import httpx

    from realbench.adapters.openai.live_client import LiveClientDelegation

    async def run():
        events, replies = asyncio.Queue(), asyncio.Queue()
        requests = []
        boundary = []

        async def post(url, *, json):
            requests.append(list(json["input"]))
            if len(requests) == 1:
                output = [
                    {
                        "type": "function_call",
                        "name": "lookup",
                        "call_id": "t",
                        "arguments": "{}",
                    }
                ]
            else:
                output = [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Rail subtotal."}],
                    }
                ]
            return httpx.Response(200, json={"status": "completed", "output": output})

        client = LiveClientDelegation(
            "https://router.invalid",
            "test",
            {},
            events,
            replies.put,
            lambda kind, payload: boundary.append((kind, payload)),
            audio_only=audio_only,
        )

        def turn(id, t, text):
            if not audio_only:
                client.caller_speech(True)
            client.transcript_delta("user", {"start_ms": t, "delta": text})
            client.delegate(
                {"offset_ms": t, "delegation": {"id": id, "target": "client"}}
            )
            client._finish_caller_turn()

        try:
            client.http.post = post
            turn("total", 1, "All expenses")
            assert (await asyncio.wait_for(events.get(), 1))["call_id"] == "t"
            if delayed:
                if not audio_only:
                    client.caller_speech(True)
                client.transcript_delta(
                    "user", {"start_ms": 5, "delta": "Only rail expenses"}
                )

                def delayed_delegation():
                    client.delegate(
                        {
                            "offset_ms": 5,
                            "delegation": {"id": "rail", "target": "client"},
                        }
                    )
                    client._finish_caller_turn()

                asyncio.get_running_loop().call_later(0.02, delayed_delegation)
            else:
                turn("rail", 5, "Only rail expenses")
            client.tool_result("t", "ledger")
            assert (await asyncio.wait_for(replies.get(), 1))["delegation_id"] == "rail"
            assert len(requests) == 2
            assert requests[-1][-2:] == [
                {"type": "function_call_output", "call_id": "t", "output": "ledger"},
                {"role": "user", "content": "Only rail expenses"},
            ]
            assert replies.empty() and client.tool_output_items == 1
            sent = [row for kind, row in boundary if kind == "client_backend_request"]
            ack = [row for kind, row in boundary if kind == "client_backend"]
            assert len(sent) == len(ack) == len(requests)
            for request, receipt, history in zip(sent, ack, requests, strict=True):
                assert receipt["request_sequence"] == request["request_sequence"]
                assert receipt["new_delegation_ids"] == [
                    item["delegation_id"] for item in request["inputs"]
                ]
                for item in request["inputs"]:
                    start = item["history_start"]
                    assert (
                        item["messages"]
                        == history[start : start + len(item["messages"])]
                    )
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "final, expected",
    [("第二项结果", ["第一项结果", "第二项结果"]), ("###DELIVERED###", ["第一项结果"])],
)
def test_backend_decides_delivery_count(final, expected):
    import httpx

    from realbench.adapters.openai.live_client import LiveClientDelegation

    async def run():
        events, updates = asyncio.Queue(), asyncio.Queue()
        client = LiveClientDelegation(
            "url", "key", {}, events, updates.put, lambda *_: None, audio_only=True
        )
        inputs = []

        async def post(url, *, json):
            inputs.append(list(json["input"]))
            output = (
                [
                    {
                        "type": "function_call",
                        "call_id": "b",
                        "name": "lookup",
                        "arguments": "{}",
                    },
                    {
                        "type": "function_call",
                        "call_id": "p",
                        "name": "deliver_partial_result",
                        "arguments": '{"text": "第一项结果"}',
                    },
                ]
                if len(inputs) == 1
                else [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": final}],
                    }
                ]
            )
            return httpx.Response(200, json={"status": "completed", "output": output})

        client.http.post = post
        try:
            client.transcript_delta("user", {"start_ms": 5, "delta": "请分项报结果"})
            client.delegate(
                {"offset_ms": 10, "delegation": {"id": "d", "target": "client"}}
            )
            first = await asyncio.wait_for(updates.get(), 1)
            assert first["content"] == expected[0]
            assert len(inputs) == 1 and (await events.get())["name"] == "lookup"
            client.tool_result("b", "done")
            async with asyncio.timeout(1):
                while client.busy:
                    await asyncio.sleep(0)
            rest = [updates.get_nowait()] if not updates.empty() else []
            assert [first["content"], *(e["content"] for e in rest)] == expected
            assert len({e["event_id"] for e in [first, *rest]}) == len(expected)
            assert updates.empty() and events.empty() and client.tool_output_items == 1
            assert [
                m["call_id"]
                for m in inputs[1]
                if m.get("type") == "function_call_output"
            ] == ["b", "p"]
        finally:
            await client.close()

    asyncio.run(run())
