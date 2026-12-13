"""Unplayed user corrections preserve objective, history and accounting."""

import json

import pytest

from realbench.data_model.message import AssistantMessage
from realbench.user.grounding import generate_grounded_reply
from realbench.user.user_simulator_base import UserError


def reply(text, cost=0.1):
    return AssistantMessage(
        role="assistant",
        content=text,
        cost=cost,
        usage={"prompt_tokens": 10},
        generation_time_seconds=0.1,
    )


def test_no_issue_decision_passes_real_response_validation_without_retry(monkeypatch):
    """The five live valid=true/none replies must not terminate a conversation."""
    from realbench.user.grounding import validate_user_candidate

    calls = []

    def provider(*args, **kwargs):
        calls.append(kwargs)
        return reply(
            '{"valid":true,"reason":"No unsupported fact or changed goal",'
            '"issue_kind":"none"}'
        )

    monkeypatch.setattr("realbench.utils.llm_utils._generate_once", provider)
    decision = validate_user_candidate(
        allowed="Confirm the existing order.",
        conversation="agent: I am placing the order.",
        candidate="Please let me know when it is actually placed.",
        model="unused",
        model_args={},
    )
    assert json.loads(decision.content)["valid"] is True
    assert len(calls) == 1


def test_none_classification_does_not_accept_a_rejected_reply(monkeypatch):
    from realbench.user.grounding import GroundingRejected, validate_user_candidate

    monkeypatch.setattr(
        "realbench.utils.llm_utils._generate_once",
        lambda *args, **kwargs: reply(
            '{"valid":false,"reason":"Changed the price","issue_kind":"price"}'
        ),
    )
    with pytest.raises(GroundingRejected, match="Changed the price"):
        validate_user_candidate(
            allowed="Pay exactly 25.",
            conversation="",
            candidate="Pay 30 instead.",
            model="unused",
            model_args={},
        )


@pytest.mark.parametrize("kind", ["none", "unrecognized"])
def test_contradictory_or_unknown_rejection_remains_a_checker_error(monkeypatch, kind):
    from realbench.user.grounding import validate_user_candidate

    calls = []

    def provider(*args, **kwargs):
        calls.append(1)
        return reply(
            json.dumps({"valid": False, "reason": "Invalid", "issue_kind": kind})
        )

    monkeypatch.setattr("realbench.utils.llm_utils._generate_once", provider)
    with pytest.raises(UserError, match="invalid structured decision"):
        validate_user_candidate(
            allowed="Original request",
            conversation="",
            candidate="Candidate",
            model="unused",
            model_args={},
        )
    assert len(calls) == 2


def test_price_change_is_corrected_before_commit(monkeypatch):
    texts = iter(
        ["Buy six at $19.99", "Keep $25 per item; I do not know another variant."]
    )
    prompts, events = [], []

    def generate(feedback):
        prompts.append(list(feedback))
        return reply(next(texts))

    def judge(**kw):
        invalid = "Buy six at $19.99" in kw["messages"][-1].content
        return reply(
            json.dumps(
                {
                    "valid": not invalid,
                    "reason": "Original unit price is $25",
                    "issue_kind": "price",
                }
            ),
            0.05,
        )

    monkeypatch.setattr("realbench.user.grounding.generate", judge)
    result = generate_grounded_reply(
        generate_reply=generate,
        allowed="Six at $25 each",
        conversation="",
        model="unused",
        model_args={},
        is_stop=lambda m: False,
        events=events,
    )
    assert "$25" in result.content
    assert [e["valid"] for e in events] == [False, True]
    assert len(prompts[0]) == 1 and "Original unit price" in prompts[1][-1].content
    assert result.cost == pytest.approx(0.3)
    assert result.usage["prompt_tokens"] == 40


@pytest.mark.parametrize("fragment", ["###", "###ST", "###WAIT##"])
def test_malformed_control_signal_regenerates_before_grounding(monkeypatch, fragment):
    events, checked = [], []
    replies = iter([fragment, "Could you confirm that it was sent?"])

    def judge(**kwargs):
        checked.append(kwargs["messages"][-1].content)
        return reply('{"valid":true,"reason":"Asks for confirmation"}', 0.05)

    monkeypatch.setattr("realbench.user.grounding.generate", judge)
    result = generate_grounded_reply(
        generate_reply=lambda _: reply(next(replies)),
        allowed="Send the message",
        conversation="",
        model="unused",
        model_args={},
        is_stop=lambda _: False,
        events=events,
    )
    assert result.content == "Could you confirm that it was sent?"
    assert len(checked) == 1
    assert checked[0].endswith(result.content)
    assert [event["valid"] for event in events] == [False, True]
    assert "grounding_cost" not in events[0]
    assert result.cost == pytest.approx(0.25)


def test_tomorrow_conflict_reviews_audio_once_and_recovers(monkeypatch):
    events, reviews, prompts = [], [], []
    decisions = iter([False, False, True])
    monkeypatch.setattr(
        "realbench.user.grounding.generate",
        lambda **kw: reply(
            json.dumps(
                {
                    "valid": next(decisions),
                    "reason": "No same-day deadline was supplied",
                    "issue_kind": "time",
                    "heard_evidence": "tomorrow",
                }
            )
        ),
    )

    def generate(feedback):
        prompts.append(feedback.copy())
        return reply(
            "Today!" if len(prompts) < 3 else "Please continue the original task."
        )

    def recheck(evidence):
        reviews.append(evidence)
        return {
            "status": "ok",
            "original_text": "tomorrow",
            "review_text": "the moment",
        }

    result = generate_grounded_reply(
        generate_reply=generate,
        allowed="No deadline",
        conversation="agent: tomorrow",
        model="unused",
        model_args={},
        is_stop=lambda m: False,
        events=events,
        recheck=recheck,
    )
    assert result.content == "Please continue the original task."
    assert reviews == ["tomorrow"]
    assert "the moment" in prompts[1][-1].content


def test_exhaustion_is_bounded_and_keeps_all_reasons(monkeypatch):
    events = []
    monkeypatch.setattr(
        "realbench.user.grounding.generate",
        lambda **kw: reply('{"valid":false,"reason":"Changed the fixed price"}'),
    )
    with pytest.raises(UserError, match="fixed price"):
        generate_grounded_reply(
            generate_reply=lambda _: reply("wrong"),
            allowed="fixed",
            conversation="",
            model="unused",
            model_args={},
            is_stop=lambda m: False,
            events=events,
        )
    assert len(events) == 3


def test_stop_never_goes_to_grounding(monkeypatch):
    monkeypatch.setattr(
        "realbench.user.grounding.generate",
        lambda **kw: pytest.fail("STOP must bypass grounding"),
    )
    result = generate_grounded_reply(
        generate_reply=lambda _: reply("###STOP###"),
        allowed="fixed",
        conversation="",
        model="unused",
        model_args={},
        is_stop=lambda m: True,
        events=[],
    )
    assert result.content == "###STOP###"


def test_text_recovery_appends_input_once_and_never_commits_rejected_text(monkeypatch):
    from realbench.user.user_simulator import UserSimulator

    user = UserSimulator(llm="unused", instructions="Six at $25 each")
    user.scenario_constraints = "Six at $25 each"
    state = user.get_init_state()
    replies = iter(["Buy at $19.99", "Keep the original price."])
    prompts = []

    def generate(**kw):
        prompts.append(kw["messages"])
        return reply(next(replies))

    decisions = iter([False, True])
    monkeypatch.setattr("realbench.user.user_simulator.generate", generate)
    monkeypatch.setattr(
        "realbench.user.grounding.generate",
        lambda **kw: reply(
            json.dumps({"valid": next(decisions), "reason": "Keep $25"})
        ),
    )
    message, state = user.generate_next_message(reply("Proposed price"), state)
    assert [m.content for m in state.messages] == [
        "Proposed price",
        "Keep the original price.",
    ]
    assert all(
        sum(m.content == "Proposed price" for m in prompt) == 1 for prompt in prompts
    )
    assert all("UNPLAYED" not in str(m.content) for m in state.system_messages)
    assert message.cost == pytest.approx(0.4)


def test_names_do_not_trigger_audio_review(monkeypatch):
    decisions = iter([False, True])
    monkeypatch.setattr(
        "realbench.user.grounding.generate",
        lambda **kw: reply(
            json.dumps(
                {
                    "valid": next(decisions),
                    "reason": "Contact ambiguity",
                    "issue_kind": "time",
                    "heard_evidence": "Aurelia Munteanu",
                }
            )
        ),
    )
    generate_grounded_reply(
        generate_reply=lambda _: reply("Please repeat that."),
        allowed="original",
        conversation="",
        model="unused",
        model_args={},
        is_stop=lambda m: False,
        events=[],
        recheck=lambda _: pytest.fail("Name handling is deferred"),
    )


def test_grounding_uses_its_fixed_snapshot_without_an_obsolete_callback(monkeypatch):
    events, calls = [], []

    monkeypatch.setattr(
        "realbench.user.grounding.generate",
        lambda **kwargs: reply(
            json.dumps(
                {
                    "valid": True,
                    "reason": "No unsupported fact",
                    "issue_kind": "other",
                }
            )
        ),
    )

    def generate(_):
        calls.append(1)
        return reply("Please continue the original task.")

    result = generate_grounded_reply(
        generate_reply=generate,
        allowed="No deadline",
        conversation="",
        model="unused",
        model_args={},
        is_stop=lambda _: False,
        events=events,
        recheck=lambda _: pytest.fail("No rejected candidate needs audio review"),
        context_revision=52,
    )
    assert result.content == "Please continue the original task."
    assert len(calls) == 1
    assert events[0]["context_revision"] == 52
    assert "obsolete" not in events[0]


@pytest.mark.parametrize("constraints", [None, "Preserve the requested recipient."])
@pytest.mark.parametrize("empty", [None, "", "  \n"])
def test_empty_text_regenerates_before_history_commit(monkeypatch, constraints, empty):
    from realbench.user.user_simulator import UserSimulator

    user = UserSimulator(llm="unused", instructions="Send the requested email.")
    user.scenario_constraints = constraints
    state = user.get_init_state()
    outputs = iter([empty, "Please use the address already provided."])
    prompts, checks = [], []

    def generate(**kwargs):
        prompts.append(list(kwargs["messages"]))
        return reply(next(outputs))

    def judge(**kwargs):
        checks.append(kwargs["candidate"])
        return reply('{"valid":true,"reason":"Grounded","issue_kind":"none"}')

    monkeypatch.setattr("realbench.user.user_simulator.generate", generate)
    monkeypatch.setattr("realbench.user.grounding.validate_user_candidate", judge)
    result, state = user.generate_next_message(reply("Which address?"), state)
    assert [m.content for m in state.messages] == ["Which address?", result.content]
    assert all(sum(m.content == "Which address?" for m in p) == 1 for p in prompts)
    assert len(prompts) == 2
    assert checks == ([] if constraints is None else [result.content])
    assert [e["valid"] for e in user._candidate_recovery_events] == [False, True]
    assert user._candidate_recovery_events[0]["issue_kind"] == "empty_output"
    assert result.cost == pytest.approx(0.2 if constraints is None else 0.3)
    assert result.usage["prompt_tokens"] == (20 if constraints is None else 30)
    assert all("UNPLAYED" not in str(m.content) for m in state.system_messages)


def test_empty_text_exhaustion_is_bounded_and_leaves_history_untouched(monkeypatch):
    from realbench.user.grounding import EmptyUserReplyError
    from realbench.user.user_simulator import UserSimulator

    user = UserSimulator(llm="unused", instructions="Keep the current task.")
    state = user.get_init_state()
    monkeypatch.setattr(
        "realbench.user.user_simulator.generate", lambda **_: reply(None)
    )
    with pytest.raises(EmptyUserReplyError):
        user.generate_next_message(reply("A question"), state)
    assert state.messages == []
    assert len(user._candidate_recovery_events) == 3
    assert all(e["valid"] is False for e in user._candidate_recovery_events)
    assert not issubclass(EmptyUserReplyError, UserError)
    assert issubclass(EmptyUserReplyError, ValueError)


def test_tool_only_text_reply_is_valid_on_first_attempt(monkeypatch):
    from realbench.data_model.message import ToolCall
    from realbench.user.user_simulator import UserSimulator

    user = UserSimulator(llm="unused", instructions="Look up the requested contact.")
    user.scenario_constraints = "Look up the requested contact."
    call = ToolCall(id="contacts", name="Contacts__get_contacts", arguments={})
    monkeypatch.setattr(
        "realbench.user.user_simulator.generate",
        lambda **_: reply(None).model_copy(update={"tool_calls": [call]}),
    )
    monkeypatch.setattr(
        "realbench.user.grounding.validate_user_candidate",
        lambda **_: pytest.fail("Tool-only replies should not enter text grounding"),
    )
    result, state = user.generate_next_message(
        reply("Please check your contacts."), user.get_init_state()
    )
    result.validate()
    assert result.tool_calls[0].requestor == "user"
    assert state.messages[-1] is result
    assert len(user._candidate_recovery_events) == 1


@pytest.mark.parametrize("recover", [True, False])
def test_real_tool_argument_repair_never_commits_rejected_user_turn(
    monkeypatch, recover
):
    import litellm

    from realbench.environment.tool import Tool
    from realbench.user.user_simulator import UserSimulator
    from realbench.utils import llm_utils

    def lookup(name: str) -> str:
        """Look up the requested name."""
        pytest.fail("Generating a repaired request must not execute any tool")

    user = UserSimulator(
        llm="openai/mock",
        llm_args={"api_key": "mock-key"},
        instructions="Look up Ada.",
        tools=[Tool(lookup)],
    )
    state = user.get_init_state()
    calls = []

    def complete(**kwargs):
        calls.append(kwargs)
        valid = recover and len(calls) == 2
        return litellm.ModelResponse(
            choices=[
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "lookup-call",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{"name":"Ada"}'
                                    if valid
                                    else '{"name":}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            usage={"prompt_tokens": 1, "completion_tokens": 1},
        )

    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(llm_utils, "completion", complete)
    if recover:
        result, state = user.generate_next_message(reply("Please check Ada."), state)
        assert [message.content for message in state.messages] == [
            "Please check Ada.",
            None,
        ]
        assert result.tool_calls[0].requestor == "user"
        assert result.tool_calls[0].arguments == {"name": "Ada"}
        assert result.usage["prompt_tokens"] == 2
        assert result.raw_data["tool_call_retry"]["status"] == "succeeded"
        assert len(user._candidate_recovery_events) == 1
    else:
        with pytest.raises(llm_utils.LLMToolCallValidationError):
            user.generate_next_message(reply("Please check Ada."), state)
        assert state.messages == []
        assert user._candidate_recovery_events == []
    assert len(calls) == 2
    assert all(
        sum(
            message.get("content") == "Please check Ada."
            for message in call["messages"]
        )
        == 1
        for call in calls
    )
    assert all(
        "rejected" not in (message.content or "") for message in state.system_messages
    )


def test_malformed_grounding_keeps_schema_cause_and_safe_failed_outputs(monkeypatch):
    from realbench.user.grounding import GroundingCheckError
    from realbench.utils.errors import error_detail

    responses = []
    events = []

    def provider(*args, **kwargs):
        responses.append(1)
        return reply("not JSON synthetic-key https://private.invalid/?token=secret")

    monkeypatch.setattr("realbench.utils.llm_utils._generate_once", provider)
    with pytest.raises(GroundingCheckError) as caught:
        generate_grounded_reply(
            generate_reply=lambda _: reply("Please continue."),
            allowed="Current task",
            conversation="",
            model="unused",
            model_args={"api_key": "synthetic-key"},
            is_stop=lambda _: False,
            events=events,
        )
    assert len(responses) == 2 and len(events) == 1
    assert events[0]["valid"] is False and "checker_error" in events[0]
    assert events[0]["error_detail"]["operation"] == "grounding_schema"
    assert error_detail(caught.value)["cause_type"] == "LLMResponseValidationError"
    assert len(events[0]["failed_checker_responses"]) == 2
    assert "synthetic-key" not in json.dumps(events)
    assert "private.invalid" not in json.dumps(events)


def test_grounding_transport_error_is_recorded_without_changing_its_type(monkeypatch):
    events = []
    original = TimeoutError("Synthetic judge timeout")

    def fail(**kwargs):
        raise original

    monkeypatch.setattr("realbench.user.grounding.validate_user_candidate", fail)
    with pytest.raises(TimeoutError) as caught:
        generate_grounded_reply(
            generate_reply=lambda _: reply("Please continue."),
            allowed="Current task",
            conversation="",
            model="unused",
            model_args={},
            is_stop=lambda _: False,
            events=events,
        )
    assert caught.value is original
    assert len(events) == 1 and events[0]["phase"] == "grounding_request"
    assert events[0]["error_detail"]["error_type"] == "TimeoutError"
