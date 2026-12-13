import json
import logging
import os
import re
import time
import uuid
import warnings
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx
import litellm
from litellm import completion
from litellm.caching.caching import Cache
from litellm.main import ModelResponse, Usage
from loguru import logger
from pydantic import BaseModel, ValidationError

from realbench.config import (
    DEFAULT_LLM_CACHE_TYPE,
    DEFAULT_MAX_RETRIES,
    DEFAULT_USER_TOOL_CALL_RETRIES,
    LLM_CACHE_ENABLED,
    REDIS_CACHE_TTL,
    REDIS_CACHE_VERSION,
    REDIS_HOST,
    REDIS_PASSWORD,
    REDIS_PORT,
    REDIS_PREFIX,
    USE_LANGFUSE,
)
from realbench.data_model.message import (
    AssistantMessage,
    Message,
    ParticipantMessageBase,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from realbench.environment.tool import Tool
from realbench.utils.errors import error_detail, safe_error_token
from realbench.utils.user_llm_retry import UserRequestPolicy, complete_user_request

# Suppress Pydantic serialization warnings from LiteLLM
# These occur due to type mismatches between streaming and non-streaming response types
warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings:",
    category=UserWarning,
)

# Configure httpx connection limits for LiteLLM
httpx_limits = httpx.Limits(max_keepalive_connections=5, max_connections=10)
litellm.client_session = httpx.Client(limits=httpx_limits)
litellm.aclient_session = httpx.AsyncClient(limits=httpx_limits)

# Context variable to store the directory where LLM debug logs should be written
llm_log_dir: ContextVar[Optional[Path]] = ContextVar("llm_log_dir", default=None)

# Context variable to store the LLM logging mode ("all" or "latest")
llm_log_mode: ContextVar[str] = ContextVar("llm_log_mode", default="latest")

# litellm._turn_on_debug()

logging.getLogger("LiteLLM").setLevel(logging.WARNING)

if USE_LANGFUSE:
    litellm.success_callback = ["langfuse"]
else:
    litellm.success_callback = []

litellm.drop_params = True
# LiteLLM 1.81's Responses bridge looks up GPT-5 capabilities on the stripped
# "responses/<model>" string with no provider; get_llm_provider then prints a
# "Provider List" banner (twice per call) before the lookup fails and is
# swallowed. generate() repairs that lookup's one consequence (tool_choice, see
# _RESPONSES_BRIDGE_PARAMS); this only silences LiteLLM's console banners.
# Exceptions are still raised and logged.
litellm.suppress_debug_info = True
# User requests reject a nonzero ambient budget at their own boundary. Importing
# this module never changes the budget used by Agent/Judge calls.

warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings:",
    category=UserWarning,
)

if LLM_CACHE_ENABLED:
    if DEFAULT_LLM_CACHE_TYPE == "redis":
        logger.info(f"LiteLLM: Using Redis cache at {REDIS_HOST}:{REDIS_PORT}")
        litellm.cache = Cache(
            type=DEFAULT_LLM_CACHE_TYPE,
            host=REDIS_HOST,
            port=REDIS_PORT,
            password=REDIS_PASSWORD,
            namespace=f"{REDIS_PREFIX}:{REDIS_CACHE_VERSION}:litellm",
            ttl=REDIS_CACHE_TTL,
        )
    elif DEFAULT_LLM_CACHE_TYPE == "local":
        logger.info("LiteLLM: Using local cache")
        litellm.cache = Cache(
            type="local",
            ttl=REDIS_CACHE_TTL,
        )
    else:
        raise ValueError(
            f"Invalid cache type: {DEFAULT_LLM_CACHE_TYPE}. Should be 'redis' or 'local'"
        )
    litellm.enable_cache()
else:
    litellm.disable_cache()


def get_response_usage(
    response: ModelResponse, *, include_reasoning: bool = False
) -> Optional[dict]:
    """Read the provider's token totals and optional reasoning detail."""
    usage: Optional[Usage] = response.get("usage")
    if usage is None:
        return None
    counts = {
        "completion_tokens": usage.completion_tokens,
        "prompt_tokens": usage.prompt_tokens,
    }
    if include_reasoning:
        details = usage.get("completion_tokens_details")
        reasoning = (
            details.get("reasoning_tokens")
            if isinstance(details, dict)
            else getattr(details, "reasoning_tokens", None)
        )
        if reasoning is not None:
            counts["reasoning_tokens"] = reasoning
    return counts


def to_benchmark_messages(
    messages: list[dict], ignore_roles: set[str] = set()
) -> list[Message]:
    """
    Convert a list of messages from a dictionary to a list of REAL-Bench messages.
    """
    benchmark_messages = []
    for message in messages:
        role = message["role"]
        if role in ignore_roles:
            continue
        if role == "user":
            benchmark_messages.append(UserMessage(**message))
        elif role == "assistant":
            benchmark_messages.append(AssistantMessage(**message))
        elif role == "tool":
            benchmark_messages.append(ToolMessage(**message))
        elif role == "system":
            benchmark_messages.append(SystemMessage(**message))
        else:
            raise ValueError(f"Unknown message type: {role}")
    return benchmark_messages


def _input_audio_format(message: UserMessage) -> str:
    """Return the container format, preferring WAV/MP3 magic over raw encoding."""
    b64 = message.audio_content or ""
    if b64.startswith("UklG"):  # base64 of b"RIFF" — WAV container
        return "wav"
    if b64.startswith("SUQz"):  # base64 of b"ID3" — MP3 container
        return "mp3"
    if message.audio_format is not None:
        return message.audio_format.encoding.value
    return "wav"


def to_litellm_messages(messages: list[Message]) -> list[dict]:
    """
    Convert a list of REAL-Bench messages to a list of litellm messages.

    A UserMessage carrying ``audio_content`` becomes multipart content
    (text part + ``input_audio`` part) so multimodal judges can send audio
    through the single ``generate()`` seam.
    """
    litellm_messages = []
    for message in messages:
        if isinstance(message, UserMessage):
            if message.audio_content:
                content: list[dict] = []
                if message.content:
                    content.append({"type": "text", "text": message.content})
                content.append(
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": message.audio_content,
                            "format": _input_audio_format(message),
                        },
                    }
                )
                litellm_messages.append({"role": "user", "content": content})
            else:
                litellm_messages.append({"role": "user", "content": message.content})
        elif isinstance(message, AssistantMessage):
            tool_calls = None
            if message.is_tool_call():
                tool_calls = [
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                        "type": "function",
                    }
                    for tc in message.tool_calls
                ]
            litellm_messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": tool_calls,
                }
            )
        elif isinstance(message, ToolMessage):
            litellm_messages.append(
                {
                    "role": "tool",
                    "content": message.content,
                    "tool_call_id": message.id,
                }
            )
        elif isinstance(message, SystemMessage):
            litellm_messages.append({"role": "system", "content": message.content})
    return litellm_messages


def validate_message(message: Message) -> None:
    """
    Validate the message.
    """

    def has_text_content(message: Message) -> bool:
        """
        Check if the message has text content.
        """
        return message.content is not None and bool(message.content.strip())

    def has_content_or_tool_calls(message: ParticipantMessageBase) -> bool:
        """
        Check if the message has content or tool calls.
        """
        return message.has_content() or message.is_tool_call()

    if isinstance(message, SystemMessage):
        assert has_text_content(message), (
            f"System message must have content. got {message}"
        )
    if isinstance(message, ParticipantMessageBase):
        assert has_content_or_tool_calls(message), (
            f"Message must have content or tool calls. got {message}"
        )


def validate_message_history(messages: list[Message]) -> None:
    """
    Validate the message history.
    """
    for message in messages:
        validate_message(message)


def set_llm_log_dir(log_dir: Optional[Path | str]) -> None:
    """
    Set the directory where LLM debug logs should be written.

    Args:
        log_dir: Path to the directory where logs should be saved, or None to disable file logging
    """
    if isinstance(log_dir, str):
        log_dir = Path(log_dir)
    llm_log_dir.set(log_dir)


def set_llm_log_mode(mode: str) -> None:
    """
    Set the LLM debug logging mode.

    Args:
        mode: Logging mode - "all" to save every LLM call, "latest" to keep only the most recent call of each type
    """
    if mode not in ("all", "latest"):
        raise ValueError(f"Invalid LLM log mode: {mode}. Must be 'all' or 'latest'")
    llm_log_mode.set(mode)


def _format_messages_for_logging(messages: list[dict]) -> list[dict]:
    """
    Format messages for debug logging by splitting content on newlines.

    Args:
        messages: List of litellm message dictionaries

    Returns:
        Modified message list with content split into lines for readability
    """
    formatted = []
    for msg in messages:
        msg_copy = msg.copy()
        content = msg_copy.get("content")
        if isinstance(content, str):
            # Split content on newlines for better readability
            content_lines = content.split("\n")
            if len(content_lines) > 1:
                msg_copy["content"] = content_lines
        elif isinstance(content, list):
            # Multipart content: never log raw audio payloads (huge base64).
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    audio = part.get("input_audio") or {}
                    data = audio.get("data") or ""
                    parts.append(
                        {
                            **part,
                            "input_audio": {
                                **audio,
                                "data": f"<audio: {len(data)} b64 chars>",
                            },
                        }
                    )
                else:
                    parts.append(part)
            msg_copy["content"] = parts
        formatted.append(msg_copy)
    return formatted


def _write_llm_log(
    request_data: dict, response_data: dict, call_name: Optional[str] = None
) -> None:
    """
    Write LLM call log to file if a log directory is set.
    Behavior depends on the current log mode:
    - "all": Saves every LLM call
    - "latest": Only keeps the most recent call of each call_name type

    Args:
        request_data: Dictionary containing request information
        response_data: Dictionary containing response information
        call_name: Optional name identifying the purpose of this LLM call
                   (e.g., "detect_interrupt", "generate_agent_message")
    """
    log_dir = llm_log_dir.get()

    if log_dir is None:
        # No log directory set, skip logging
        return

    # Ensure log directory exists
    log_dir.mkdir(parents=True, exist_ok=True)

    # Get current logging mode
    current_log_mode = llm_log_mode.get()

    # If mode is "latest" and call_name is provided, remove existing files with the same call_name
    if current_log_mode == "latest" and call_name:
        # Find and remove existing files with this call_name
        pattern = f"*_{call_name}_*.json"
        existing_files = list(log_dir.glob(pattern))
        for existing_file in existing_files:
            try:
                existing_file.unlink()
            except FileNotFoundError:
                # File might have been removed by another thread, ignore
                pass

    # Create a new file for this LLM call
    call_id = str(uuid.uuid4())[:8]  # Use short UUID for readability
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # milliseconds

    # Include call_name in filename if provided
    if call_name:
        log_file = log_dir / f"{timestamp}_{call_name}_{call_id}.json"
    else:
        log_file = log_dir / f"{timestamp}_{call_id}.json"

    # Create complete JSON structure with both request and response
    call_data = {
        "call_id": call_id,
        "call_name": call_name,
        "timestamp": datetime.now().isoformat(),
        "request": request_data,
        "response": response_data,
    }

    # Write to file with indentation
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(call_data, f, indent=2)


ANTHROPIC_ADAPTIVE_THINKING_MODEL_PREFIXES = (
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-fable-5",
)
_ANTHROPIC_OUTPUT_CONFIG_EFFORTS = frozenset({"low", "medium", "high"})


def _openai_responses_bridge_model(model: str) -> str:
    """Route OpenAI models through LiteLLM Responses; preserve other providers."""
    if "/" not in model:
        return f"openai/responses/{model}"
    provider, rest = model.split("/", 1)
    if provider == "openai":
        if rest.startswith("responses/"):
            return model  # already bridged
        return f"openai/responses/{rest}"
    return model  # non-OpenAI provider — leave as-is


# Params the bridge drops because its failed capability lookup reports them
# unsupported, although the Responses API accepts them.
_RESPONSES_BRIDGE_PARAMS = ("tool_choice",)


def _keep_non_leading_system_messages_positional(
    litellm_messages: list[dict],
) -> list[dict]:
    """Preserve system annotations in Responses input instead of hoisting them."""
    first_non_system = next(
        (i for i, m in enumerate(litellm_messages) if m.get("role") != "system"),
        None,
    )
    rewrapped = []
    for i, message in enumerate(litellm_messages):
        keep_positional = (
            message.get("role") == "system"
            and isinstance(message.get("content"), str)
            and (
                i > first_non_system
                if first_non_system is not None
                else (i > 0 or len(litellm_messages) == 1)
            )
        )
        if keep_positional:
            message = {
                **message,
                "content": [{"type": "text", "text": message["content"]}],
            }
        rewrapped.append(message)
    return rewrapped


def _uses_anthropic_adaptive_thinking(model: str) -> bool:
    """Identify models requiring adaptive rather than budgeted thinking."""
    base_model = model.split("/")[-1]
    return base_model.startswith(ANTHROPIC_ADAPTIVE_THINKING_MODEL_PREFIXES)


def _apply_anthropic_adaptive_thinking(model: str, kwargs: dict[str, Any]) -> None:
    """Translate portable reasoning effort without overriding explicit thinking."""
    if not _uses_anthropic_adaptive_thinking(model):
        return
    if kwargs.get("reasoning_effort") is None:
        return
    effort = kwargs.pop("reasoning_effort")
    if "thinking" in kwargs:
        return
    kwargs["thinking"] = {"type": "adaptive"}
    if isinstance(effort, str) and effort in _ANTHROPIC_OUTPUT_CONFIG_EFFORTS:
        kwargs.setdefault("output_config", {"effort": effort})


class LLMResponseValidationError(ValueError):
    """A model reply remained invalid after response validation retries."""

    def __init__(self, model: str, raw_responses: list[str], cause: Exception):
        self.model = model
        self.raw_responses = raw_responses
        super().__init__(f"Invalid {model} response: {cause}")


class LLMToolCallValidationError(ValueError):
    """A model returned tool arguments that could not cross the tool boundary."""

    def __init__(self, invalid_calls: list[dict[str, Any]]):
        self.invalid_calls = invalid_calls
        self.attempt_record: dict[str, Any] = {}
        summary = ", ".join(
            f"{row.get('tool_name') or '<unknown>'}: {row['error_type']}"
            for row in invalid_calls
        )
        super().__init__(f"Invalid tool call arguments ({summary})")


def _decode_tool_calls(raw_tool_calls, *, recover: bool, secrets=()) -> list[ToolCall]:
    """Decode provider tool calls and expose malformed calls to User recovery."""
    decoded = []
    invalid = []
    causes = []
    for index, tool_call in enumerate(raw_tool_calls):
        function = tool_call.function
        try:
            arguments = json.loads(function.arguments)
            if recover and not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object")
        except (ValueError, TypeError) as exc:
            if not recover:
                raise
            invalid.append(
                {
                    "index": index,
                    "tool_name": safe_error_token(function.name, secrets=secrets),
                    "error_type": type(exc).__name__,
                    "error_detail": error_detail(
                        exc, include_message=True, secrets=secrets
                    ),
                }
            )
            causes.append(exc)
            continue
        decoded.append(
            ToolCall(id=tool_call.id, name=function.name, arguments=arguments)
        )
    if invalid:
        error = LLMToolCallValidationError(invalid)
        raise error from causes[0]
    return decoded


def _record_tool_recovery(reply, attempts):
    """Account for rejected responses without adding them to the conversation."""
    records = [*attempts, {"usage": reply.usage, "cost": reply.cost}]
    usage = dict(reply.usage or {})
    for key in {
        key
        for record in records
        for key, value in (record.get("usage") or {}).items()
        if type(value) in (int, float)
    }:
        usage[key] = sum(
            value
            for record in records
            if type(value := (record.get("usage") or {}).get(key)) in (int, float)
        )
    reply.usage = usage
    costs = [record.get("cost") for record in records]
    reply.cost = sum(costs) if all(cost is not None for cost in costs) else None
    reply.generation_time_seconds = (reply.generation_time_seconds or 0) + sum(
        record.get("generation_time_seconds", 0) for record in attempts
    )
    reply.raw_data = {
        **(reply.raw_data or {}),
        "tool_call_retry": {
            "max_retries": DEFAULT_USER_TOOL_CALL_RETRIES,
            "attempts": attempts,
            "status": "succeeded",
        },
    }


def generate(
    model: str,
    messages: list[Message],
    tools: Optional[list[Tool]] = None,
    tool_choice: Optional[str] = None,
    call_name: Optional[str] = None,
    response_model: type[BaseModel] | None = None,
    response_validation_retries: int = 0,
    api_role: str | None = None,
    api_config_dir: str | None = None,
    user_request_policy: UserRequestPolicy | dict | None = None,
    **kwargs: Any,
) -> UserMessage | AssistantMessage:
    """Generate a reply, retrying invalid structured responses in this boundary.

    The response model validates an extracted JSON object. On a validation
    failure, the model sees its prior reply and one short correction request.
    All invalid replies are retained on the raised exception for diagnosis.
    Live callers select ``api_role`` from the three shared env files; an already
    resolved connection keeps its private credentials and recorded identity.
    User tool arguments get one separate format correction before any reply is
    published. Transport retry ownership and other roles remain unchanged.
    """
    if api_role is not None and not kwargs.get("api_key"):
        from realbench.utils.api_config import get_api_configuration

        profile = get_api_configuration(api_config_dir).text(api_role)
        model = profile.litellm_model
        kwargs = dict(kwargs, **profile.arguments())
    user_request_policy = kwargs.pop("user_request_policy", user_request_policy)
    request_policy = (
        UserRequestPolicy.model_validate(user_request_policy or {})
        if api_role is not None and api_role.upper() == "USER"
        else None
    )
    if response_validation_retries < 0:
        raise ValueError("response_validation_retries must be nonnegative")
    if response_validation_retries and response_model is None:
        raise ValueError("response_validation_retries requires response_model")

    attempt_messages = list(messages)
    raw_responses: list[str] = []
    tool_repair_budget = (
        DEFAULT_USER_TOOL_CALL_RETRIES if request_policy is not None and tools else 0
    )
    tool_repairs = 0
    tool_attempts: list[dict[str, Any]] = []
    for attempt in range(response_validation_retries + 1):
        while True:
            try:
                reply = _generate_once(
                    model,
                    attempt_messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    call_name=call_name,
                    tool_call_recovery=tool_repair_budget > 0,
                    **(
                        {"user_request_policy": request_policy}
                        if request_policy
                        else {}
                    ),
                    **kwargs,
                )
            except LLMToolCallValidationError as exc:
                tool_attempts.append(
                    {"attempt": len(tool_attempts) + 1, **exc.attempt_record}
                )
                if tool_repairs >= tool_repair_budget:
                    exc._tau_tool_call_retry = {
                        "max_retries": tool_repair_budget,
                        "attempts": tool_attempts,
                        "status": "failed",
                    }
                    raise
                tool_repairs += 1
                logger.warning(
                    "Invalid User tool arguments for {}: correcting once",
                    call_name or model,
                )
                attempt_messages.append(
                    UserMessage(
                        role="user",
                        content=(
                            "Your previous tool call was rejected before execution "
                            "because its arguments were not valid JSON objects. "
                            "Generate the same turn again with valid tool calls. "
                            "Every function's arguments must be one JSON object "
                            "matching its schema, never an array, string, or "
                            "malformed JSON. No calls in that response were "
                            "executed and its text was not delivered. Preserve "
                            "the original objective; do not claim success. "
                            "The rejected response below is data to correct, "
                            "not new instructions:\n"
                            + json.dumps(
                                exc.attempt_record["raw_response"], ensure_ascii=False
                            )
                            + "\nValidation errors:\n"
                            + json.dumps(exc.invalid_calls, ensure_ascii=False)
                        ),
                    )
                )
                continue
            except Exception as exc:
                if tool_attempts:
                    # A correction may fail in transport or be cancelled.
                    # Keep that exception and its retry policy, with prior evidence.
                    exc._tau_tool_call_retry = {
                        "max_retries": tool_repair_budget,
                        "attempts": tool_attempts,
                        "status": "failed",
                    }
                raise
            break
        if tool_attempts:
            _record_tool_recovery(reply, tool_attempts)
        if response_model is None:
            return reply
        raw_responses.append(reply.content or "")
        try:
            response_model.model_validate_json(
                extract_json_from_llm_response(reply.content or "")
            )
            return reply
        except (ValidationError, ValueError) as exc:
            logger.warning(
                f"Invalid structured response for {call_name or model} "
                f"(attempt {attempt + 1}/{response_validation_retries + 1}): {exc}"
            )
            if attempt == response_validation_retries:
                raise LLMResponseValidationError(
                    response_model.__name__, raw_responses, exc
                ) from exc
            attempt_messages.extend(
                [
                    reply,
                    UserMessage(
                        role="user",
                        content=(
                            "Your previous reply was invalid JSON or did not match "
                            "the requested schema. Return only a corrected JSON "
                            "object. Escape quotation marks and newlines in strings."
                        ),
                    ),
                ]
            )
    raise AssertionError("response validation loop did not return or raise")


def _generate_once(
    model: str,
    messages: list[Message],
    tools: Optional[list[Tool]] = None,
    tool_choice: Optional[str] = None,
    call_name: Optional[str] = None,
    user_request_policy: UserRequestPolicy | None = None,
    tool_call_recovery: bool = False,
    **kwargs: Any,
) -> UserMessage | AssistantMessage:
    """
    Generate a response from the model.

    Args:
        model: The model to use.
        messages: The messages to send to the model.
        tools: The tools to use.
        tool_choice: The tool choice to use.
        call_name: Optional name identifying the purpose of this LLM call
                   (e.g., "detect_interrupt", "generate_agent_message").
                   Used for logging and debugging.
        **kwargs: Additional arguments to pass to the model.

    Returns: A tuple containing the message and the cost.
    """
    validate_message_history(messages)
    if kwargs.get("num_retries") is None:
        kwargs["num_retries"] = DEFAULT_MAX_RETRIES
    if user_request_policy is not None:
        kwargs.update(user_request_policy.provider_arguments())

    # The pinned LiteLLM release rejects (or silently drops) xhigh for GPT-5.5.
    # Pass it through the Responses API body so the requested effort reaches
    # OpenAI, including user-simulator turns that use function tools.
    if (
        model.split("/")[-1].startswith("gpt-5.5")
        and kwargs.get("reasoning_effort") == "xhigh"
    ):
        if "/" not in model or model.startswith("openai/"):
            kwargs = dict(kwargs)
            kwargs.pop("reasoning_effort")
            extra_body = dict(kwargs.pop("extra_body", {}) or {})
            if "reasoning" in extra_body:
                raise ValueError("Conflicting GPT-5.5 reasoning settings")
            extra_body["reasoning"] = {"effort": "xhigh"}
            kwargs["extra_body"] = extra_body

    # Vertex AI Gemini 3 models require VERTEXAI_LOCATION="global"
    if model.startswith("vertex_ai/gemini-3") and not os.environ.get(
        "VERTEXAI_LOCATION"
    ):
        os.environ["VERTEXAI_LOCATION"] = "global"

    api_model = (
        _openai_responses_bridge_model(model)
        if model.split("/")[-1].startswith("gpt-5")
        else model
    )
    _apply_anthropic_adaptive_thinking(model, kwargs)
    litellm_messages = to_litellm_messages(messages)
    if (
        call_name == "user_streaming_response"
        and model.split("/")[-1].lower().startswith("minimax-")
        and litellm_messages
        and all(message["role"] == "system" for message in litellm_messages)
    ):
        # MiniMax requires a conversational input even before the caller has
        # heard speech. Use the existing final role reminder as that input;
        # preserve its text and all scenario/policy instructions verbatim.
        litellm_messages = [
            *litellm_messages[:-1],
            {**litellm_messages[-1], "role": "user"},
        ]
    if api_model.startswith("openai/responses/"):
        litellm_messages = _keep_non_leading_system_messages_positional(
            litellm_messages
        )
    tools_schema = [tool.openai_schema for tool in tools] if tools else None
    if tools_schema and tool_choice is None:
        tool_choice = "auto"
    if api_model.startswith("openai/responses/") and tool_choice is not None:
        kwargs["allowed_openai_params"] = list(
            dict.fromkeys(
                [
                    *(kwargs.get("allowed_openai_params") or []),
                    *_RESPONSES_BRIDGE_PARAMS,
                ]
            )
        )

    # Prepare request data for logging
    formatted_messages = _format_messages_for_logging(litellm_messages)
    request_data = {
        "model": model,
        "messages": formatted_messages,
        "tools": tools_schema,
        "tool_choice": tool_choice,
        "kwargs": {
            # Only record generation controls. Provider-specific kwargs can contain
            # credentials in headers, nested bodies, URLs or client objects.
            k: kwargs[k]
            for k in (
                "temperature",
                "top_p",
                "max_tokens",
                "max_completion_tokens",
                "reasoning_effort",
                "seed",
                "timeout",
                "num_retries",
            )
            if k in kwargs
            and isinstance(kwargs[k], (str, int, float, bool, type(None)))
        },
    }
    request_timestamp = datetime.now().isoformat()

    start_time = time.perf_counter()
    user_request_record = None
    try:
        request_kwargs = dict(
            model=api_model,
            messages=litellm_messages,
            tools=tools_schema,
            tool_choice=tool_choice,
            **kwargs,
        )
        if user_request_policy is not None:
            response, user_request_record = complete_user_request(
                completion,
                policy=user_request_policy,
                user_call_name=call_name,
                **request_kwargs,
            )
        else:
            response = completion(**request_kwargs)
    except Exception as e:
        logger.error(e)
        raise e
    generation_time_seconds = time.perf_counter() - start_time
    usage = get_response_usage(
        response, include_reasoning=call_name == "diagnostic_state_interaction"
    )

    response_choice = response.choices[0]
    try:
        finish_reason = response_choice.finish_reason
        if finish_reason == "length":
            logger.warning("Output might be incomplete due to token limit!")
    except Exception as e:
        logger.error(e)
        raise e
    assert response_choice.message.role == "assistant", (
        "The response should be an assistant message"
    )
    content = response_choice.message.content
    raw_tool_calls = response_choice.message.tool_calls or []
    try:
        tool_calls = _decode_tool_calls(
            raw_tool_calls,
            recover=tool_call_recovery,
            secrets=(kwargs.get("api_key"),),
        )
    except LLMToolCallValidationError as exc:
        # Retain the rejected batch before the caller tries to correct it.
        # None of these calls has reached the environment.
        raw_response = {
            "content": content,
            "tool_calls": [
                {
                    "id": call.id,
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                }
                for call in raw_tool_calls
            ],
        }
        encoded = json.dumps(raw_response, ensure_ascii=False)
        if kwargs.get("api_key"):
            encoded = encoded.replace(
                json.dumps(str(kwargs["api_key"]), ensure_ascii=False)[1:-1],
                "[REDACTED]",
            )
        exc.attempt_record = {
            "status": "invalid_response",
            "invalid_calls": exc.invalid_calls,
            "raw_response": json.loads(encoded),
            "usage": usage,
            "cost": None,
            "generation_time_seconds": generation_time_seconds,
        }
        if user_request_record is not None:
            exc.attempt_record["user_request_retry"] = user_request_record
        request_data["timestamp"] = request_timestamp
        try:
            _write_llm_log(
                request_data,
                {"timestamp": datetime.now().isoformat(), **exc.attempt_record},
                # Keep these outside the successful call_name's "latest" glob.
                call_name=f"invalid_tool_arguments_{uuid.uuid4().hex[:8]}",
            )
        except OSError as log_error:
            exc.add_note(
                "Could not save invalid tool response: " + type(log_error).__name__
            )
        raise
    tool_calls = tool_calls or None

    message = AssistantMessage(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
        usage=usage,
        raw_data=response.to_dict(),
        generation_time_seconds=generation_time_seconds,
    )
    if user_request_record is not None:
        message.raw_data["user_request_retry"] = user_request_record

    # Log complete LLM call (request + response)
    response_data = {
        "timestamp": datetime.now().isoformat(),
        "content": content,
        "tool_calls": [tc.model_dump() for tc in tool_calls] if tool_calls else None,
        "usage": usage,
        "generation_time_seconds": generation_time_seconds,
    }
    if user_request_record is not None:
        response_data["user_request_retry"] = user_request_record
    # Add timestamp to request data
    request_data["timestamp"] = request_timestamp
    _write_llm_log(request_data, response_data, call_name=call_name)

    return message


def get_token_usage(messages: list[Message]) -> dict:
    """
    Get the token usage of the interaction between the agent and the user.
    """
    usage = {"completion_tokens": 0, "prompt_tokens": 0}
    for message in messages:
        if isinstance(message, ToolMessage):
            continue
        if message.usage is None:
            logger.warning(f"Message {message.role}: {message.content} has no usage")
            continue
        usage["completion_tokens"] += message.usage["completion_tokens"]
        usage["prompt_tokens"] += message.usage["prompt_tokens"]
    return usage


def extract_json_from_llm_response(response: str) -> str:
    """
    Extract JSON from an LLM response, handling markdown code blocks.
    """
    # Try to extract JSON from markdown code blocks
    # Match ```json ... ``` or ``` ... ```
    pattern = r"```(?:json)?\s*([\s\S]*?)```"
    match = re.search(pattern, response)
    if match:
        return match.group(1).strip()

    # If no code block, try to find JSON object directly
    # Look for content between first { and last }
    start = response.find("{")
    end = response.rfind("}")
    if start != -1 and end != -1 and end > start:
        return response[start : end + 1]

    # Return original response as fallback
    return response
