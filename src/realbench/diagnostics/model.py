"""Cached, auditable model requests through REAL-Bench's existing provider abstraction."""

import asyncio
import json
import logging
import threading
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from realbench.diagnostics.intent.io import canonical, digest, write_json
from realbench.diagnostics.intent.types import InvalidJsonResponseError
from realbench.utils.errors import error_detail

logger = logging.getLogger(__name__)

_request_guard = ContextVar("diagnostic_request_guard", default=None)


class _RequestGuard:
    """Fence late synchronous responses after their async caller has expired."""

    def __init__(self, *, deferred=False):
        self.lock = threading.RLock()
        self.expired = False
        self.records = {}
        self.deferred = deferred
        self.pending = {}

    def check(self):
        if self.expired:
            raise TimeoutError("Diagnostic request expired; late result discarded")

    def write(self, path, row, *, attempt=False):
        with self.lock:
            self.check()
            if self.deferred and not attempt:
                self.pending[path] = row
                return
            write_json(path, row)
            if attempt:
                self.records[path] = row

    def commit(self):
        """Publish a successful cache only after the async caller accepts it."""
        with self.lock:
            self.check()
            for path, row in self.pending.items():
                write_json(path, row)
            self.pending.clear()

    def record_failure(self, path, row, primary):
        """A failure to write audit evidence must not replace the request error."""
        try:
            self.write(path, row, attempt=True)
        except OSError as error:
            primary.add_note(
                "Diagnostic failure recording also failed: " + type(error).__name__
            )
            logger.warning(
                "Could not save diagnostic failure: %s", type(error).__name__
            )

    def expire(self):
        with self.lock:
            self.expired = True
            self.pending.clear()
            for path, row in self.records.items():
                try:
                    write_json(
                        path,
                        row
                        | {
                            "status": "expired",
                            "reason": "outer_deadline_or_cancellation",
                        },
                    )
                except OSError:
                    logger.warning(
                        "Could not save expired diagnostic attempt: %s", path.name
                    )

    def discard(self):
        """Fence a completed failed request without relabeling its audit record."""
        with self.lock:
            self.expired = True
            self.pending.clear()


def _is_timeout_error(error: BaseException) -> bool:
    """Recognize timeout wrappers without retrying unrelated provider errors."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (TimeoutError, asyncio.TimeoutError)):
            return True
        name = type(current).__name__.lower()
        if "timeout" in name or "timedout" in name:
            return True
        current = current.__cause__ or current.__context__
    return False


def _is_structured_output_unsupported(error: BaseException) -> bool:
    """Recognize provider capability errors for the optional JSON Schema mode."""
    text = str(error).lower()
    mentions_format = "response_format" in text or "json_schema" in text
    mentions_support = any(
        token in text
        for token in (
            "unsupported",
            "not support",
            "not allowed",
            "invalid parameter",
            "unavailable",
            "not available",
        )
    )
    return mentions_format and mentions_support


def _dashscope_intent_schema(node):
    """Adapt constraints for DashScope's decoder while retaining the local schema."""
    if isinstance(node, list):
        return [_dashscope_intent_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    result = {key: _dashscope_intent_schema(value) for key, value in node.items()}
    if result.get("type") == "array":
        result.pop("uniqueItems", None)
    elif result.get("type") == "string" and result.get("pattern") == r"\S":
        # DashScope's decoder applies this as a full match, emitting one character.
        # The original nonblank check still applies during local validation.
        result.pop("pattern")
    return result


class RequestBudget:
    """Count requests and stop closed work; ``None`` removes the count cap."""

    def __init__(self, maximum: int | None):
        self.maximum, self.used = maximum, 0
        self.lock = threading.Lock()
        self.closed = False

    def take(self):
        with self.lock:
            if self.closed:
                raise RuntimeError("Diagnostic request budget closed")
            if self.maximum is not None and self.used >= self.maximum:
                raise RuntimeError("Diagnostic request budget exhausted")
            self.used += 1

    def close(self):
        """Prevent new requests after a scoring worker stops or times out."""
        with self.lock:
            self.closed = True


class DiagnosticJsonModel:
    """Fresh model history per request with content-addressed successful replay."""

    TIMEOUT_RETRIES = 1
    OUTER_TIMEOUT_GRACE_SECONDS = 5.0

    def __init__(self, config, role, directory: Path, budget, request_semaphore=None):
        self.config, self.role, self.directory, self.budget = (
            config,
            role,
            directory,
            budget,
        )
        self._inflight = {}
        self._inflight_lock = threading.Lock()
        self._background_tasks = set()
        self.request_semaphore = request_semaphore

    def cache_path(self, prompt, schema):
        """Return the content-addressed cache path for one request."""
        profile = self.config.profile(self.role)
        response_format = self._response_format(schema, profile)
        identity = digest(
            {
                "prompt": prompt,
                "schema": schema,
                "response_format": response_format,
                "profile": profile.model_dump(),
                "implementation": "realbench-json/3",
            }
        )
        return self.directory / (identity + ".json")

    def _response_format(self, schema, profile):
        """Select a transport format without changing semantic scoring code."""
        mode = profile.structured_output
        if not schema or mode == "json_object":
            return {"type": "json_object"}
        host = urlsplit(profile.api_base or "").hostname or ""
        dashscope = host in {
            "dashscope.aliyuncs.com",
            "dashscope-intl.aliyuncs.com",
        } or (host.endswith(".maas.aliyuncs.com"))
        dashscope_intent = dashscope and self.role in {"gt", "prediction"}
        if (
            mode == "json_schema"
            or self.role == "state_interaction"
            or dashscope_intent
        ):
            if dashscope_intent:
                schema = _dashscope_intent_schema(schema)
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": "state_interpretation"
                    if self.role == "state_interaction"
                    else "diagnostic_response",
                    "strict": True,
                    "schema": schema,
                },
            }
        return {"type": "json_object"}

    def cache_exists(self, prompt, schema):
        """Whether a valid cached response file exists for one request."""
        return self.cache_path(prompt, schema).is_file()

    def _complete_once(self, prompt, schema, *, validate=None, bounded_options=None):
        from realbench.data_model.message import UserMessage
        from realbench.utils.llm_utils import extract_json_from_llm_response, generate

        if len(prompt) > self.config.max_characters:
            raise ValueError("diagnostic_input_too_long")
        profile = self.config.profile(self.role)
        response_format = self._response_format(schema, profile)
        if bounded_options is not None:
            # One transport request per caller-owned attempt. Local validation
            # remains authoritative even without provider JSON Schema support.
            response_format = {"type": "json_object"}
        path = self.cache_path(prompt, schema)
        identity = path.stem
        if path.exists():
            row = json.loads(path.read_text())
            if row.get("identity") == identity and row.get("output_sha256") == digest(
                row.get("output")
            ):
                if validate is not None:
                    validate(row["output"])
                return row["output"]
        args = profile.arguments()
        args.setdefault("timeout", self.config.timeout_seconds)
        if bounded_options is not None:
            args.update(bounded_options, num_retries=0, response_validation_retries=0)
        # The diagnostic transport chooses this value centrally. A provider
        # profile must not accidentally pass a second response_format argument.
        args.pop("response_format", None)
        if self.role in {
            "state_interaction",
            "feedback_nuggets",
            "feedback_alignment",
            "r03",
        }:
            args.update(num_retries=0, response_validation_retries=0)
        content = (
            prompt + "\nOutput JSON schema:\n" + canonical(schema) if schema else prompt
        )
        if (
            self.role in {"feedback_nuggets", "feedback_alignment"}
            and len(content) > self.config.max_characters
        ):
            raise ValueError("diagnostic_input_too_long")
        guard = _request_guard.get() or _RequestGuard()
        response = None
        for transport_attempt in range(2):
            guard.check()
            self.budget.take()
            attempt_path = (
                self.directory / "attempts" / (identity + "_" + uuid4().hex + ".json")
            )
            attempt = {
                "identity": identity,
                "role": self.role,
                "status": "started",
                "transport_attempt": transport_attempt + 1,
                "response_format": response_format,
            }
            if self.role in {"feedback_nuggets", "feedback_alignment"}:
                attempt.update(
                    prompt=prompt, schema=schema, profile=profile.model_dump()
                )
            guard.write(attempt_path, attempt, attempt=True)
            try:
                response = generate(
                    api_role="JUDGE",
                    model=profile.model,
                    messages=[UserMessage(role="user", content=content)],
                    call_name="diagnostic_" + self.role,
                    response_format=response_format,
                    **args,
                )
            except Exception as exc:
                guard.record_failure(
                    attempt_path,
                    attempt
                    | {
                        "status": "provider_error",
                        "reason": type(exc).__name__,
                        "error_detail": error_detail(
                            exc, include_message=True, secrets=(args.get("api_key"),)
                        ),
                    },
                    exc,
                )
                if (
                    transport_attempt
                    or response_format["type"] != "json_schema"
                    or not _is_structured_output_unsupported(exc)
                ):
                    raise
                logger.warning(
                    "Diagnostic %s provider rejected JSON Schema; falling back to JSON object",
                    self.role,
                )
                response_format = {"type": "json_object"}
                continue
            attempt.update(
                status="responded",
                raw_response=response.content,
                usage=response.usage,
                cost=response.cost,
            )
            if isinstance(attempt["raw_response"], str) and args.get("api_key"):
                attempt["raw_response"] = attempt["raw_response"].replace(
                    str(args["api_key"]), "[REDACTED]"
                )
            guard.write(attempt_path, attempt, attempt=True)
            break
        raw = response.content or ""
        try:
            raw = extract_json_from_llm_response(raw)
            json.loads(raw)
            if validate is not None:
                validate(raw)
        except Exception as exc:
            if self.role in {"feedback_nuggets", "feedback_alignment"}:
                # Let the feedback boundary repair actual invalid output only.
                # Preserve the original exception type and existing audit record.
                exc._tau_feedback_validation_detail = error_detail(
                    exc, include_message=True, secrets=(args.get("api_key"),)
                )
                exc._tau_feedback_invalid_output = (
                    raw.replace(str(args["api_key"]), "[REDACTED]")
                    if args.get("api_key")
                    else raw
                )
            guard.record_failure(
                attempt_path,
                attempt
                | {
                    "status": "invalid_response",
                    "reason": type(exc).__name__,
                    "error_detail": error_detail(
                        exc, include_message=True, secrets=(args.get("api_key"),)
                    ),
                },
                exc,
            )
            if self.role in {"gt", "prediction", "evaluation"} and isinstance(
                exc, json.JSONDecodeError
            ):
                # Intent owns the bounded syntax/schema repair loop. Preserve
                # failed-attempt logging and never cache the malformed output.
                invalid = (
                    raw.replace(str(args["api_key"]), "[REDACTED]")
                    if args.get("api_key")
                    else raw
                )
                raise InvalidJsonResponseError(invalid) from exc
            raise
        guard.write(
            path,
            {
                "identity": identity,
                "role": self.role,
                **(
                    {
                        "prompt": prompt,
                        "schema": schema,
                        "profile": profile.model_dump(),
                    }
                    if self.role != "state_interaction"
                    else {"raw_response_characters": len(response.content or "")}
                ),
                "output": raw,
                "output_sha256": digest(raw),
                "usage": response.usage,
                "cost": response.cost,
            },
        )
        guard.write(attempt_path, attempt | {"status": "completed"}, attempt=True)
        return raw

    def complete_sync(self, prompt, schema, *, validate=None):
        """Run one diagnostic request, retrying a provider timeout once."""
        attempts = 1 if self.role == "state_interaction" else self.TIMEOUT_RETRIES + 1
        for attempt in range(attempts):
            try:
                return self._complete_once(prompt, schema, validate=validate)
            except Exception as exc:
                if attempt >= attempts - 1 or not _is_timeout_error(exc):
                    raise
                logger.warning(
                    "Diagnostic %s request timed out; retrying once (%d/%d)",
                    self.role,
                    attempt + 1,
                    self.TIMEOUT_RETRIES,
                )

    def complete_bounded_sync(
        self, prompt, schema, *, timeout_seconds, max_output_tokens, validate=None
    ):
        """One bounded attempt, with no nested retries or late cache publication.

        A provider that ignores its deadline cannot block scoring or process
        exit. Its daemon worker is fenced from publishing a late result. Retry
        policy belongs to the caller; an expired attempt is never retried while
        its transport may still be running.
        """
        from queue import Empty, Queue

        guard = _RequestGuard(deferred=True)
        outcome = Queue(maxsize=1)

        def run():
            token = _request_guard.set(guard)
            try:
                result = self._complete_once(
                    prompt,
                    schema,
                    validate=validate,
                    bounded_options={
                        # Leave transport teardown time before the outer
                        # deadline so a finished timeout can safely retry.
                        "timeout": max(
                            0.001, timeout_seconds - min(5.0, timeout_seconds * 0.05)
                        ),
                        "max_tokens": max_output_tokens,
                    },
                )
                outcome.put((result, None))
            except BaseException as exc:
                outcome.put((None, exc))
            finally:
                _request_guard.reset(token)

        threading.Thread(target=run, daemon=True, name="diagnostic-bounded").start()
        try:
            result, error = outcome.get(timeout=timeout_seconds)
        except Empty:
            guard.expire()
            error = TimeoutError("Diagnostic outer deadline; late result discarded")
            error.transport_still_running = True
            raise error from None
        if error is not None:
            # The worker completed with this error. Preserve its provider_error
            # or invalid_response attempt record; expire() is only for a request
            # that outlived the caller's deadline.
            guard.discard()
            raise error
        guard.commit()
        return result

    async def complete(self, prompt, schema):
        """Bound execution after admission; late workers retain their API slot."""
        timeout = (
            self.config.profile(self.role).args.get(
                "timeout", self.config.timeout_seconds
            )
            + self.OUTER_TIMEOUT_GRACE_SECONDS
        )
        identity = str(self.cache_path(prompt, schema))
        for attempt in range(self.TIMEOUT_RETRIES + 1):
            with self._inflight_lock:
                if identity in self._inflight:
                    raise TimeoutError("Previous diagnostic request is still running")
            slots = self.request_semaphore
            if slots is not None:
                await slots.acquire()
            guard = _RequestGuard(deferred=True)
            try:
                with self._inflight_lock:
                    if identity in self._inflight:
                        raise TimeoutError(
                            "Previous diagnostic request is still running"
                        )
                    self._inflight[identity] = guard

                def run():
                    token = _request_guard.set(guard)
                    try:
                        guard.check()
                        return self._complete_once(prompt, schema)
                    finally:
                        _request_guard.reset(token)
                        with self._inflight_lock:
                            if self._inflight.get(identity) is guard:
                                del self._inflight[identity]

                task = asyncio.create_task(asyncio.to_thread(run))
            except BaseException:
                if slots is not None:
                    slots.release()
                with self._inflight_lock:
                    if self._inflight.get(identity) is guard:
                        del self._inflight[identity]
                raise
            self._background_tasks.add(task)

            def settled(done):
                self._background_tasks.discard(done)
                if slots is not None:
                    slots.release()
                if not done.cancelled():
                    done.exception()  # Consume a discarded late exception.

            task.add_done_callback(settled)
            try:
                done, _ = await asyncio.wait({task}, timeout=timeout)
                if not done:
                    guard.expire()
                    raise TimeoutError(
                        "Diagnostic deadline exceeded; request still running, no overlapping retry"
                    )
                result = task.result()
                guard.commit()
                return result
            except asyncio.CancelledError:
                guard.expire()
                raise
            except Exception as exc:
                if (
                    guard.expired
                    or attempt >= self.TIMEOUT_RETRIES
                    or not _is_timeout_error(exc)
                ):
                    raise
                logger.warning(
                    "Diagnostic %s request exceeded %.1fs; retrying once (%d/%d)",
                    self.role,
                    timeout,
                    attempt + 1,
                    self.TIMEOUT_RETRIES,
                )

    def judge(self, prompt):
        value = json.loads(
            self.complete_sync(
                prompt,
                {
                    "type": "object",
                    "properties": {
                        "passed": {"type": ["boolean", "null"]},
                        "reason": {"type": "string"},
                    },
                    "required": ["passed", "reason"],
                },
            )
        )
        if value.get("passed") is not None and type(value["passed"]) is not bool:
            raise ValueError("Diagnostic judge requires boolean or null")
        return value

    def text_engine(self, messages, **kwargs):
        """Preserve native checker prompts and their exact response parser."""
        from realbench.data_model.message import (
            AssistantMessage,
            SystemMessage,
            UserMessage,
        )
        from realbench.utils.llm_utils import generate

        profile = self.config.profile(self.role)
        identity = digest(
            {
                "messages": messages,
                "profile": profile.model_dump(),
                "implementation": "realbench-native-are/1",
            }
        )
        path = self.directory / (identity + ".json")
        if path.exists():
            row = json.loads(path.read_text())
            if row.get("identity") == identity and row.get("output_sha256") == digest(
                row.get("output")
            ):
                return row["output"], None
        if len(canonical(messages)) > self.config.max_characters:
            raise ValueError("diagnostic_input_too_long")
        self.budget.take()
        types = {
            "system": SystemMessage,
            "user": UserMessage,
            "assistant": AssistantMessage,
        }
        args = profile.arguments()
        args.setdefault("timeout", self.config.timeout_seconds)
        guard = _request_guard.get() or _RequestGuard()
        attempt_path = (
            self.directory / "attempts" / (identity + "_" + uuid4().hex + ".json")
        )
        attempt = {
            "identity": identity,
            "role": self.role,
            "status": "started",
            "transport_attempt": 1,
        }
        guard.write(attempt_path, attempt, attempt=True)
        try:
            response = generate(
                api_role="JUDGE",
                model=profile.model,
                messages=[types[m["role"]](**m) for m in messages],
                call_name="diagnostic_native_execution",
                **args,
            )
        except Exception as exc:
            guard.record_failure(
                attempt_path,
                attempt
                | {
                    "status": "provider_error",
                    "reason": type(exc).__name__,
                    "error_detail": error_detail(
                        exc, include_message=True, secrets=(args.get("api_key"),)
                    ),
                },
                exc,
            )
            raise
        output = response.content
        if not isinstance(output, str) or not output.strip():
            error = ValueError("empty_native_checker_response")
            guard.record_failure(
                attempt_path,
                attempt
                | {
                    "status": "invalid_response",
                    "error_detail": error_detail(error, include_message=True),
                },
                error,
            )
            raise error
        guard.write(
            path,
            {
                "identity": identity,
                "messages": messages,
                "profile": profile.model_dump(),
                "output": output,
                "output_sha256": digest(output),
                "usage": response.usage,
                "cost": response.cost,
            },
        )
        guard.write(
            attempt_path,
            attempt
            | {"status": "completed", "usage": response.usage, "cost": response.cost},
            attempt=True,
        )
        return output, None
