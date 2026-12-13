"""Small error contracts shared by provider boundaries and run reporting."""

import math
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from loguru import logger


def safe_error_token(value, *, secrets=(), limit=128):
    """Accept bounded provider identifiers, excluding known credentials."""
    if (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and re.fullmatch(r"[A-Za-z0-9_.-]+", value)
        and not any(secret and secret in value for secret in secrets)
    ):
        return value
    return None


def _safe_provider_message(value, secrets):
    if not isinstance(value, str):
        return None
    for secret in secrets:
        if secret:
            value = value.replace(secret, "[REDACTED]")
    value = re.sub(r"https?://\S+|data:\S+", "[REDACTED]", value)
    value = re.sub(
        r"(?i)\b(?:bearer\s+\S+|sk-[A-Za-z0-9_-]+)"
        r"|[\"']?\b(?:api[_-]?key|token|authorization)[\"']?\s*[:=]\s*"
        r"(?:bearer\s+)?(?:\"[^\"]*\"|'[^']*'|[^\s,}]+)",
        "[REDACTED]",
        value,
    )
    return " ".join(value.split())[:300] or None


def safe_error_text(value, *, secrets=()):
    """Bound and redact optional provider diagnostics, never full request dumps."""
    return _safe_provider_message(value, secrets)


def _safe_metadata(value, *, secrets, depth=0):
    """Redact bounded provider metadata before it enters saved diagnostics."""
    if depth >= 5:
        return "[TRUNCATED]"
    if isinstance(value, str):
        return safe_error_text(value, secrets=secrets)
    if isinstance(value, dict):
        return {
            safe_error_text(str(key), secrets=secrets) or "[REDACTED]": _safe_metadata(
                item, secrets=secrets, depth=depth + 1
            )
            for key, item in list(value.items())[:50]
        }
    if isinstance(value, (list, tuple)):
        return [
            _safe_metadata(item, secrets=secrets, depth=depth + 1)
            for item in value[:50]
        ]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return safe_error_text(str(value), secrets=secrets)


def _retry_after(value):
    if not isinstance(value, str):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            date = parsedate_to_datetime(value)
            seconds = (date - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError, AttributeError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


class ProviderRequestError(RuntimeError):
    """Safe request metadata; does not imply the entire run is nonretryable.

    Construct messages and input metadata locally, never from raw requests.
    Original transport exceptions may contain credential-bearing URLs; retain
    their type via a sanitized cause at the provider boundary.
    """

    def __init__(
        self,
        message,
        *,
        provider,
        operation,
        category,
        status_code=None,
        code=None,
        request_id=None,
        retry_after_seconds=None,
        provider_message=None,
        input_metadata=None,
        retryable=None,
    ):
        super().__init__(message)
        self.provider = provider
        self.operation = operation
        self.category = category
        self.status_code = status_code
        self.code = code
        self.request_id = request_id
        self.retry_after_seconds = retry_after_seconds
        self.provider_message = provider_message
        self.input_metadata = input_metadata or {}
        self.retryable = retryable

    @classmethod
    def from_response(
        cls, response, *, provider, operation, secrets=(), input_metadata=None
    ):
        """Extract only safe public fields, never retain the response/request."""
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        nested = body.get("error")
        fields = nested if isinstance(nested, dict) else body
        raw_code = fields.get("code") or fields.get("type")
        if type(raw_code) is int:
            raw_code = str(raw_code)
        code = safe_error_token(raw_code, secrets=secrets, limit=80)
        request_id = safe_error_token(
            fields.get("request_id")
            or body.get("request_id")
            or response.headers.get("x-request-id")
            or response.headers.get("request-id"),
            secrets=secrets,
        )
        detail = f", code={code}" if code else ""
        return cls(
            f"{provider} failed (HTTP {response.status_code}{detail})",
            provider=provider,
            operation=operation,
            category="http",
            status_code=response.status_code,
            code=code,
            request_id=request_id,
            retry_after_seconds=_retry_after(response.headers.get("retry-after")),
            provider_message=_safe_provider_message(
                fields.get("message") or body.get("error"), secrets
            ),
            input_metadata=input_metadata,
        )


def error_detail(error, *, include_message=False, secrets=(), _seen=None):
    """Extract known fields, optionally adding bounded and redacted error text."""
    seen = set() if _seen is None else _seen
    detail = {"error_type": type(error).__name__}
    if id(error) in seen or len(seen) >= 4:
        return detail
    seen.add(id(error))
    if isinstance(error, ProviderRequestError):
        detail.update(
            message=safe_error_text(str(error), secrets=secrets),
            provider=error.provider,
            operation=error.operation,
            category=error.category,
            input_metadata=_safe_metadata(error.input_metadata, secrets=secrets),
        )
        for field in (
            "status_code",
            "code",
            "request_id",
            "retry_after_seconds",
            "provider_message",
            "retryable",
        ):
            value = getattr(error, field)
            if value is not None:
                detail[field] = (
                    safe_error_text(value, secrets=secrets)
                    if field == "provider_message"
                    else value
                )
    elif include_message:
        # SDK exceptions may embed full requests. Keep only sanitized text and
        # typed public identifiers, never response bodies or credentials.
        detail["message"] = safe_error_text(str(error), secrets=secrets)
        for field in ("status_code", "code", "request_id"):
            value = getattr(error, field, None)
            if field == "status_code":
                if type(value) is int:
                    detail[field] = value
            elif safe_error_token(value, secrets=secrets):
                detail[field] = value
    if error.__cause__ is not None:
        detail["cause_type"] = type(error.__cause__).__name__
        detail["cause"] = error_detail(
            error.__cause__,
            include_message=include_message,
            secrets=secrets,
            _seen=seen,
        )
    if getattr(error, "_tau_user_request_retry", None):
        detail["user_request_retry"] = error._tau_user_request_retry
    if getattr(error, "_tau_tool_call_retry", None):
        detail["tool_call_retry"] = error._tau_tool_call_retry
    if getattr(error, "_tau_cleanup_errors", None):
        detail["cleanup_errors"] = list(error._tau_cleanup_errors)
    return detail


def is_permanent_provider_error(error):
    """Honor explicit provider permanence through exceptions and saved causes.

    This ends one task's retries; unlike NonRetryableError it does not abort
    the batch. Unknown errors keep their existing retry policy.
    """
    seen = set()
    for _ in range(4):
        if error is None or id(error) in seen:
            return False
        seen.add(id(error))
        if isinstance(error, dict):
            if error.get("retryable") is False:
                return True
            error = error.get("cause")
        else:
            if isinstance(error, ProviderRequestError) and error.retryable is False:
                return True
            error = getattr(error, "__cause__", None)
    return False


def _record_cleanup_failure(primary, phase, error, records):
    detail = {"phase": phase, **error_detail(error)}
    records.append(detail)
    logger.warning("Cleanup failed at {}: {}", phase, type(error).__name__)
    if primary is not None and primary is not error:
        errors = getattr(primary, "_tau_cleanup_errors", None)
        if errors is None:
            errors = primary._tau_cleanup_errors = []
        errors.append(detail)
        primary.add_note(f"Cleanup also failed at {phase}: {type(error).__name__}")


def cleanup_steps(actions, *, primary=None, records=None, raise_errors=True):
    """Attempt every owned cleanup, preserving an already-active primary error."""
    records = [] if records is None else records
    first = primary
    for phase, action in actions:
        try:
            action()
        except BaseException as error:
            _record_cleanup_failure(first, phase, error, records)
            if first is None:
                first = error
    if primary is None and first is not None and raise_errors:
        raise first
    return records


def register_cleanup(stack, phase, action):
    """Register one ExitStack resource without masking an active setup error."""

    def exit_action(_kind, primary, _traceback):
        cleanup_steps([(phase, action)], primary=primary)
        return False

    stack.push(exit_action)


async def async_cleanup_steps(actions, *, primary=None, records=None):
    """Async counterpart; cancellation is re-raised after all cleanup attempts."""
    records = [] if records is None else records
    first = primary
    for phase, action in actions:
        try:
            await action()
        except BaseException as error:
            _record_cleanup_failure(first, phase, error, records)
            if first is None:
                first = error
    if primary is None and first is not None:
        raise first
    return records


class NonRetryableError(RuntimeError):
    """Abort the run when its configuration requires an external change."""
