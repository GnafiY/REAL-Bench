"""Private API connection snapshots shared by agent, scoring and authoring."""

import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from realbench.config import DEFAULT_API_CONFIG_DIR
from realbench.utils.env_config import (
    read_environment_files,
    resolve_env_reference,
    resolve_generation_arguments,
)
from realbench.utils.user_llm_retry import UserRequestPolicy

ROLE_PARENTS = {
    "REVIEW": "JUDGE",
    "ENV_INTERFACE": "USER",
    **dict.fromkeys(
        (
            "USER_DECISION",
            "USER_GROUNDING",
            "FOLLOWUP",
            "HIDDEN_INTENT",
            "ASR_HOTWORDS",
            "ACTIVE_REQUEST",
        ),
        "USER",
    ),
    **dict.fromkeys(
        (
            "INTENT_GT",
            "INTENT_PREDICTION",
            "INTENT_EVALUATION",
            "EXECUTION",
            "STATE_INTERACTION",
            "FEEDBACK_NUGGETS",
            "FEEDBACK_ALIGNMENT",
            "R03",
            "REPLY_JUDGE",
        ),
        "JUDGE",
    ),
}
DIAGNOSTIC_ROLES = {
    "gt": "INTENT_GT",
    "prediction": "INTENT_PREDICTION",
    "evaluation": "INTENT_EVALUATION",
    **{
        x: x.upper()
        for x in (
            "execution",
            "state_interaction",
            "feedback_nuggets",
            "feedback_alignment",
            "r03",
        )
    },
}


def safe_base_url(url: str) -> str:
    """Strip authentication and query parameters from recorded endpoints."""
    parts = urlsplit(url)
    return urlunsplit(
        (parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", "")
    )


class TextApiProfile(BaseModel):
    """Resolved connection with credentials excluded from dumps and repr."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    role: str
    inherited_from: str | None = None
    model: str
    base_url: str = Field(exclude=True, repr=False)
    api: str
    api_key: SecretStr = Field(exclude=True, repr=False)
    key_reference: str
    args: dict = Field(default_factory=dict)
    user_request_policy: UserRequestPolicy | None = None
    source: str

    @property
    def litellm_model(self) -> str:
        """Return one canonical provider/protocol prefix."""
        model = self.model.removeprefix("openai/responses/").removeprefix("openai/")
        return ("openai/responses/" if self.api == "responses" else "openai/") + model

    def arguments(self) -> dict:
        """Build ephemeral client arguments; callers must not serialize them."""
        result = dict(
            self.args, api_base=self.base_url, api_key=self.api_key.get_secret_value()
        )
        if self.user_request_policy is not None:
            result["user_request_policy"] = self.user_request_policy.model_dump()
        return result

    def public(self) -> dict:
        """Non-secret identity for provenance and cache keys."""
        result = dict(
            role=self.role,
            inherited_from=self.inherited_from,
            model=self.litellm_model,
            api=self.api,
            api_base=safe_base_url(self.base_url),
            args=self.args,
            key_reference=self.key_reference,
            source=self.source,
        )
        if self.user_request_policy is not None:
            result["user_request_policy"] = self.user_request_policy.model_dump()
        return result


class ApiConfiguration:
    """One file snapshot; no ambient environment or per-request file reads."""

    def __init__(self, directory, kind="realbench"):
        self.directory = configuration_directory(directory)
        self.kind = kind
        self.values = read_environment_files(
            [self.directory / "config.env", self.directory / f"{kind}.env"]
        )
        self._profiles = {}

    def value(self, name, default=None):
        """Resolve a selected setting, preserving safe variable-only errors."""
        if name not in self.values:
            return default
        return resolve_env_reference(self.values, name)

    def text(self, role) -> TextApiProfile:
        """Resolve a role with fixed inheritance and complete connection overrides."""
        role = role.upper()
        if role == "AGENT":
            return get_api_configuration(self.directory, "qw").backend()
        if role in self._profiles:
            return self._profiles[role]
        prefix = "REALBENCH_" + role + "_"
        parent = ROLE_PARENTS.get(role)
        connection = ("MODEL", "BASE_URL", "API_KEY", "API")
        present = [prefix + x in self.values for x in connection]
        inherited = None
        if any(present):
            if not all(present):
                raise ValueError(
                    f"Incomplete API connection for {role}: set MODEL, BASE_URL, API_KEY and API"
                )
            resolved = {x: self.value(prefix + x) for x in connection}
            if any(not x for x in resolved.values()):
                raise ValueError(f"Empty API connection setting for {role}")
            if resolved["API"] not in {"chat", "responses"}:
                raise ValueError(f"Unsupported API protocol for {role}")
            refs = re.findall(
                r"\$\{([A-Z_][A-Z0-9_]*)\}", self.values[prefix + "API_KEY"]
            )
            profile = TextApiProfile(
                role=role,
                model=resolved["MODEL"],
                base_url=resolved["BASE_URL"],
                api_key=SecretStr(resolved["API_KEY"]),
                api=resolved["API"],
                key_reference=refs[0] if refs else prefix + "API_KEY",
                source=str(self.directory / "realbench.env"),
            )
        elif parent:
            profile = self.text(parent).model_copy(
                update={
                    "role": role,
                    "inherited_from": parent,
                    "args": dict(self.text(parent).args),
                }
            )
            inherited = parent
        else:
            raise ValueError(f"Missing API connection for {role}")
        args = resolve_generation_arguments(
            self.values, prefix[:-1], profile.args, base_url=profile.base_url
        )
        if (
            profile.api == "chat"
            and profile.litellm_model.removeprefix("openai/").lower().startswith("qwen")
            and "reasoning_effort" in args
        ):
            # LiteLLM can drop this field for Qwen IDs on compatible endpoints.
            args["allowed_openai_params"] = ["reasoning_effort"]
        request_policy = None
        if role == "USER":
            try:
                request_policy = UserRequestPolicy(
                    max_retries=int(
                        self.value("REALBENCH_USER_REQUEST_MAX_RETRIES", "1")
                    ),
                    timeout_seconds=float(
                        self.value("REALBENCH_USER_REQUEST_TIMEOUT_SECONDS", "60")
                    ),
                )
            except (TypeError, ValueError):
                raise ValueError("Invalid USER request retry policy") from None
        profile = profile.model_copy(
            update={
                "args": args,
                "inherited_from": inherited,
                "user_request_policy": request_policy,
            }
        )
        self._profiles[role] = profile
        return profile

    def backend(self) -> TextApiProfile:
        """Use qw.env's backend for text agents as well as the Qwen bridge."""
        api = self.value("GAIA2_BACKEND_API", "chat")
        if api not in {"chat", "responses"}:
            raise ValueError("Unsupported API protocol for AGENT")
        values = {
            name: self.value(source)
            for name, source in (
                ("model", "GAIA2_BACKEND_MODEL"),
                ("base_url", "GAIA2_BACKEND_API_BASE"),
                ("api_key", "GAIA2_BACKEND_API_KEY"),
            )
        }
        if any(not value for value in values.values()):
            raise ValueError("Incomplete Agent connection in qw.env")
        args = {}
        effort = self.value("GAIA2_BACKEND_REASONING_EFFORT")
        if effort == "none" and api == "chat":
            # LiteLLM filters reasoning_effort for unregistered Chat model IDs.
            args["extra_body"] = {"reasoning_effort": effort}
        elif effort:
            args["reasoning_effort"] = effort
        return TextApiProfile(
            role="AGENT",
            api=api,
            args=args,
            key_reference="GAIA2_BACKEND_API_KEY",
            source=str(self.directory / "qw.env"),
            **values,
        )

    def fallback(self, role):
        """Return only an explicitly configured complete fallback connection."""
        fallback_role = role.upper() + "_FALLBACK"
        prefix = "REALBENCH_" + fallback_role + "_"
        return (
            self.text(fallback_role)
            if any(k.startswith(prefix) for k in self.values)
            else None
        )

    def agent_environment(self, *, include_realtime=True):
        """Translate qw.env roles into the existing Qwen container contract."""
        mapping = {
            "OPENAI_MODEL": "GAIA2_BACKEND_MODEL",
            "OPENAI_BASE_URL": "GAIA2_BACKEND_API_BASE",
            "OPENAI_API_KEY": "GAIA2_BACKEND_API_KEY",
            "QWEN_CODE_REASONING_EFFORT": "GAIA2_BACKEND_REASONING_EFFORT",
        }
        if include_realtime:
            mapping.update(
                QWEN_AUDIO_REALTIME_PROVIDER="QWEN_AUDIO_REALTIME_PROVIDER",
                QWEN_AUDIO_REALTIME_MODEL="QWEN_AUDIO_REALTIME_MODEL",
                QWEN_AUDIO_REALTIME_URL="QWEN_AUDIO_REALTIME_BASE_URL",
                QWEN_AUDIO_REALTIME_API_KEY="DASHSCOPE_API_KEY",
            )
        result = {}
        for target, source in mapping.items():
            value = self.value(source)
            if value:
                result[target] = value
            elif target != "QWEN_CODE_REASONING_EFFORT":
                raise ValueError(f"Missing Agent setting {source}")
        effort = result.get("QWEN_CODE_REASONING_EFFORT")
        if effort and effort not in {
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
        }:
            raise ValueError("Invalid backend reasoning effort")
        result["OPENAI_MODEL"] = result["OPENAI_MODEL"].removeprefix("openai/")
        return result

    def json_value(self, name, default=None):
        """Expand JSON string leaves safely even when references contain quotes."""
        raw = self.values.get(name)
        if raw is None:
            return default
        try:
            parsed = json.loads(raw)
        except ValueError:
            raise ValueError(f"Invalid JSON in {name}") from None

        def expand(item):
            if isinstance(item, str):
                return re.sub(
                    r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}",
                    lambda m: self.value(m[1])
                    if m[1] in self.values
                    else resolve_env_reference(self.values, m[1]),
                    item,
                )
            if isinstance(item, list):
                return [expand(x) for x in item]
            if isinstance(item, dict):
                return {k: expand(v) for k, v in item.items()}
            return item

        return expand(parsed)


@lru_cache(maxsize=32)
def _configuration_snapshot(directory: str, kind: str):
    return ApiConfiguration(directory, kind)


def get_api_configuration(directory=DEFAULT_API_CONFIG_DIR, kind="realbench"):
    """Reuse a canonical startup snapshot within a process."""
    return _configuration_snapshot(str(configuration_directory(directory)), kind)


def configuration_directory(directory=None) -> Path:
    """Resolve the shipped config directory independently of the working directory."""
    if directory is None or str(directory) == "config":
        directory = DEFAULT_API_CONFIG_DIR
    return Path(directory).expanduser().resolve()
