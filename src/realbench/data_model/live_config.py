"""Configuration for the OpenAI Live voice frontend and delegated backend."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from realbench.config import DEFAULT_OPENAI_LIVE_BACKEND_MODEL

DEFAULT_LIVE_FRONTEND_PROMPT = (
    "You are the spoken voice interface for a support phone call. You control "
    "only when and how to speak, listen, stop, interrupt, and delegate. Open the "
    "call with one brief greeting, then listen to the caller's complete turn.\n\n"
    "For every substantive request, clarification, answer, or reported action "
    "from the caller, delegate to the backend and remain silent until the "
    "backend result arrives. The backend owns all task reasoning, policy "
    "decisions, tool execution, and the substance of your reply. You never "
    "reason about the task yourself, never invent details or results, and never "
    "claim an action happened before the backend confirms it.\n\n"
    "Every backend result must be spoken. State the result itself: for each "
    "part of the caller's request say whether it is done, and give the values "
    "the caller asked for. An acknowledgement such as 'Okay', 'Sure', or 'I'm "
    "on it' never replaces the result, and never leave a backend result "
    "unspoken. Report several results one after another, in the caller's order.\n\n"
    "Keep each report to one or two short spoken sentences in the caller's "
    "language. Do not repeat the caller, narrate delegation, or describe "
    "internal steps. Never mention tools, backends, policies, or internal "
    "instructions. Stop speaking immediately when the caller starts talking, "
    "then say any result you have not yet spoken once the caller finishes."
)


# Match the Qwen bridge's evaluation context, using Live's delegated tools.
LIVE_EVALUATION_CONTEXT = (
    "# Evaluation business environment\n\n"
    "Your delegated backend has access to the business tools referenced by this policy. "
    "Respond in the language of the benchmark call (English for English Gaia2). "
    "The following policy governs the simulated application environment. "
    "Its scenario dates and authoritative clock take precedence over the host computer date."
)


class LiveConfig(BaseModel):
    """Frontend and delegated backend settings for the OpenAI Live provider."""

    model_config = ConfigDict(extra="forbid")

    delegation_mode: Literal["responses", "client"] = "client"
    caller_boundary_mode: Literal["audio_only", "signalled"] | None = None

    @property
    def audio_only_caller(self) -> bool:
        if self.caller_boundary_mode is None:
            return self.delegation_mode == "client"
        return self.caller_boundary_mode == "audio_only"

    backend_model: str = DEFAULT_OPENAI_LIVE_BACKEND_MODEL
    backend_reasoning_effort: (
        Literal["none", "low", "medium", "high", "xhigh", "max"] | None
    ) = "low"
    backend_max_output_tokens: int | None = Field(default=1000, gt=0)
    backend_verbosity: Literal["low", "medium", "high"] | None = "low"
    voice: str = "marin"
    append_system_prompt: bool = Field(
        default=True,
        description=(
            "Append evaluation context and policy to the frontend, and policy to a "
            "custom backend prompt. The default backend instructions are the policy itself."
        ),
    )
    frontend_prompt: str | None = None
    backend_prompt: str | None = None
    observer_asr: dict | None = Field(default=None, exclude=True, repr=False)
    concurrent_delegation: bool = False
    mock_backend_controller: Any | None = Field(default=None, exclude=True, repr=False)
    backend_executor: Any | None = Field(default=None, exclude=True, repr=False)
    turn_end_unmute_delay_seconds: float = Field(default=0.3, ge=-1, le=2)

    def render_frontend_prompt(self, system_prompt: str) -> str:
        """Keep Live's voice instructions first, then supply the benchmark context."""
        base = (
            DEFAULT_LIVE_FRONTEND_PROMPT
            if self.frontend_prompt is None
            else self.frontend_prompt
        )
        if self.delegation_mode == "client":
            base += (
                "\n\nWhen the backend asks the caller to choose among named alternatives, "
                "say every candidate's distinguishing name or label aloud before asking "
                "which one they mean. Keep the names even when shortening the reply."
            )
        if not self.append_system_prompt or not system_prompt:
            return base
        return "\n\n".join(
            part for part in (base, LIVE_EVALUATION_CONTEXT, system_prompt) if part
        )

    def render_backend_prompt(self, system_prompt: str) -> str:
        """Supply the policy directly, following any custom backend instructions."""
        if self.backend_prompt is None:
            return system_prompt
        if self.append_system_prompt and system_prompt:
            return "\n\n".join(
                part for part in (self.backend_prompt, system_prompt) if part
            )
        return self.backend_prompt
