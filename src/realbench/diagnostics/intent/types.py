from dataclasses import dataclass, field
from typing import Any, Protocol


class InvalidJsonResponseError(ValueError):
    """A completed response whose text is available for bounded format repair.

    The transport must redact credentials from ``raw_response`` before raising.
    Keep the output out of the exception message and chain the parser's error.
    """

    def __init__(self, raw_response: str):
        super().__init__("Model returned invalid JSON")
        self.raw_response = raw_response


@dataclass(frozen=True)
class TextRecord:
    id: str
    text: str | None
    context: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    unavailable_reason: str | None = None


class JsonModel(Protocol):
    async def complete(self, prompt: str, schema: dict[str, Any]) -> str: ...
