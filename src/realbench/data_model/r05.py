"""Configuration and reported timing for the batch-level R05 experiment."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class R05Config(BaseModel):
    """Number of pairs and media timing for a Qwen voice batch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    repeats: int = Field(default=1, ge=1)
    deadline_seconds: float = Field(default=25, gt=0, allow_inf_nan=False)
    quiet_ms: float = Field(default=200, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def quiet_window_within_call(self):
        if self.quiet_ms >= 1000 * self.deadline_seconds:
            raise ValueError("R05 quiet window must be shorter than the media deadline")
        return self


class R05Latency(BaseModel):
    """Latency distribution in milliseconds."""

    n: int
    mean: float | None
    p50: float | None
    p90: float | None


class R05Scenario(BaseModel):
    """Latency and outcome coverage for one release scenario."""

    n: int
    latencies: dict[Literal["downlink_ms", "uplink_ms", "r05_ms"], R05Latency]
    outcome_counts: dict[str, int]
    outcome_rates: dict[str, float]


class R05Report(BaseModel):
    """Batch result and relative path to the recordings and per-call timings."""

    status: Literal["complete", "partial", "unavailable"]
    config: R05Config
    summary: str | None = None
    scenarios: dict[str, R05Scenario] = Field(default_factory=dict)
    error: dict | None = None
