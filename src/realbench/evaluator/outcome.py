"""Shared outcome grading policy for live runs and trajectory re-evaluation."""

from realbench.data_model.simulation import TerminationReason
from realbench.data_model.tasks import RewardType

GRADING_VERSION = "realbench-outcome-grading-v6"
GRADABLE_ENDINGS = frozenset(
    {
        TerminationReason.AGENT_STOP,
        TerminationReason.USER_STOP,
        TerminationReason.MAX_STEPS,
        TerminationReason.TIMEOUT,
        TerminationReason.WATCHDOG_STALL,
        TerminationReason.CALL_DISCONNECTED,
    }
)
AGENT_FAILURE_ENDINGS = frozenset(
    {
        TerminationReason.AGENT_ERROR,
        TerminationReason.CONTEXT_WINDOW_EXCEEDED,
        TerminationReason.TOO_MANY_ERRORS,
    }
)


def can_grade(termination_reason):
    """Budget exhaustion with a returned trajectory permits outcome grading."""
    return termination_reason in GRADABLE_ENDINGS


def scoring_status(termination_reason, reward):
    """Mark both adjudicated trials and terminal agent failures as scored."""
    if can_grade(termination_reason) or RewardType.ENV_ASSERTION in (
        reward.reward_breakdown or {}
    ):
        return "completed"
    return "skipped"


def stamp_grading(simulation):
    """Record the scoring protocol without replacing execution provenance."""
    simulation.info = {**(simulation.info or {}), "grading_version": GRADING_VERSION}


def finalize_reward(simulation, reward, series=None, missing=()):
    """Attach grading metadata; delivery is recorded only in the evaluation log."""
    reward.info = {
        **(reward.info or {}),
        "grading_version": GRADING_VERSION,
        "termination_reason": simulation.termination_reason.value,
    }
    if series is not None:
        simulation.info = {
            **(simulation.info or {}),
            "evaluation_log": {
                **(simulation.info or {}).get("evaluation_log", {}),
                "scenario_series": series,
                "missing_requests": list(missing),
            },
        }
    return reward
