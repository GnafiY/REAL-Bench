from collections import Counter
from enum import Enum
from typing import Optional

from realbench.data_model.semantic_communication import CommunicateScoring
from realbench.data_model.simulation import EnvAssertionCheck, RewardInfo, SimulationRun
from realbench.data_model.tasks import RewardType, Task
from realbench.environment.replay import replay_environment
from realbench.evaluator.outcome import (
    AGENT_FAILURE_ENDINGS,
    can_grade,
    finalize_reward,
    stamp_grading,
)
from realbench.orchestrator.modes import CommunicationMode
from realbench.registry import registry


class EvaluationType(str, Enum):
    """Gaia2 whole-task scoring, including the legacy default name."""

    ALL = "all"
    ENV = "env"

    @classmethod
    def for_domain(cls, domain: str, selection: str = ALL) -> "EvaluationType":
        """Resolve a scoring request, including the legacy default name."""
        if domain != "gaia2":
            raise ValueError(f"Whole-task scoring supports only Gaia2, got {domain!r}")
        cls(selection)
        return cls.ENV


def evaluate_simulation(
    simulation: SimulationRun,
    task: Task,
    evaluation_type: EvaluationType,
    solo_mode: bool,
    domain: str,
    mode: CommunicationMode = CommunicationMode.HALF_DUPLEX,
    env_kwargs: dict = None,
    strict_replay: bool = True,
    *,
    communicate_scoring: CommunicateScoring,
    customer_language: Optional[str] = None,
) -> RewardInfo:
    """
    Replay the Gaia2 execution journal and score its environment assertions.

    Compact reply obligations are graded from the recorded conversation.

    Args:
        simulation: The simulation run to evaluate.
        task: The task specification.
        evaluation_type: The type of evaluation to perform.
        solo_mode: Compatibility argument for existing callers.
        domain: The Gaia2 domain name.
        mode: Compatibility argument. Both modes score the recorded journal.
        env_kwargs: Options for constructing the Gaia2 replay environment.
        strict_replay: Whether a mismatch on a replayed environment event raises.
        communicate_scoring: Settings for semantic business-state comparisons.
        customer_language: Compatibility argument for existing callers.

    Returns:
        RewardInfo with the evaluation results.
    """
    from realbench.persistent_tasks.availability import reject_retired_simulation

    reject_retired_simulation(simulation, task)
    evaluation_type = EvaluationType.for_domain(domain, evaluation_type)
    stamp_grading(simulation)
    evaluation_log = simulation.info.setdefault("evaluation_log", {})
    evaluation_log.update(domain=domain, evaluation_type=evaluation_type.value)
    evaluation_log.pop("effective_reward_basis", None)
    from realbench.domains.gaia2.interaction_variants import (
        metric_enabled,
        require_addtask_delivery,
        variant_for,
    )

    if not metric_enabled(task, "environment"):
        return finalize_reward(
            simulation,
            RewardInfo(
                reward=None,
                reward_basis=[],
                reward_breakdown={},
                info={
                    "status": "not_applicable",
                    "reason": "interaction_variant_scoring_scope",
                },
            ),
        )
    if not can_grade(simulation.termination_reason):
        if simulation.termination_reason in AGENT_FAILURE_ENDINGS:
            evaluation_log["effective_reward_basis"] = [RewardType.ENV_ASSERTION.value]
            return finalize_reward(
                simulation,
                RewardInfo(
                    reward=0.0,
                    reward_basis=[RewardType.ENV_ASSERTION],
                    reward_breakdown={RewardType.ENV_ASSERTION: 0.0},
                    info={"reason": "agent_termination"},
                ),
            )
        return finalize_reward(
            simulation,
            RewardInfo(
                reward=0.0,
                reward_basis=None,
                info={
                    "note": f"Simulation terminated prematurely. Termination reason: {simulation.termination_reason.value}"
                },
            ),
        )
    if task.scenario is None:
        raise ValueError("Environment assertion scoring requires a Gaia2 scenario")
    series = simulation.info.get("scenario_series")
    missing = []
    if len(task.scenario.stages) > 1:
        from realbench.evaluator.scenario_series import validate_delivery

        missing = validate_delivery(task, series)
    if simulation.environment_trace is None:
        raise ValueError(
            "Environment assertion scoring requires the Gaia2 execution journal"
        )
    variant = variant_for(task)
    if variant is not None and variant.variant_type == "addtask":
        require_addtask_delivery(simulation, variant)

    from realbench.domains.gaia2.scoring import scenario_goal_assertion

    constructor = registry.get_env_constructor(domain)
    environment = constructor(
        **{
            "semantic_scoring": communicate_scoring,
            **(env_kwargs or {}),
            "task": task,
            "runtime_mode": "replay",
            "recorded_simulation": simulation,
        }
    )
    try:
        warnings = []
        replay_environment(
            environment,
            simulation.environment_trace,
            strict=strict_replay,
            compare_tool_results=False,
            replay_warnings=warnings,
        )
        criteria = task.evaluation_criteria
        assertions = (criteria.env_assertions if criteria else None) or [
            scenario_goal_assertion(task.scenario.source_id)
        ]
        checks = []
        for assertion in assertions:
            met = environment.run_env_assertion(assertion, raise_assertion_error=False)
            checks.append(
                EnvAssertionCheck(env_assertion=assertion, met=met, reward=float(met))
            )
        state_reward = float(all(check.met for check in checks))
        goal_diagnostics = getattr(environment.tools, "goal_diagnostics", None)
        reward = state_reward
        reply_assertion = getattr(environment.tools, "reply_assertion", None)
        if reply_assertion is not None:
            from realbench.domains.gaia2.compact_replies import REPLY_ASSERTION_VERSION
            from realbench.evaluator.evaluator_base import evaluation_error_info

            goal_diagnostics = {
                **(goal_diagnostics or {}),
                "reply_version": REPLY_ASSERTION_VERSION,
            }
            try:
                reply_checks = reply_assertion()
            except Exception as error:
                if state_reward:
                    raise
                # A failed state assertion already determines the whole-task score.
                goal_diagnostics["reply_error"] = evaluation_error_info(error)
            else:
                goal_diagnostics["reply_checks"] = reply_checks
                reward *= float(all(check["met"] for check in reply_checks))
        warning_counts = Counter(row["tool"] for row in warnings)
        result = RewardInfo(
            reward=reward,
            reward_basis=[RewardType.ENV_ASSERTION],
            reward_breakdown={RewardType.ENV_ASSERTION: reward},
            env_assertions=checks,
            info={
                "scenario_version": task.scenario.version,
                "replay_warnings": [
                    {"tool": tool, "count": count}
                    for tool, count in sorted(warning_counts.items())
                ],
                "environment_assertions": goal_diagnostics,
                "reference_bindings": getattr(
                    environment.tools, "reference_bindings", {}
                ),
            },
        )
    finally:
        environment.close()
    evaluation_log["effective_reward_basis"] = [RewardType.ENV_ASSERTION.value]
    return finalize_reward(simulation, result, series, missing)
