"""
Layer 1: Simulation execution.

Runs a pre-built orchestrator and evaluates the result.
No registry dependency, no config parsing, no side effects.
"""

from typing import Callable, Optional, Union

from loguru import logger

from realbench.data_model.semantic_communication import CommunicateScoring
from realbench.data_model.simulation import SimulationRun
from realbench.evaluator.evaluator import EvaluationType, evaluate_simulation
from realbench.evaluator.evaluator_base import evaluation_error_info
from realbench.evaluator.outcome import scoring_status, stamp_grading
from realbench.orchestrator.full_duplex_orchestrator import FullDuplexOrchestrator
from realbench.orchestrator.modes import CommunicationMode
from realbench.orchestrator.orchestrator import Orchestrator
from realbench.utils.errors import cleanup_steps, error_detail


def run_simulation(
    orchestrator: Union[Orchestrator, FullDuplexOrchestrator],
    *,
    evaluation_type: EvaluationType = EvaluationType.ALL,
    env_kwargs: Optional[dict] = None,
    communicate_scoring: Optional[CommunicateScoring] = None,
    canonical_tasks: bool = False,
    on_trajectory_ready: Optional[Callable[[SimulationRun], None]] = None,
    metrics_config: Optional[dict] = None,
    active_metrics_config: Optional[dict] = None,
    trial: Optional[int] = None,
    diagnostics_dir=None,
) -> SimulationRun:
    """Run a simulation and evaluate the result.

    Takes a fully constructed orchestrator (with agent, user, environment, and task
    already wired in), runs the simulation, evaluates it, and returns the result
    with reward_info attached.

    This is the lowest-level entry point. It has no dependency on the registry
    or RunConfig -- everything is already encapsulated in the orchestrator.

    Args:
        orchestrator: A fully constructed Orchestrator (half-duplex) or
            FullDuplexOrchestrator (full-duplex/voice). Must have agent, user,
            environment, and task set.
        evaluation_type: Whole-task scoring mode. Gaia2 uses environment assertions.
        env_kwargs: Additional kwargs passed to the evaluator's environment
            constructor.
        communicate_scoring: Scorer for orchestrators built without a call
            context; defaults to the pinned semantic judge. An orchestrator's
            call context always supplies its own scorer.
        canonical_tasks: Legacy compatibility argument.
        on_trajectory_ready: Optional checkpoint callback, invoked with the full
            completed conversation before any grading model or state comparison.

    Returns:
        SimulationRun with reward_info attached.

    Example:
        # Build your own instances (no registry needed):
        env = MyEnvironment()
        agent = MyAgent(tools=env.get_tools(), domain_policy=env.get_policy())
        user = UserSimulator(llm="gpt-4.1", instructions=task.user_scenario,
                             tools=env.get_user_tools())
        orchestrator = Orchestrator(
            domain="airline", agent=agent, user=user,
            environment=env, task=task, max_steps=100,
        )
        result = run_simulation(orchestrator)
        print(result.reward_info.reward)
    """
    from realbench.persistent_tasks.availability import reject_retired_task

    reject_retired_task(orchestrator.task)
    domain = orchestrator.environment.get_domain_name()
    evaluation_type = EvaluationType.for_domain(domain, evaluation_type)
    # The constructed call carries the language and scoring settings for replay.
    call_context = orchestrator.call_context
    customer_language = None
    if call_context is not None:
        context = call_context.language
        if env_kwargs is not None and (
            "task" in env_kwargs and env_kwargs["task"] != orchestrator.task
        ):
            raise ValueError(
                "Evaluation task differs from the constructed language call"
            )
        if communicate_scoring is not None and (
            communicate_scoring != call_context.communicate_scoring
        ):
            raise ValueError("communicate scoring differs from the call context")
        communicate_scoring = call_context.communicate_scoring
        customer_language = context.provider_language
    communicate_scoring = communicate_scoring or CommunicateScoring()
    for key, value in getattr(
        orchestrator.environment, "evaluation_kwargs", lambda: {}
    )().items():
        if env_kwargs is not None and key in env_kwargs and env_kwargs[key] != value:
            raise ValueError(
                f"Evaluation constructor input differs from the live environment: {key}"
            )
        env_kwargs = {**(env_kwargs or {}), key: value}

    from realbench.domains.gaia2.interaction_variants import variant_for

    variant = variant_for(orchestrator.task)
    scenario_mechanism_manager = None
    if variant is not None:
        from realbench.metrics.active.config import ActiveMetricsConfig
        from realbench.metrics.scenario_mechanisms import ScenarioMechanismManager

        mechanism_config = None
        if active_metrics_config is not None:
            mechanism_config = ActiveMetricsConfig.model_validate(
                active_metrics_config
            ).persistent_task
        scenario_mechanism_manager = ScenarioMechanismManager(
            orchestrator=orchestrator,
            variant=variant,
            config=mechanism_config,
            seed=getattr(orchestrator, "seed", 0) or 0,
            trial=trial,
        )
        scenario_mechanism_manager.install()
        orchestrator.scenario_mechanism_manager = scenario_mechanism_manager
        # A variant is a scenario mechanism; do not silently turn it into a
        # regular active persistent-task metric or legacy runtime.
        active_metrics_config = None

    active_manager = None

    recorder = None
    state_sidecar = None
    # Collect evidence once. State requests are uncapped and counted separately;
    # other post-call diagnostics share a request cap.
    if metrics_config is not None or diagnostics_dir is not None:
        from pathlib import Path

        from realbench.diagnostics.collect import EvidenceRecorder, StateEventReader
        from realbench.diagnostics.config import MetricsConfig
        from realbench.diagnostics.model import RequestBudget

        if metrics_config is None:
            metrics_config = MetricsConfig(measures=[], auto_score=False)
        elif "model" not in metrics_config and communicate_scoring.judge is not None:
            metrics_config = {
                **metrics_config,
                "model": {
                    "model": communicate_scoring.judge.model,
                    "args": {
                        k: v
                        for k, v in communicate_scoring.judge.model_args.items()
                        if k != "api_key"
                    },
                },
            }
        metrics_config = MetricsConfig.model_validate(metrics_config)
        diagnostic_budget = RequestBudget(metrics_config.max_requests)
        if diagnostics_dir is None:
            raise ValueError("Diagnostics require an artifact directory")
        diagnostics_dir = Path(diagnostics_dir)
        recorder = EvidenceRecorder(
            orchestrator.environment, orchestrator.task, diagnostics_dir / "evidence"
        )
        recorder.stage_tracker = getattr(orchestrator, "scenario_stages", None)
        recorder.metrics_config = metrics_config.model_dump(mode="json")
        recorder.communicate_scoring = communicate_scoring.model_dump(mode="json")
        if recorder.communicate_scoring.get("judge"):
            recorder.communicate_scoring["judge"]["model_args"].pop("api_key", None)
        orchestrator.environment.diagnostic_recorder = recorder
        orchestrator.user.diagnostic_recorder = recorder
        agent = orchestrator.agent
        agent.diagnostic_recorder = recorder
        enable_diagnostics = getattr(agent, "enable_diagnostics", None)
        if enable_diagnostics is not None:
            enable_diagnostics()
        sidecar_name = metrics_config.state_sidecar_directory
        if (
            "state_interaction" in metrics_config.measures
            and metrics_config.state_sidecar == "online_full"
            and sidecar_name is not None
        ):
            state_directory = diagnostics_dir / sidecar_name
            if metrics_config.state_management != "event":
                from realbench.diagnostics.state.window_graph import tool_definitions
                from realbench.diagnostics.state.window_worker import WindowGraphWorker

                state_sidecar = WindowGraphWorker(
                    orchestrator.task,
                    recorder,
                    metrics_config,
                    state_directory,
                    tool_definitions(orchestrator.environment),
                )
            else:
                from realbench.diagnostics.state.sidecar import StateShadowWorker

                state_sidecar = StateShadowWorker(
                    orchestrator.task,
                    recorder,
                    metrics_config,
                    state_directory,
                    capabilities={
                        name: tool.openai_schema["function"]
                        for name, tool in orchestrator.environment.tools.tools.items()
                        if hasattr(tool, "openai_schema")
                    },
                    reader=StateEventReader(recorder),
                )
            state_sidecar.start()

    if active_metrics_config is not None:
        from realbench.metrics.active.config import ActiveMetricsConfig
        from realbench.metrics.active.manager import ActiveMetricManager

        active_config = ActiveMetricsConfig.model_validate(active_metrics_config)
        active_manager = ActiveMetricManager(
            active_config,
            orchestrator=orchestrator,
            seed=getattr(orchestrator, "seed", 0) or 0,
            trial=trial,
        )
        active_manager.install()
        orchestrator.active_metric_manager = active_manager

    # Run the orchestrator
    try:
        simulation = orchestrator.run()
    except BaseException as error:
        actions = []
        if state_sidecar is not None:
            actions.append(("state_sidecar", state_sidecar.close_and_drain))
        if recorder is not None:
            actions.append(("recorder", recorder.close))
        if active_manager is not None:
            actions.append(
                (
                    "active_manager",
                    lambda: active_manager.finalize(
                        getattr(orchestrator.termination_reason, "value", "error"),
                        getattr(
                            orchestrator.environment.scenario_runtime, "time", lambda: 0
                        )(),
                    ),
                )
            )
        if scenario_mechanism_manager is not None:
            actions.append(
                (
                    "scenario_manager",
                    lambda: scenario_mechanism_manager.finalize(
                        getattr(orchestrator.termination_reason, "value", "error"),
                        getattr(
                            orchestrator.environment.scenario_runtime, "time", lambda: 0
                        )(),
                    ),
                )
            )
        cleanup_steps(actions, primary=error)
        raise
    if call_context is not None:
        simulation.language_context = call_context.language
    agent = getattr(orchestrator, "agent", None)
    metadata = getattr(agent, "get_run_metadata", lambda: {})()
    if metadata.get("cost_available") is False:
        simulation.agent_cost = None
    if metadata.get("system_metadata"):
        simulation.agent_system_metadata = metadata["system_metadata"]
    if call_context is not None:
        from realbench.voice.voice_gender import VOICE_GENDER_CATALOG_REVISION

        simulation.agent_voice = call_context.agent_voice
        simulation.agent_voice_gender = call_context.agent_voice_gender
        if call_context.agent_voice or call_context.agent_voice_gender:
            simulation.agent_voice_catalog = VOICE_GENDER_CATALOG_REVISION

    # Save the actual policy used for this simulation
    simulation.policy = orchestrator.environment.get_policy()
    user = getattr(orchestrator, "user", None)
    recovery = getattr(user, "_candidate_recovery_events", None)
    if recovery is not None and getattr(user, "scenario_constraints", None) is not None:
        simulation.info = {
            **(simulation.info or {}),
            "candidate_recovery": list(recovery),
            "candidate_recovery_settings": {"max_retries": user.candidate_max_retries},
        }

    # Extract context from the orchestrator -- no external params needed
    if domain == "gaia2":
        from realbench.domains.gaia2.tools import TOOL_ARGUMENT_POLICY_VERSION

        simulation.info = {
            **(simulation.info or {}),
            "tool_argument_policy": TOOL_ARGUMENT_POLICY_VERSION,
        }
    task = orchestrator.task
    is_full_duplex = isinstance(orchestrator, FullDuplexOrchestrator)
    mode = (
        CommunicationMode.FULL_DUPLEX
        if is_full_duplex
        else CommunicationMode.HALF_DUPLEX
    )
    solo_mode = getattr(orchestrator, "solo_mode", False)

    # Evaluate
    stamp_grading(simulation)
    simulation.trial = trial if trial is not None else simulation.trial
    simulation.evaluation_status = "pending"
    if on_trajectory_ready is not None:
        try:
            on_trajectory_ready(simulation)
        except BaseException:
            if recorder is not None:
                recorder.close()
            raise
    evidence = None
    if recorder is not None:
        from realbench.diagnostics.collect import finalize_evidence

        try:
            # Close media/tool capture and persist the final evidence before
            # launching any post-call graders. State has its own event copies.
            evidence = finalize_evidence(
                orchestrator, simulation, recorder, diagnostics_dir / "evidence"
            )
            simulation.diagnostics_ref = {
                "evidence": str(diagnostics_dir / "evidence"),
                "status": "collected",
            }
        except Exception as error:
            simulation.diagnostics_ref = {
                "status": "collection_error",
                "reason": type(error).__name__,
                "error_detail": error_detail(error, include_message=True),
            }

    def finalize_diagnostics(dependencies=None):
        if evidence is not None and metrics_config.auto_score:
            from realbench.diagnostics.suite import evaluate_evidence

            try:
                result = evaluate_evidence(
                    orchestrator.task,
                    evidence,
                    diagnostics_dir / "evidence",
                    metrics_config,
                    precomputed={
                        "persistent_task": (
                            (simulation.info or {}).get("active_metrics") or {}
                        )
                        .get("scores", {})
                        .get("persistent_task")
                        or ((simulation.info or {}).get("scenario_mechanisms") or {})
                        .get("scores", {})
                        .get("interaction_variant")
                    },
                    budget=diagnostic_budget,
                    **({"dependencies": dependencies} if dependencies else {}),
                )
                simulation.diagnostics_ref.update(result)
            except Exception as error:
                simulation.diagnostics_ref.update(
                    status="grading_error",
                    reason=type(error).__name__,
                    error_detail=error_detail(error, include_message=True),
                )

    def score_outcomes():
        """Score formal outcomes and expose the persistent result exactly once."""
        try:
            reward_info = evaluate_simulation(
                simulation=simulation,
                task=task,
                evaluation_type=evaluation_type,
                solo_mode=solo_mode,
                domain=domain,
                mode=mode,
                env_kwargs=env_kwargs,
                communicate_scoring=communicate_scoring,
                customer_language=customer_language,
            )
        except Exception as error:
            # Preserve the actual completed conversation, never a new empty run.
            simulation.reward_info = None
            simulation.evaluation_status = "failed"
            simulation.evaluation_error = evaluation_error_info(error)
            logger.warning(
                f"Scoring failed for simulation {simulation.id}: {type(error).__name__}"
            )
        else:
            simulation.reward_info = reward_info
            simulation.evaluation_status = scoring_status(
                simulation.termination_reason, reward_info
            )

        from realbench.metrics.active.persistent_task.evaluator import (
            score_persistent_task,
        )
        from realbench.metrics.active.persistent_task.variant_evaluator import (
            score_interaction_variant,
        )

        for field, group, grader in (
            ("active_metrics", "metrics", score_persistent_task),
            ("scenario_mechanisms", "mechanisms", score_interaction_variant),
        ):
            envelope = (simulation.info or {}).get(field)
            if envelope is None:
                continue
            scores = {}
            for name, summary in envelope.get(group, {}).items():
                try:
                    scores[name] = grader(summary, communicate_scoring)
                except Exception as error:
                    scores[name] = {
                        "status": "grader_error",
                        "completion_score": None,
                        "reason": type(error).__name__,
                        "error_detail": error_detail(error, include_message=True),
                    }
            simulation.info[field] = {**envelope, "scores": scores}

        return ((simulation.info or {}).get("active_metrics") or {}).get(
            "scores", {}
        ).get("persistent_task") or (
            (simulation.info or {}).get("scenario_mechanisms") or {}
        ).get("scores", {}).get("interaction_variant")

    if state_sidecar is None:
        score_outcomes()
        finalize_diagnostics()
    else:
        from concurrent.futures import ThreadPoolExecutor
        from contextvars import copy_context

        # Only state_interaction needs the sidecar's result. Other measures use
        # the already-frozen evidence and can overlap both drain and outcomes.
        with ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="realbench-finalize"
        ) as pool:
            state_ready = pool.submit(
                copy_context().run,
                state_sidecar.close_and_drain,
            )
            outcomes_ready = pool.submit(copy_context().run, score_outcomes)
            finalize_diagnostics(
                {
                    "state_interaction": state_ready,
                    "persistent_task": outcomes_ready,
                }
            )
            outcomes_ready.result()
            state_ready.result()

    logger.info(
        f"Simulation complete: domain={domain}, task={task.id}, evaluation={simulation.evaluation_status}"
    )

    return simulation
