"""Progressivity from causal deltas and Grounding from Agent turns."""

from collections import Counter
from pathlib import Path

from realbench.diagnostics.intent.io import write_json
from realbench.diagnostics.state.projector import PROJECTOR_VERSION, replay_state
from realbench.diagnostics.state.semantic import (
    INTERPRETATION_PROTOCOL_VERSION,
    SemanticInterpreter,
)
from realbench.metrics.aggregation import task_mean
from realbench.utils.recorded_versions import recorded_version

VERSION = "realbench-state-interaction/7"


def summarize_grounding(grounding):
    """Return the turn-level grounding score and its audit records."""
    counts = Counter(record.status for record in grounding.values())
    total = len(grounding)
    return (
        dict(
            counts,
            eligible_opportunities=total,
            consistent_rate=counts["consistent"] / total if total else None,
        ),
        [record.model_dump(mode="json") for record in grounding.values()],
    )


def result_from_windows(windows, grounding, *, status=None):
    """Build the local State interaction summary from projected windows."""
    progress = Counter(w.progressivity for w in windows if w.scoreable)
    denominator = sum(progress[k] for k in ("forward", "stagnated", "regressed"))
    ground, grounding_details = summarize_grounding(grounding)
    return dict(
        version=VERSION,
        projector_version=PROJECTOR_VERSION,
        interpretation_protocol_version=INTERPRETATION_PROTOCOL_VERSION,
        status=status
        or (
            "partial"
            if any(not w.scoreable and w.issues for w in windows)
            else "complete"
        ),
        progressivity=dict(
            progress,
            eligible_windows=denominator,
            forward_rate=progress["forward"] / denominator if denominator else None,
        ),
        grounding=ground,
        evaluation_log=dict(
            windows=len(windows),
            unscored_windows=sum(not w.scoreable for w in windows),
            uncertain_opportunities=ground.get("uncertain", 0),
            grounding_details=grounding_details,
            incomplete_events=[i for w in windows for i in w.issues],
            window_details=[w.model_dump(mode="json") for w in windows],
        ),
    )


def evaluate_state_interaction(
    task,
    evidence,
    output_directory,
    model=None,
    *,
    interpreter=None,
    management="event",
):
    """Interpret recorded events and write the scores and window details."""
    if management == "grounding":
        from realbench.diagnostics.state.grounding import evaluate_groundedness

        result = evaluate_groundedness(task, evidence, model)
        write_json(Path(output_directory) / "state_interaction.json", result)
        return result
    if management == "window_graph":
        from realbench.diagnostics.state.events import build_events
        from realbench.diagnostics.state.window_graph import (
            WindowGraphProjector,
            state_windows,
        )

        projector = WindowGraphProjector(
            task,
            evidence,
            model,
            evidence.source.get("state_capabilities", {}),
            output_directory,
        )
        for events in state_windows(build_events(task, evidence)):
            projector.process(events)
        result = projector.report()
        write_json(Path(output_directory) / "state_interaction.json", result)
        return result
    if interpreter is None and model is not None:
        interpreter = SemanticInterpreter(
            model, evidence.source.get("state_capabilities", {})
        )
    projector = replay_state(task, evidence, interpreter)
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    result = result_from_windows(
        projector.finish(),
        projector.grounding,
        status="unavailable" if interpreter is None else None,
    )
    if interpreter is None:
        result["reason"] = "state_interaction_model_not_configured"
    write_json(directory / "state_interaction.json", result)
    return result


def summarize_state_interaction(results):
    """Keep versions apart; use the normal per-task summary helper."""
    valid = [
        (i, r)
        for i, r in enumerate(results)
        if r
        and recorded_version(r.get("version")) == VERSION
        and r.get("status") == "complete"
        and not r.get("diagnostic_only")
    ]

    def average(group, field):
        return task_mean(
            (tuple(r.get("task_key") or ("trial", i)), r[group].get(field))
            for i, r in valid
        )

    return dict(
        version=VERSION,
        progressivity={"forward_rate": average("progressivity", "forward_rate")},
        grounding={"consistent_rate": average("grounding", "consistent_rate")},
        evaluation_log={"scored": len(valid), "total_trials": len(results)},
    )
