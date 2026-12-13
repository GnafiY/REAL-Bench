"""Descriptive call-start stages and actual environment receipts for grading."""

import copy
import math
from collections import defaultdict

STAGE_POLICY_VERSION = "execution-stage-context/2"
ENVIRONMENT_RECEIPTS_VERSION = "execution-environment-receipts/1"


def _time(value):
    return type(value) in (int, float) and math.isfinite(value)


def stage_at_time(rows, when):
    """Use delivered stage starts, never queued requests or call completion.

    A stage remains active until the next request starts delivery. Tied starts
    and malformed timelines are unavailable rather than guessed from list order.
    """
    if not _time(when):
        return None, "call_start_unavailable"
    starts = []
    ids = set()
    for row in rows:
        identity, started = row.get("stage"), row.get("started")
        if type(identity) is not int or identity < 0 or identity in ids:
            return None, "stage_timeline_invalid"
        ids.add(identity)
        if started is None:
            continue
        value = started.get("time") if isinstance(started, dict) else None
        if not _time(value):
            return None, "stage_timeline_invalid"
        starts.append((value, identity))
    if len({value for value, _ in starts}) != len(starts):
        return None, "stage_start_ambiguous"
    starts.sort()
    if [identity for _, identity in starts] != sorted(
        identity for _, identity in starts
    ):
        return None, "stage_timeline_invalid"
    active = [identity for value, identity in starts if value <= when]
    return (
        (active[-1], "delivered_stage_start")
        if active
        else (None, "stage_not_released")
    )


def operation_stage(operation, rows):
    """Validate a captured stage or reconstruct historical calls in memory."""
    stage, reason = stage_at_time(rows, operation.started)
    recorded = getattr(operation, "stage", None)
    if recorded is not None and (type(recorded) is not int or recorded != stage):
        return None, "recorded_stage_conflicts_with_timeline"
    return stage, "recorded_call_start_stage" if recorded is not None else reason


def with_execution_provenance(evidence, simulation):
    """Seal actual ENV receipts and reconstruct stages without changing inputs.

    No oracle/replayed reference results enter this view. Offline rescoring may
    recover these observations only from the matching original trajectory.
    """
    if evidence.domain != "gaia2":
        return evidence
    if (
        evidence.simulation_id != simulation.id
        or evidence.task_id != simulation.task_id
    ):
        raise ValueError("Execution provenance identity differs from evidence")
    rows = evidence.stages.get("stages", [])
    operations = []
    for operation in evidence.operations:
        stage, _ = operation_stage(operation, rows)
        operations.append(
            operation.model_copy(update={"stage": stage})
            if operation.stage is None and stage is not None
            else operation
        )
    trace = getattr(simulation, "environment_trace", None)
    saved = evidence.source.get("execution_environment_receipts", {})
    if (
        isinstance(saved, dict)
        and saved.get("version") == ENVIRONMENT_RECEIPTS_VERSION
        and saved.get("simulation_id") == evidence.simulation_id
        and saved.get("task_id") == evidence.task_id
        and saved.get("available") is True
    ):
        # A later lightweight trajectory need not duplicate already sealed
        # ENV receipts. Never replace them with an absent/empty trace.
        return evidence.model_copy(update={"operations": operations})
    receipts, previous, valid = [], -1, isinstance(trace, list) and bool(trace)
    for row in trace or []:
        if not isinstance(row, dict):
            valid = False
            break
        sequence = row.get("sequence")
        if type(sequence) is not int or sequence <= previous:
            valid = False
            break
        previous = sequence
        if row.get("kind") == "environment":
            receipts.append(
                {
                    "event_id": row.get("event_id"),
                    "name": row.get("name"),
                    "result": copy.deepcopy(row.get("result")),
                    "error": row.get("error", False),
                    "time": row.get("time"),
                    "sequence": sequence,
                }
            )
    source = copy.copy(evidence.source)
    source["execution_environment_receipts"] = {
        "version": ENVIRONMENT_RECEIPTS_VERSION,
        "simulation_id": evidence.simulation_id,
        "task_id": evidence.task_id,
        "available": valid,
        "records": receipts if valid else [],
    }
    return evidence.model_copy(update={"operations": operations, "source": source})


def observed_environment_bindings(task, evidence):
    """Expose only known ENV event IDs from this trial's original journal."""
    source = evidence.source.get("execution_environment_receipts", {})
    if not (
        isinstance(source, dict)
        and isinstance(getattr(evidence, "simulation_id", None), str)
        and bool(evidence.simulation_id)
        and source.get("version") == ENVIRONMENT_RECEIPTS_VERSION
        and source.get("simulation_id") == getattr(evidence, "simulation_id", None)
        and source.get("task_id") == getattr(evidence, "task_id", None)
        and source.get("available") is True
    ):
        return {}
    events = {
        event.id: event for event in task.scenario.events if event.kind == "environment"
    }
    # Empty candidates mean the complete actual journal contains no execution
    # of this ENV prerequisite; missing journal evidence instead stays unknown.
    result = defaultdict(list, {identity: [] for identity in events})
    for row in source.get("records", []):
        event = events.get(row.get("event_id"))
        if event is None or row.get("name") != event.tool:
            continue
        result[event.id].append(
            {
                "time": row.get("time"),
                "succeeded": not row.get("error"),
                "return_value": row.get("result"),
                "journal_sequence": row.get("sequence"),
                "journal_scope": evidence.simulation_id,
            }
        )
    return dict(result)
