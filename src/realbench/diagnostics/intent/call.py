"""Score delivered user intent against observed backend submissions."""

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from realbench.diagnostics.intent import PIPELINE_VERSION
from realbench.diagnostics.intent.config import IntentConfig, ModelConfig
from realbench.diagnostics.intent.evaluation import evaluate
from realbench.diagnostics.intent.generation import (
    EXTRACTION_MAX_REPAIRS,
    GENERATION_VERSION,
    VALIDATION_ERROR_FORMAT_VERSION,
)
from realbench.diagnostics.intent.gt import build_gt
from realbench.diagnostics.intent.io import canonical, digest, write_json
from realbench.diagnostics.intent.prediction import extract_prediction
from realbench.diagnostics.intent.scoring import score_record
from realbench.diagnostics.intent.types import TextRecord
from realbench.diagnostics.model import DiagnosticJsonModel
from realbench.diagnostics.request_changes import (
    CHANGE_POLICY,
    management_events,
    request_relations,
)

STAGED_SCORE_VERSION = "realbench-staged-intent/2"
CALL_SCOPE_POLICY = """This input is a chronological complete conversation of delivered requests,
not just the latest request. Extract one combined intent.
"""
STAGE_SCOPE_POLICY = """The scored text contains one scenario stage. Extract requirements
issued in this stage. Earlier-stage reference_context can only resolve references
in the scored text. A requirement must be issued in the scored text to count.
"""
CALL_POLICY = """Retain all distinct
requested operations, quantities, conditions, ordering and temporal anchors.
Resolve explicitly stated corrections, amendments and cancellations in their
chronological scope; preserve requirements not revoked. Distinct objects or
explicitly repeated operations remain distinct. Historical assistant speech is context, never authority
for a new user preference or permission. Input source IDs and timestamps identify
provenance only, not extra business requirements. Relative dates refer to the
request in which they were expressed; do not merge two different request anchors.
Do not invent facts from application state, reference solutions or the other side.
"""

CALL_POLICY += CHANGE_POLICY

USER_CALL_POLICY = (
    CALL_POLICY
    + """For GT, repeated descriptions or emphasis of
the same requirement do not add goals. Preserve explicitly requested repetitions.
"""
)
BACKEND_CALL_POLICY = (
    CALL_POLICY
    + """For prediction, preserve a separate goal
for each independently issued execution request, even if its content repeats.
Do not merge goals across independent delegations. Same-task final_asr/objective
restatements, historical quotations and supplementary updates are not automatically
new execution requests. For EVERY goal include external evidence {path, source_id,
quote} identifying actual backend messages, including goals inside rule branches.
Evidence paths are relative to the business intent: /goals/0, NOT /intent/goals/0.
"""
)


def _reference_context(evidence, stage, backend):
    # Keep the leading request and most recent visible reply from earlier stages.
    earlier_requests = {
        row["event_id"] for row in evidence.stages["stages"] if row["stage"] < stage
    }
    previous_user = [
        row
        for row in evidence.user_inputs
        if row.role == "user"
        and row.event_id in earlier_requests
        and row.complete
        and not row.unavailable_reason
    ]
    previous_replies = {
        row.stage: row
        for row in evidence.user_inputs
        if row.role == "assistant_context"
        and row.stage is not None
        and row.stage < stage
        and row.complete
        and not row.unavailable_reason
    }
    user_context = [
        {"source_id": row.id, "role": row.role, "text": row.text}
        for row in sorted(
            [*previous_user, *previous_replies.values()],
            key=lambda row: (row.started, row.id),
        )
    ]
    sessions = {row["session_id"] for row in backend if row.get("session_id")}
    tasks = {row["task_id"] for row in backend if row.get("task_id")}
    previous_backend = {}
    for row in sorted(evidence.backend_inputs, key=lambda row: (row.time, row.id)):
        if (
            row.stage is not None
            and row.stage < stage
            and row.role in {"prompt", "steer"}
            and not row.internal
            and row.accepted is True
            and (row.session_id in sessions or row.task_id in tasks)
        ):
            previous_backend[row.stage, row.task_id or row.session_id] = {
                "source_id": row.id,
                "content": row.content,
            }
    return user_context, list(previous_backend.values())


def combined_sources(evidence, *, stage=None):
    """Deterministically serialize each side without access to the other side."""
    user = []
    relations = request_relations(evidence)
    for row in evidence.user_inputs:
        if stage is not None and row.stage != stage:
            continue
        if row.role == "user" and row.unavailable_reason:
            return None, None, row.unavailable_reason
        scenario_time = None
        epoch = evidence.source.get("scenario_start_time")
        origin = evidence.source.get("scenario_monotonic_origin")
        if epoch is not None and origin is not None:
            for segment in evidence.audio.get("timeline", []):
                if (
                    segment["start"] <= row.started <= segment["end"]
                    and segment.get("monotonic_start") is not None
                ):
                    fraction = (row.started - segment["start"]) / (
                        segment["end"] - segment["start"]
                    )
                    scenario_time = (
                        epoch
                        + segment["monotonic_start"]
                        + fraction
                        * (segment["monotonic_end"] - segment["monotonic_start"])
                        - origin
                    )
                    break
        user.append(
            {
                "source_id": row.id,
                "request_id": row.event_id,
                "request_relation": relations.get(row.event_id),
                "source": row.source,
                "purpose": row.purpose,
                "role": row.role,
                "stage": row.stage,
                "started": row.started,
                "scenario_time": scenario_time,
                "text": row.text,
            }
        )
    if not any(row["role"] == "user" for row in user):
        return None, None, "no_delivered_user_requirements"
    backend = []
    seen = set()
    for row in sorted(evidence.backend_inputs, key=lambda x: (x.time, x.id)):
        if row.internal or row.role not in {"prompt", "steer"}:
            continue
        if stage is not None and row.stage != stage:
            continue
        if row.accepted is not True:
            return None, None, "backend_delivery_unconfirmed"
        if row.id in seen:
            return None, None, "duplicate_backend_input_id"
        seen.add(row.id)
        backend.append(
            {
                "source_id": row.id,
                "role": row.role,
                "time": row.time,
                "session_id": row.session_id,
                "task_id": row.task_id,
                "logical_id": row.logical_id,
                "content": row.content,
            }
        )
    backend.extend(
        dict(
            source_id="management:" + row["id"],
            logical_id=row["id"],
            role=row["kind"],
            task_id=row["task_id"],
            time=row["time"],
            content=dict(
                arguments=row["arguments"], result=row["result"], success=row["success"]
            ),
        )
        for row in management_events(evidence)
        if stage is None or row["stage"] == stage
    )
    identity = evidence.simulation_id
    scope = "whole_call"
    scope_policy = CALL_SCOPE_POLICY
    user_context, backend_context = {}, {}
    if stage is not None:
        identity += f":stage:{stage}"
        scope = "scenario_stage"
        scope_policy = STAGE_SCOPE_POLICY
        user_history, backend_history = _reference_context(evidence, stage, backend)
        if user_history:
            user_context["reference_context"] = user_history
        if backend_history:
            backend_context["reference_context"] = backend_history
    a = TextRecord(
        identity,
        canonical(user),
        metadata={
            "task_id": evidence.task_id,
            "domain": evidence.domain,
            "language": evidence.source.get("language"),
            "task_set_name": evidence.source.get("task_set_name"),
        },
        context={
            "scope": scope,
            "policy": scope_policy + USER_CALL_POLICY,
            "public_scenario_start_time": evidence.source.get("scenario_start_time"),
            **user_context,
        },
    )
    b = TextRecord(
        identity,
        canonical(backend) if backend else "",
        context={
            "scope": scope,
            "policy": scope_policy + BACKEND_CALL_POLICY,
            "require_goal_sources": True,
            **backend_context,
        },
        metadata={
            "source_kind": "backend_input",
            "backend_input_status": "sent" if backend else "not_sent",
        },
    )
    return a, b, None


async def evaluate_call(evidence, config, directory: Path, budget):
    """Score each scenario stage, or the whole call for unstaged tasks."""
    limit = config.intent_request_concurrency
    slots = asyncio.Semaphore(limit) if limit else None
    stages = evidence.stages.get("stages", [])
    if stages:
        return await _evaluate_stages(
            evidence, stages, config, directory, budget, slots
        )

    if evidence.backend_status != "complete":
        return {
            "version": PIPELINE_VERSION,
            "status": evidence.backend_status,
            "reason": evidence.backend_reason or "no_observable_backend_boundary",
            "scope": "whole_call",
        }
    a, b, reason = combined_sources(evidence)
    if reason:
        return {
            "version": PIPELINE_VERSION,
            "status": "unavailable",
            "reason": reason,
            "scope": "whole_call",
        }
    return await _evaluate_sources(a, b, config, directory, budget, slots)


async def _evaluate_stages(evidence, stages, config, directory, budget, slots):
    request_stages = {row["event_id"]: row["stage"] for row in stages}
    evidence = evidence.model_copy(
        update={
            "user_inputs": [
                row.model_copy(update={"stage": request_stages[row.event_id]})
                if row.role == "user" and row.event_id in request_stages
                else row
                for row in evidence.user_inputs
            ]
        }
    )
    observed_stages = set(evidence.source.get("backend_stages", []))

    async def evaluate_stage(row):
        stage = row["stage"]
        result = {"stage": stage, "event_id": row["event_id"]}
        if not row.get("started"):
            score = {"status": "not_delivered"}
        elif not row.get("completed"):
            score = {"status": "unavailable", "reason": "incomplete_user_delivery"}
        elif not any(
            user.role == "user" and user.event_id == row["event_id"] and user.text
            for user in evidence.user_inputs
        ):
            score = {"status": "unavailable", "reason": "missing_delivered_request"}
        elif evidence.backend_status != "complete":
            score = {
                "status": evidence.backend_status,
                "reason": evidence.backend_reason or "no_observable_backend_boundary",
            }
        elif not evidence.source.get("backend_stage_tracking"):
            score = {
                "status": "unavailable",
                "reason": "missing_backend_stage_tracking",
            }
        elif stage not in observed_stages:
            score = {"status": "unavailable", "reason": "backend_stage_unconfirmed"}
        else:
            a, b, reason = combined_sources(evidence, stage=stage)
            if reason:
                score = {"status": "unavailable", "reason": reason}
            else:
                score = await _evaluate_sources(
                    a, b, config, directory / "stages" / str(stage), budget, slots
                )
        return result | score

    jobs = [asyncio.create_task(evaluate_stage(row)) for row in stages]
    try:
        results = await asyncio.gather(*jobs)
    except BaseException:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        raise

    scored = [row for row in results if row.get("f1") is not None]
    not_forwarded = sum(
        row["status"] == "not_applicable" and row.get("reason") == "no_backend_input"
        for row in results
    )
    complete = len(scored) + not_forwarded == len(results)
    status = "unavailable"
    if complete:
        status = "complete" if scored else "not_applicable"
    return {
        "version": STAGED_SCORE_VERSION,
        "scope": "staged",
        "status": status,
        "stages": results,
        "scored_stages": len(scored),
        "not_forwarded_stages": not_forwarded,
        "total_stages": len(results),
        **{
            metric: mean(row[metric] for row in scored) if complete and scored else None
            for metric in ("precision", "recall", "f1")
        },
    }


async def _evaluate_sources(a, b, config, directory, budget, slots=None):
    if b.metadata.get("backend_input_status") == "not_sent":
        result = {
            "version": PIPELINE_VERSION,
            "scope": a.context["scope"],
            "status": "not_applicable",
            "reason": "no_backend_input",
            "precision": None,
            "recall": None,
            "f1": None,
        }
        write_json(directory / "scores.json", result)
        return result
    if slots is None and config.intent_request_concurrency:
        slots = asyncio.Semaphore(config.intent_request_concurrency)

    definition = IntentConfig(definition_set="gaia2")
    schema, profile, validation = (
        definition.load_schema(),
        definition.profile(),
        definition.validation(),
    )
    # Preserve distinct request anchors inside temporal_anchor; provenance is not
    # an extra scored requirement and can be chosen independently on both sides.
    schema = json.loads(json.dumps(schema))
    anchor = schema["$defs"]["temporal_anchor"]["oneOf"][0]
    if anchor:
        anchor.setdefault("properties", {})["request_source"] = {
            "type": "string",
            "description": "Source of the request whose time anchors this relative requirement; spelling is not scored.",
        }

    async def extract_role(role, record, fn):
        instructions = definition.instructions() + "\n" + record.context["policy"]
        path = directory / (role + ".json")
        key = digest(
            {
                "input": {
                    "text": record.text,
                    "context": record.context,
                    "metadata": record.metadata,
                },
                "schema": schema,
                "profile": config.profile(role).model_dump(),
                "policy": instructions,
                "generation_version": GENERATION_VERSION,
                "max_repairs": EXTRACTION_MAX_REPAIRS,
                "validation_error_format_version": VALIDATION_ERROR_FORMAT_VERSION,
            }
        )
        previous = json.loads(path.read_text()) if path.exists() else {}
        if previous.get("input_key") == key and previous.get("status") == "complete":
            return previous
        model = DiagnosticJsonModel(config, role, directory / "requests", budget, slots)
        mc = ModelConfig(
            model=config.profile(role).model,
            api_base=config.profile(role).api_base,
            reasoning_effort=config.profile(role).args.get("reasoning_effort"),
        )
        artifact = await fn(
            record,
            schema,
            instructions,
            profile,
            model,
            mc,
            validation,
            definition.definition_metadata(),
        )
        artifact["input_key"] = key
        artifact["artifact_sha256"] = digest(artifact)
        write_json(path, artifact)
        return artifact

    extracted = (
        asyncio.create_task(extract_role("gt", a, build_gt)),
        asyncio.create_task(extract_role("prediction", b, extract_prediction)),
    )
    path = directory / "evaluation.content.json"
    previous = json.loads(path.read_text()) if path.exists() else None
    try:
        verdict = await evaluate(
            {"id": a.id, "input": asdict(a)},
            {"id": b.id, "input": asdict(b)},
            profile,
            DiagnosticJsonModel(
                config, "evaluation", directory / "requests", budget, slots
            ),
            ModelConfig(
                model=config.profile("evaluation").model,
                api_base=config.profile("evaluation").api_base,
                reasoning_effort=config.profile("evaluation").args.get(
                    "reasoning_effort"
                ),
            ),
            schema,
            validation,
            definition.definition_metadata(),
            previous,
            extractions=extracted,
        )
        gt, _ = await asyncio.gather(*extracted)
    finally:
        for job in extracted:
            if not job.done():
                job.cancel()
        await asyncio.gather(*extracted, return_exceptions=True)
    write_json(path, verdict)
    write_json(directory / "evaluation.json", verdict)
    result = score_record(verdict)
    result.update(
        version=PIPELINE_VERSION,
        scope=a.context["scope"],
        annotation_status=gt.get("annotation_status"),
        semantic_coverage="not_checked",
    )
    write_json(directory / "scores.json", result)
    return result
