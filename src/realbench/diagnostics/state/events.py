"""Normalize recorded causal order without comparing independent clocks."""

from copy import deepcopy

from realbench.data_model.diagnostics import DiagnosticEvidence
from realbench.diagnostics.state.capture import CAPTURE_VERSION
from realbench.diagnostics.state.models import DialogueEvent
from realbench.utils.recorded_versions import recorded_version

EVENT_VERSION = "realbench-state-events/2"


def instruction_fields(task):
    """Read private initial context only for legacy callers, not scoring prompts."""
    value = getattr(getattr(task, "user_scenario", None), "instructions", None)
    return (
        value.model_dump(mode="json")
        if hasattr(value, "model_dump")
        else {"task_instructions": str(value or "")}
    )


def build_events(task, evidence):
    """Use recorded sequence for text, one local monotonic clock for media."""
    if evidence.state_events:
        events = [DialogueEvent.model_validate(row) for row in evidence.state_events]
        _restore_stage_deliveries(events, evidence)
        return events
    # Old evidence cannot relate dialogue indices and tool runtime seconds.
    # Preserve only the known dialogue order. Do not attach late tool results.
    return [
        DialogueEvent(
            event_id=r.id,
            kind="user_turn" if r.role == "user" else "agent_turn",
            role="user" if r.role == "user" else "agent",
            sequence=i,
            content=r.text,
            visible_to=["agent"],
            source="legacy_dialogue",
            metadata={
                "incomplete": bool(r.unavailable_reason) or not r.complete,
                "scenario_input_id": r.event_id if _is_request_delivery(r) else None,
            },
        )
        for i, r in enumerate(
            sorted(evidence.user_inputs, key=lambda r: (r.started, r.id))
        )
        if r.text
    ]


def _is_request_delivery(row):
    return row.purpose == "stage_request" or (
        row.source == "interaction_variant" and row.purpose == "followup"
    )


def _restore_stage_deliveries(events, evidence):
    """Recover request metadata for archived events with delivery evidence."""
    origin = evidence.audio.get("activity", {}).get("origin")
    captured = {
        event.event_id: index
        for index, event in enumerate(events)
        if event.kind == "user_turn"
    }
    registered = {event.metadata.get("scenario_input_id") for event in events}
    incomplete = {
        row["event_id"]
        for row in evidence.stages.get("stages", [])
        if row.get("event_id") and not row.get("completed")
    }
    for row in evidence.user_inputs:
        if (
            not _is_request_delivery(row)
            or not row.event_id
            or row.event_id in registered
            or row.event_id in incomplete
            or not row.complete
            or row.unavailable_reason
        ):
            continue
        if origin is None:
            index = captured.get(f"message:{row.id}")
            if index is not None:
                events[index].metadata["scenario_input_id"] = row.event_id
                registered.add(row.event_id)
            continue
        first = captured.get(row.id.replace("caller:", "dialogue:user:", 1))
        if first is None:
            continue
        if (
            recorded_version(events[first].metadata.get("capture_version"))
            == CAPTURE_VERSION
        ):
            continue
        # The grouped audio evidence supplies the speech end, while State
        # intervals include the last transported chunk. Use interval overlap.
        end = origin + row.ended
        segments = []
        for event in events[first:]:
            if event.kind != "user_turn":
                continue
            interval = event.metadata.get("interval")
            if not interval or interval[0] >= end:
                break
            if event.metadata.get("incomplete") or not isinstance(event.content, str):
                segments = []
                break
            segments.append(event)
        if segments:
            segments[-1].metadata.update(
                scenario_input_id=row.event_id,
                scenario_request_text=" ".join(event.content for event in segments),
            )
            registered.add(row.event_id)


def recorded_events(simulation, evidence, operation_events, *, initial_context=None):
    """Build text from full messages; voice from delivery clocks and call IDs."""
    result = []

    def add(id, kind, role, content, visible, at=None, **metadata):
        result.append(
            dict(
                event_id=id,
                kind=kind,
                role=role,
                content=content,
                visible_to=visible,
                timestamp=at,
                source=EVENT_VERSION,
                sequence=len(result),
                metadata=metadata,
            )
        )

    operations = {op.call_id: op for op in evidence.operations}
    if not simulation.ticks:
        for i, message in enumerate(getattr(simulation, "messages", [])):
            if message.role in ("user", "assistant"):
                if (
                    message.content
                    and (initial_context is None or not message.is_tool_call())
                    and not any(
                        s in message.content
                        for s in ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
                    )
                ):
                    add(
                        f"message:{i}",
                        "user_turn" if message.role == "user" else "agent_turn",
                        "user" if message.role == "user" else "agent",
                        message.content,
                        ["agent"],
                        scenario_input_id=(message.raw_data or {}).get(
                            "scenario_input_id"
                        )
                        if message.role == "user"
                        else None,
                        **(
                            {"context_only": i < initial_context}
                            if initial_context is not None
                            else {}
                        ),
                    )
                for call in (
                    (getattr(message, "tool_calls", None) or [])
                    if message.role == "assistant"
                    else []
                ):
                    add(
                        "request:" + call.id,
                        "tool_requested",
                        "agent",
                        dict(call_id=call.id, name=call.name, arguments=call.arguments),
                        ["agent"],
                    )
            elif message.role == "tool" and message.requestor == "assistant":
                op = operations.get(message.id)
                content = dict(
                    call_id=message.id,
                    name=op.name if op else "",
                    result=op.result
                    if op and initial_context is None
                    else message.content,
                    error=op.error if op and initial_context is None else message.error,
                )
                add(
                    "completed:" + message.id,
                    "tool_completed",
                    "environment",
                    content,
                    [],
                )
                add(
                    "delivered:" + message.id,
                    "tool_delivered",
                    "agent",
                    content,
                    ["agent"],
                )
        return result
    # The recorder also carries complete caller utterances and confirmed ASR.
    # Legacy dialogue hooks only recorded final chunks, so reconstruct those
    # from delivered_inputs instead of treating a final chunk as a whole turn.
    captured_dialogue = set()
    for row in operation_events:
        if row["kind"] in {"user_turn", "agent_turn"}:
            if (
                recorded_version((row.get("metadata") or {}).get("capture_version"))
                != CAPTURE_VERSION
            ):
                continue
            captured_dialogue.add(row["kind"])
        # Dialogue content is a string; tool payloads are dictionaries. Copy
        # both without changing their types or mutating the online event log.
        row = deepcopy(row)
        row["sequence"] = len(result)
        if row["kind"] == "tool_delivered":
            op = operations.get(row["content"]["call_id"])
            if op is not None:
                row["content"].update(
                    name=op.name, result=deepcopy(op.result), error=op.error
                )
        result.append(row)
    origin = evidence.audio.get("activity", {}).get("origin")
    if origin is None and not captured_dialogue:
        return []  # no basis for comparing legacy media with runtime seconds
    for row in evidence.user_inputs:
        kind = "user_turn" if row.role == "user" else "agent_turn"
        if kind in captured_dialogue or origin is None:
            continue
        if not row.text and not row.unavailable_reason:
            continue
        user = row.role == "user"
        add(
            row.id,
            kind,
            "user" if user else "frontend",
            row.text,
            ["frontend"],
            origin + (row.ended if user else row.started),
            incomplete=bool(row.unavailable_reason) or not row.complete,
            interval=[origin + row.started, origin + row.ended],
            scenario_input_id=row.event_id if _is_request_delivery(row) else None,
        )
    # Backend input logs describe actual accepted delegations, not completed work.
    for observation in evidence.source.get("state_backend_observations", []):
        at = observation.get("received_monotonic")
        if at is None:
            continue
        identity = str(
            observation.get("call_id") or observation.get("event_id") or len(result)
        )
        kind = observation.get("kind")
        if kind == "native_operation_started":
            add(
                "native-request:" + identity,
                "tool_requested",
                "frontend",
                dict(
                    call_id="native:" + identity,
                    name=observation.get("operation") or "task_management",
                    arguments=observation.get("arguments") or {},
                ),
                ["frontend"],
                at,
            )
        elif kind == "native_operation_completed":
            add(
                "native-delivered:" + identity,
                "tool_delivered",
                "frontend",
                dict(
                    call_id="native:" + identity,
                    result=observation.get("result"),
                    error=observation.get("success") is False,
                ),
                ["frontend"],
                at,
            )
        else:
            # Passive lifecycle observation is evaluator evidence, not proof of
            # frontend notification. It cannot ground a frontend claim.
            add(
                "observation:" + identity,
                "backend_observation",
                "backend",
                observation,
                [],
                at,
            )
    for row in evidence.backend_inputs:
        if row.internal or row.accepted is not True:
            continue
        # No clock mapping from an independent provider clock is assumed.
        at = (
            row.content.get("received_monotonic")
            if isinstance(row.content, dict)
            else None
        )
        if at is not None:
            add(
                "backend:" + row.id,
                "backend_observation",
                "backend",
                row.content,
                ["backend"],
                at,
            )
    # Equal timestamps: behaviors before completions/deliveries, conservatively.
    priority = {
        "tool_requested": 0,
        "agent_turn": 0,
        "tool_completed": 1,
        "tool_delivered": 2,
        "user_turn": 2,
    }
    result.sort(
        key=lambda r: (r["timestamp"], priority.get(r["kind"], 1), r["sequence"])
    )
    for i, row in enumerate(result):
        row["sequence"] = i
    return result


def conversation_evidence(simulation, task, domain: str) -> DiagnosticEvidence:
    """Read historical delivered dialogue without reconstructing execution."""
    from realbench.diagnostics.collect import delivered_inputs

    result = DiagnosticEvidence(
        simulation_id=simulation.id,
        task_id=simulation.task_id,
        domain=domain,
        user_inputs=delivered_inputs(simulation, task),
        backend_status="unavailable",
        backend_reason="saved_transcript_only",
        stages=(simulation.info or {}).get("scenario_series", {}),
        source={
            "interaction_evidence_mode": "conversation_only",
            "active_metrics": (simulation.info or {}).get("active_metrics"),
            "interaction_variant": getattr(task.scenario, "async_interaction", None),
            "dialogue_time_basis": "media_seconds"
            if simulation.ticks
            else "message_index",
            "termination_reason": simulation.termination_reason.value,
            "scenario_start_time": task.scenario.start_time if task.scenario else None,
        },
        complete=simulation.termination_reason.value
        not in {"infrastructure_error", "user_error", "unexpected_error"},
    )

    result.state_events = recorded_events(simulation, result, [])
    return result
