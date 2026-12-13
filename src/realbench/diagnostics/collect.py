"""Trial-local observation at existing environment and media boundaries."""

import base64
import copy
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from realbench.data_model.diagnostics import (
    DiagnosticEvidence,
    OperationEvidence,
    UserInput,
)
from realbench.diagnostics.intent.io import digest, write_json, write_jsonl
from realbench.diagnostics.state.capture import DialogueCapture
from realbench.utils.errors import error_detail


class EvidenceRecorder:
    """Copy executing state under the environment lock; persist outside it."""

    def __init__(self, environment, task, directory):
        self.environment, self.task, self.directory = environment, task, Path(directory)
        self.operations, self.frames, self.errors = [], {}, []
        self.frame_labels = {}
        self.state_events = []
        self.state_event_times = []
        self.dialogue_capture = DialogueCapture(self.state_event)
        self.media_ticks = []
        self.media_times = []
        self.writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="realbench-evidence"
        )
        self.pending = []
        self.lock = threading.RLock()
        self.state_event_condition = threading.Condition(self.lock)
        self.closed = False
        self.origin = time.monotonic()
        self.initial_frame = self.capture("initial")

    def state_event(
        self,
        kind,
        role,
        content,
        visible_to,
        event_id=None,
        *,
        timestamp=None,
        metadata=None,
    ):
        """Capture native order at existing hooks; no extra evaluation occurs."""
        with self.state_event_condition:
            event = dict(
                event_id=event_id or f"event:{len(self.state_events)}",
                kind=kind,
                role=role,
                content=copy.deepcopy(content),
                visible_to=list(visible_to),
                timestamp=time.monotonic() if timestamp is None else timestamp,
                sequence=len(self.state_events),
                source="realbench-state-events/2",
                metadata=copy.deepcopy(metadata or {}),
            )
            self.state_events.append(event)
            self.state_event_times.append(time.monotonic())
            self.state_event_condition.notify()

    def message_event(
        self, kind, role, content, visible_to, event_id=None, *, metadata=None
    ):
        """Publish a delivered user/Agent message to the state sidecar."""
        self.state_event(
            kind, role, content, visible_to, event_id=event_id, metadata=metadata
        )

    def finish_dialogue(self, final_live=None):
        """Seal the transported dialogue prefix before draining the state worker."""
        try:
            self.dialogue_capture.finish(final_live, released=time.monotonic())
        except Exception as exc:
            self.errors.append(
                {
                    "kind": "state_dialogue_capture",
                    "error": type(exc).__name__,
                    "error_detail": error_detail(exc, include_message=True),
                }
            )

    def tool_delivered(self, call_id, viewer="agent", *, delivery=None):
        """Record delivery, with the wire payload and recipient when observed."""
        self.state_event(
            "tool_delivered",
            viewer,
            dict(call_id=call_id),
            [viewer],
            event_id="delivered:" + call_id,
            metadata={"tool_delivery": delivery} if delivery is not None else None,
        )

    def now(self):
        runtime = getattr(self.environment, "scenario_runtime", None)
        return runtime.time() if runtime is not None else time.monotonic() - self.origin

    def frame(self, apps=None):
        tools = self.environment.tools
        if hasattr(tools, "apps"):
            from realbench.domains.gaia2.tools import json_value

            states = {
                name: json_value(app.get_state())
                for name, app in tools.apps.items()
                if name != "Files" and (apps is None or name in apps)
            }
            if "Files" in tools.apps and (apps is None or "Files" in apps):
                tools.refresh_db(include_files=True)
                states["Files"] = copy.deepcopy(tools.db.apps["Files"])
            return states
        db = getattr(tools, "db", None)
        return db.model_dump(mode="json") if db is not None else {}

    def capture(self, label, apps=None):
        try:
            value = self.frame(apps)
            if len(json.dumps(value)) > 64 * 1024 * 1024:
                raise ValueError("state_frame_exceeds_64_mib")
            key = digest(value)
            self.frame_labels[label] = key
            with self.lock:
                if key not in self.frames:
                    self.frames[key] = value
                    self.pending.append(
                        self.writer.submit(
                            write_json,
                            self.directory / "state-frames" / (key + ".json"),
                            value,
                        )
                    )
            return key
        except Exception as exc:
            self.errors.append(
                {
                    "kind": "state_capture",
                    "label": label,
                    "error": type(exc).__name__,
                    "error_detail": error_detail(exc, include_message=True),
                }
            )
            return None

    def before(self, message, arguments):
        fn = self.environment.tools.tools.get(message.name)
        kind = getattr(fn, "__tool_type__", None)
        # Use the original Gaia2 operation metadata, never mutates_state.
        native = getattr(self.environment.tools, "_operations", {}).get(message.name)
        if native is not None:
            kind = "WRITE" if native.write_operation else "READ"
        elif message.name.startswith("System__"):
            kind = "SYSTEM"
        else:
            kind = getattr(kind, "value", kind) or "UNKNOWN"
        kind = str(kind).upper()
        if kind not in {"READ", "WRITE", "SYSTEM"}:
            kind = "UNKNOWN"
        app = message.name.split("__")[0]
        selected = (
            {app, "Files"}
            if any("path" in k or "attachment" in k for k in arguments)
            else {app}
        )
        before = (
            self.capture("before:" + message.id, selected) if kind == "WRITE" else None
        )
        if message.requestor == "assistant":
            self.state_event(
                "tool_requested",
                "backend",
                dict(call_id=message.id, name=message.name, arguments=arguments),
                ["backend"],
                event_id="request:" + message.id,
            )
        from realbench.diagnostics.execution.provenance import stage_at_time

        started = self.now()
        stage, _ = stage_at_time(
            getattr(getattr(self, "stage_tracker", None), "rows", []), started
        )
        return {
            "started": started,
            "stage": stage,
            "kind": kind,
            "app": app,
            "before": before,
            "apps": selected,
        }

    def after(self, token, message, arguments, result):
        after = (
            self.capture("after:" + message.id, token["apps"])
            if token["kind"] == "WRITE"
            else None
        )
        try:
            content = json.loads(result.content)
        except (TypeError, ValueError):
            content = result.content
        # Make the operation available before the reader sees tool_completed.
        self.operations.append(
            OperationEvidence(
                call_id=message.id,
                name=message.name,
                app=token["app"],
                kind=token["kind"],
                raw_arguments=copy.deepcopy(message.arguments),
                arguments=copy.deepcopy(arguments),
                result=content,
                error=result.error,
                started=token["started"],
                stage=token.get("stage"),
                ended=self.now(),
                before_frame=token["before"],
                after_frame=after,
                requestor=message.requestor,
            )
        )
        if message.requestor == "assistant":
            self.state_event(
                "tool_completed",
                "environment",
                dict(
                    call_id=message.id,
                    name=message.name,
                    result=content,
                    error=result.error,
                ),
                [],
                event_id="completed:" + message.id,
            )

    def media(
        self,
        user_chunk,
        agent_chunk,
        started,
        ended,
        duration,
        input_audio=None,
        input_format=None,
    ):
        """Record exactly the input consumed and output played by the agent tick."""
        from realbench.data_model.message import Tick

        if input_audio is not None:
            if user_chunk is None:
                from realbench.data_model.message import UserMessage

                user_chunk = UserMessage(role="user", contains_speech=False)
            user_chunk = user_chunk.model_copy(
                update={
                    "audio_content": base64.b64encode(input_audio).decode(),
                    "audio_format": input_format,
                }
            )
        self.media_ticks.append(
            Tick(
                tick_id=len(self.media_ticks),
                timestamp=agent_chunk.timestamp,
                tick_duration_seconds=duration,
                user_chunk=copy.deepcopy(user_chunk),
                agent_chunk=copy.deepcopy(agent_chunk),
            )
        )
        self.media_times.append((started, ended))
        try:
            tick_id = self.media_ticks[-1].tick_id
            self.dialogue_capture.observe("user", user_chunk, tick_id, started, ended)
            self.dialogue_capture.observe("agent", agent_chunk, tick_id, started, ended)
        except Exception as exc:
            # Optional diagnostics must not terminate the live interaction.
            self.errors.append(
                {
                    "kind": "state_dialogue_capture",
                    "error": type(exc).__name__,
                    "error_detail": error_detail(exc, include_message=True),
                }
            )

    def stage(self, label):
        self.capture(label)

    def close(self):
        if self.closed:
            return
        self.finish_dialogue()
        self.closed = True
        self.final_frame = self.capture("final")
        self.writer.shutdown(wait=True)
        for pending in self.pending:
            try:
                pending.result()
            except Exception as exc:
                self.errors.append(
                    {
                        "kind": "state_write",
                        "error": type(exc).__name__,
                        "error_detail": error_detail(exc, include_message=True),
                    }
                )


class StateEventReader:
    """Read the recorder's append-only event buffer from a background thread."""

    def __init__(self, recorder: EvidenceRecorder, stability_seconds: float = 0):
        self.recorder = recorder
        self.stability_seconds = stability_seconds
        self.end_sequence: int | None = None

    def __iter__(self):
        condition = self.recorder.state_event_condition
        sequence = 0
        while True:
            with condition:
                condition.wait_for(
                    lambda: self.end_sequence is not None
                    or sequence < len(self.recorder.state_events)
                )
                if sequence == self.end_sequence:
                    return
                recorded_at = self.recorder.state_event_times[sequence]
                delay = recorded_at + self.stability_seconds - time.monotonic()
                if delay > 0 and self.end_sequence is None:
                    condition.wait_for(
                        lambda: self.end_sequence is not None, timeout=delay
                    )
                event = self.recorder.state_events[sequence]
            sequence += 1
            yield event, recorded_at

    def close(self):
        """Wake the reader to consume the remaining captured events."""
        with self.recorder.state_event_condition:
            if self.end_sequence is None:
                self.end_sequence = len(self.recorder.state_events)
            self.recorder.state_event_condition.notify_all()


def delivered_inputs(
    simulation,
    task,
    index_offset=0,
    *,
    media_times=(),
    groundedness=False,
    handoff_timing=False,
):
    """Read delivered content only; partial source scripts are never whole inputs."""
    from realbench.utils.transcript.audio_text import (
        extract_delivered_text,
        merge_audio_script_gold,
    )
    from realbench.utils.transcript.views import utterance_groups, utterance_interrupted
    from realbench.voice.audio_activity import speech_evidence

    shared = speech_evidence(simulation.ticks or [])
    result = []
    caller_groups = []
    stages = (simulation.info or {}).get("scenario_series", {}).get("stages", [])
    duration = (
        (simulation.ticks[0].tick_duration_seconds or 0.2) if simulation.ticks else 0
    )
    if simulation.ticks:
        for speaker in ("caller", "agent"):
            for group in utterance_groups(
                simulation.ticks, speaker, split_live_responses=groundedness
            ):
                if not any(c.contains_speech for c in group.chunks):
                    continue
                gold = merge_audio_script_gold(
                    [c.audio_script_gold for c in group.chunks]
                )
                text = "".join(
                    c.content or "" for c in group.chunks if c.contains_speech
                )
                missing = False
                if gold:
                    text, missing = extract_delivered_text(gold)
                raw = group.chunks[0].raw_data
                live = raw.get("live_segment", {}) if isinstance(raw, dict) else {}
                unavailable = live.get("audio_alignment_error")
                # Actual recorded speech without finalized ASR is missing
                # evidence, not silence. Keep a placeholder so downstream
                # diagnostics cannot quietly ignore the untranscribed reply.
                if not text and speaker == "agent":
                    unavailable = unavailable or "missing_delivered_agent_transcript"
                if (not text and not unavailable and not missing) or any(
                    s in text
                    for s in ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
                ):
                    continue
                start, end = (
                    group.start_index * duration,
                    (group.end_index + 1) * duration,
                )
                monotonic_interval = None
                if shared is not None:
                    if speaker == "caller":
                        if handoff_timing:
                            # One voice event may span several separately delivered
                            # utterances. Use the speech packets of this group.
                            pieces = [
                                [a - shared["origin"], b - shared["origin"]]
                                for i in range(group.start_index, group.end_index + 1)
                                for packet in (
                                    getattr(
                                        simulation.ticks[i].agent_chunk,
                                        "raw_data",
                                        None,
                                    )
                                    or {}
                                ).get("media_timeline", [])
                                if packet["role"] == "user"
                                for a, b in packet.get("speech_intervals", [])
                            ]
                        else:
                            pieces = [
                                piece
                                for turn in shared["user_turns"]
                                if turn["start_tick"] <= group.end_index
                                and turn["end_tick"] > group.start_index
                                for piece in turn["intervals"]
                            ]
                    elif live.get("speech_start_us") is not None:
                        pieces = [
                            [live["speech_start_us"] / 1e6, live["speech_end_us"] / 1e6]
                        ]
                    else:
                        pieces = [
                            piece
                            for i in range(group.start_index, group.end_index + 1)
                            for piece in (
                                getattr(
                                    simulation.ticks[i].agent_chunk, "raw_data", None
                                )
                                or {}
                            ).get("speech_intervals", [])
                        ]
                        pieces = [
                            [a - shared["origin"], b - shared["origin"]]
                            for a, b in pieces
                        ]
                    if pieces:
                        start, end = (
                            min(a for a, b in pieces),
                            max(b for a, b in pieces),
                        )
                        monotonic_interval = (
                            shared["origin"] + start,
                            shared["origin"] + end,
                        )
                elif group.end_index < len(media_times):
                    monotonic_interval = (
                        media_times[group.start_index][0],
                        media_times[group.end_index][1],
                    )
                stage = None
                for row in stages:
                    # Tick sequence is authoritative for media-stage membership.
                    if (
                        row.get("started")
                        and row["started"]["index"] <= group.start_index + index_offset
                    ):
                        stage = row["stage"]
                interrupted = utterance_interrupted(group.chunks) or (
                    speaker == "caller"
                    and not any(c.is_final_chunk for c in group.chunks)
                )
                result.append(
                    UserInput(
                        id=(live.get("segment_id") if groundedness else None)
                        or f"{speaker}:{group.start_tick}",
                        event_id=next(
                            (
                                (c.raw_data or {}).get("scenario_input_id")
                                for c in group.chunks
                                if (c.raw_data or {}).get("scenario_input_id")
                            ),
                            None,
                        ),
                        text=text,
                        started=start,
                        ended=end,
                        stage=stage,
                        complete=not (interrupted or missing),
                        role="user" if speaker == "caller" else "assistant_context",
                        unavailable_reason=unavailable
                        or (
                            "partial_delivery_text_unverified"
                            if interrupted and speaker == "caller" and not gold
                            else None
                        ),
                        monotonic_interval=monotonic_interval
                        if groundedness or handoff_timing
                        else None,
                    )
                )
                if groundedness and speaker == "caller" and monotonic_interval:
                    caller_groups.append((result[-1], group))
        replies = [
            row
            for row in result
            if row.role == "assistant_context" and row.monotonic_interval is not None
        ]
        for caller, group in caller_groups:
            start, end = caller.monotonic_interval
            overlapping = [
                reply for reply in replies if start < reply.monotonic_interval[0] < end
            ]
            if not overlapping:
                continue
            chunks = []
            group_chunks = {id(chunk) for chunk in group.chunks}
            for index in range(group.start_index, group.end_index + 1):
                tick = simulation.ticks[index]
                if id(tick.user_chunk) not in group_chunks:
                    continue
                raw = tick.agent_chunk.raw_data or {} if tick.agent_chunk else {}
                delivered_at = (
                    max(
                        (
                            packet["end"]
                            for packet in raw.get("media_timeline", [])
                            if packet["role"] == "user"
                            and set(packet.get("utterance_ids", ()))
                            & set(tick.user_chunk.utterance_ids or ())
                        ),
                        default=None,
                    )
                    if shared
                    else media_times[index][1]
                    if index < len(media_times)
                    else None
                )
                if delivered_at is None:
                    break
                chunks.append((delivered_at, tick.user_chunk))
            for reply in overlapping:
                heard = [
                    chunk
                    for delivered_at, chunk in chunks
                    if delivered_at < reply.monotonic_interval[0]
                ]
                gold = merge_audio_script_gold(
                    [chunk.audio_script_gold for chunk in heard]
                )
                prefix = (
                    extract_delivered_text(gold)[0]
                    if gold
                    else "".join(
                        chunk.content or "" for chunk in heard if chunk.contains_speech
                    )
                )
                if prefix.strip():
                    caller.heard_prefixes[reply.id] = prefix
    else:
        for index, message in enumerate(simulation.messages or []):
            if (
                message.role not in {"user", "assistant"}
                or message.is_tool_call()
                or not message.content
            ):
                continue
            if any(
                s in message.content
                for s in ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
            ):
                continue
            result.append(
                UserInput(
                    id=str(index),
                    event_id=(message.raw_data or {}).get("scenario_input_id"),
                    text=message.content,
                    started=float(index),
                    ended=float(index),
                    role="user" if message.role == "user" else "assistant_context",
                )
            )
    provenance = {
        row["event_id"]: {key: row.get(key) for key in ("source", "purpose")}
        for row in (getattr(simulation, "environment_trace", None) or [])
        if row.get("kind") == "user"
        and row.get("event_id")
        and row.get("source") is not None
    }
    for row in result:
        if row.role == "user" and row.event_id in provenance:
            row.source = provenance[row.event_id]["source"]
            row.purpose = provenance[row.event_id]["purpose"]
    from realbench.diagnostics.request_changes import request_stage_inputs

    result = request_stage_inputs(result, stages)
    return sorted(result, key=lambda row: (row.started, row.id))


def collect_audio(simulation, directory, orchestrator=None):
    """Persist the actual tick playback, with a monotonic-to-media mapping."""
    if not simulation.ticks:
        return {"status": "not_applicable", "reason": "text_run"}

    from realbench.voice.audio_activity import CONFIG as activity_config
    from realbench.voice.audio_activity import VERSION as activity_version
    from realbench.voice.audio_activity import speech_evidence

    shared = speech_evidence(simulation.ticks)
    if shared is not None:
        rows, channels = [], {"user": bytearray(), "agent": bytearray()}
        for tick in simulation.ticks:
            raw = getattr(tick.agent_chunk, "raw_data", None) or {}
            for packet in raw.get("media_timeline", []):
                role = packet["role"]
                data = base64.b64decode(packet["audio"])
                start, end = packet["start"], packet["end"]
                row = dict(
                    start=start - shared["origin"],
                    end=end - shared["origin"],
                    monotonic_start=start,
                    monotonic_end=end,
                    user=None,
                    agent=None,
                )
                row[role] = dict(
                    offset=len(channels[role]),
                    bytes=len(data),
                    format=packet["format"],
                    utterance_ids=packet.get("utterance_ids", []),
                )
                if "received_monotonic" in packet:
                    row["received_monotonic"] = packet["received_monotonic"]
                channels[role].extend(data)
                rows.append(row)
        rows.sort(key=lambda r: (r["start"], r["end"]))
        for role, data in channels.items():
            (directory / (role + ".audio")).write_bytes(data)
        write_jsonl(directory / "audio-timeline.jsonl", rows)
        return dict(
            status="collected",
            duration=shared["duration"],
            timeline=rows,
            files={r: r + ".audio" for r in channels},
            activity=dict(shared, config=activity_config, version=activity_version),
            time_basis="direct_media_events",
        )

    rows, channels = [], {"user": bytearray(), "agent": bytearray()}
    position = 0.0
    mapping = (
        getattr(orchestrator.environment, "_diagnostic_media_timeline", [])
        if orchestrator
        else []
    )
    for index, tick in enumerate(simulation.ticks):
        duration = tick.tick_duration_seconds or 0.2
        row = {"tick": tick.tick_id, "start": position, "end": position + duration}
        if tick.tick_id in mapping:
            row["monotonic_start"], row["monotonic_end"] = mapping[tick.tick_id]
        for role, chunk in (("user", tick.user_chunk), ("agent", tick.agent_chunk)):
            if chunk is None or not chunk.audio_content:
                row[role] = None
                continue
            raw = base64.b64decode(chunk.audio_content)
            fmt = chunk.audio_format
            row[role] = {
                "offset": len(channels[role]),
                "bytes": len(raw),
                "format": fmt.model_dump(mode="json"),
                "utterance_ids": chunk.utterance_ids or [],
            }
            channels[role].extend(raw)
        rows.append(row)
        position += duration
    for role, data in channels.items():
        (directory / (role + ".audio")).write_bytes(data)
    write_jsonl(directory / "audio-timeline.jsonl", rows)
    return {
        "status": "collected",
        "duration": position,
        "timeline": rows,
        "files": {r: r + ".audio" for r in channels},
    }


def runtime_facts(summary):
    """Copy a runtime envelope without embedding post-run grading outputs."""
    return (
        copy.deepcopy({k: v for k, v in summary.items() if k != "scores"})
        if summary is not None
        else None
    )


def finalize_evidence(orchestrator, simulation, recorder, directory):
    """Seal evidence before model grading; an incomplete source remains explicit."""
    from realbench.data_model.diagnostics import BackendInput

    directory = Path(directory)
    recorder.close()
    metrics_config = getattr(recorder, "metrics_config", None) or {}
    grounding = metrics_config.get("state_management") == "grounding"
    handoff_timing = "r03" in metrics_config.get("measures", [])
    source = getattr(
        orchestrator.agent,
        "get_diagnostic_evidence",
        lambda: {"status": "not_applicable"},
    )()
    inputs = [
        BackendInput.model_validate(row) for row in source.get("backend_inputs", [])
    ]
    media_simulation = simulation
    if recorder.media_ticks:
        media_simulation = simulation.model_copy(update={"ticks": recorder.media_ticks})
        orchestrator.environment._diagnostic_media_timeline = dict(
            enumerate(recorder.media_times)
        )

    language_context = getattr(simulation, "language_context", None)
    language_context = (
        language_context.model_dump(mode="json") if language_context is not None else {}
    )
    evidence = DiagnosticEvidence(
        simulation_id=simulation.id,
        task_id=simulation.task_id,
        domain=orchestrator.environment.get_domain_name(),
        user_inputs=delivered_inputs(
            media_simulation,
            orchestrator.task,
            index_offset=1 if recorder.media_ticks else 0,
            media_times=recorder.media_times if grounding or handoff_timing else (),
            groundedness=grounding,
            handoff_timing=handoff_timing,
        ),
        backend_inputs=inputs,
        backend_status=source.get("status", "not_applicable"),
        backend_reason=source.get("reason"),
        operations=recorder.operations,
        frames=recorder.frames,
        stages=(simulation.info or {}).get("scenario_series", {}),
        source={
            "task_sha256": digest(orchestrator.task.model_dump(mode="json")),
            "language": language_context.get("language"),
            "task_set_name": language_context.get("task_selection", {}).get(
                "task_set_name"
            ),
            "metrics_config": getattr(recorder, "metrics_config", None),
            "communicate_scoring": getattr(recorder, "communicate_scoring", None),
            "state_backend_observations": source.get("state_observations", []),
            "backend_stage_tracking": source.get("backend_stage_tracking", False),
            "backend_stages": source.get("backend_stages", []),
            "active_metrics": runtime_facts(
                (simulation.info or {}).get("active_metrics")
            ),
            "scenario_mechanisms": runtime_facts(
                (simulation.info or {}).get("scenario_mechanisms")
            ),
            "interaction_variant": orchestrator.task.scenario.async_interaction
            if orchestrator.task.scenario
            else None,
            "final_frame": getattr(recorder, "final_frame", None),
            "initial_frame": recorder.initial_frame,
            "frame_labels": recorder.frame_labels,
            "scenario_monotonic_origin": getattr(
                getattr(orchestrator.environment, "scenario_runtime", None),
                "_origin",
                None,
            ),
            "scenario_start_time": orchestrator.task.scenario.start_time
            if orchestrator.task.scenario
            else None,
            "termination_reason": simulation.termination_reason.value,
        },
        errors=recorder.errors,
        complete=simulation.termination_reason.value
        not in {"infrastructure_error", "user_error", "unexpected_error"},
    )
    from realbench.diagnostics.execution.order import with_journal_order

    evidence = with_journal_order(evidence, simulation)
    from realbench.diagnostics.execution.provenance import with_execution_provenance

    evidence = with_execution_provenance(evidence, simulation)
    try:
        evidence.audio = collect_audio(media_simulation, directory, orchestrator)
    except Exception as exc:
        evidence.audio = {
            "status": "unavailable",
            "reason": type(exc).__name__,
            "error_detail": error_detail(exc, include_message=True),
        }
    from realbench.diagnostics.state.events import recorded_events

    if grounding:
        from realbench.diagnostics.state.window_graph import tool_definitions

        evidence.source["dialogue_time_basis"] = (
            "media_seconds" if media_simulation.ticks else "message_index"
        )
        if policy := getattr(orchestrator.agent, "domain_policy", None):
            evidence.source["groundedness_policy"] = policy
        evidence.state_events = (
            recorder.state_events
            if media_simulation.ticks
            else recorded_events(
                media_simulation,
                evidence,
                (),
                initial_context=getattr(recorder, "initial_text_messages", 0),
            )
        )
        evidence.source["state_capabilities"] = tool_definitions(
            orchestrator.environment
        )
    elif getattr(recorder, "metrics_config", {}).get("state_management") in {
        "window_graph",
    }:
        from realbench.diagnostics.state.window_graph import tool_definitions

        evidence.state_events = recorder.state_events
        evidence.source["state_capabilities"] = tool_definitions(
            orchestrator.environment
        )
    else:
        evidence.state_events = recorded_events(
            media_simulation, evidence, recorder.state_events
        )
        evidence.source["state_capabilities"] = {
            name: tool.openai_schema["function"]
            for name, tool in orchestrator.environment.tools.tools.items()
            if hasattr(tool, "openai_schema")
        }
    evidence.source["state_event_version"] = "realbench-state-events/2"
    write_jsonl(
        directory / "user-inputs.jsonl",
        [x.model_dump(mode="json") for x in evidence.user_inputs],
    )
    write_jsonl(
        directory / "backend-inputs.jsonl",
        [x.model_dump(mode="json") for x in evidence.backend_inputs],
    )
    write_jsonl(
        directory / "operations.jsonl",
        [x.model_dump(mode="json") for x in evidence.operations],
    )
    write_json(directory / "evidence.json", evidence.model_dump(mode="json"))
    files = {
        p.relative_to(directory).as_posix(): __import__("hashlib")
        .sha256(p.read_bytes())
        .hexdigest()
        for p in directory.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    write_json(
        directory / "manifest.json",
        {"version": evidence.version, "files": files, "errors": evidence.errors},
    )
    return evidence
