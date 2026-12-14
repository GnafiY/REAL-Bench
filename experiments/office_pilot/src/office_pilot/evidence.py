"""Map one recorded office call to the shared post-call diagnostic contract."""

import hashlib
import json
import wave

import numpy as np

from realbench.data_model.diagnostics import (
    BackendInput,
    DiagnosticEvidence,
    OperationEvidence,
    UserInput,
)
from realbench.voice.audio_activity import USER_EVENT_VERSION, detect_speech

from .crud import WRITE_TOOLS
from .office_tools import office_tools


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frontend_tool_receipts(directory):
    """Read completed native frontend calls correlated by Gateway call ID."""
    path = directory / "protocol.jsonl"
    if not path.is_file():
        return None
    ready, requests, completed = False, {}, {}
    for row in rows(path):
        if row.get("type") == "ready":
            ready = True
        event = row.get("event") if row.get("type") == "gateway_event" else row
        if not isinstance(event, dict):
            continue
        if event.get("type") != "tool.call" or event.get("surface") != "frontend":
            continue
        if not (key := event.get("callId")):
            continue
        if event.get("status") == "received":
            requests[key] = event
        elif event.get("status") == "completed" and key in requests:
            request = requests[key]
            if event.get("name") == request.get("name"):
                completed[key] = {
                    "call_id": key,
                    "name": request["name"],
                    "arguments": request.get("arguments"),
                    "result": event.get("result"),
                }
    return list(completed.values()) if ready else None


def backend_boundary(directory, run):
    """Only nonempty transcript increments confirmed by a Responses completion count."""
    if run["simulation"] == "qwen_agent":
        path = directory / "backend_inputs.json"
        if path.exists():
            data = read(path)
            inputs = [
                BackendInput.model_validate(row).model_copy(update={"stage": 0})
                for row in data["backend_inputs"]
            ]
            return data["status"], data.get("reason"), inputs, {}
    path = directory / "protocol.jsonl"
    if run["simulation"] != "gpt-live-client" or not path.exists():
        return "unavailable", "backend_boundary_not_recorded", [], {}
    messages, joined, receipts = {}, {}, {}
    requests = {}
    configured = False
    for row in rows(path):
        event = row["event"]
        direction = row["direction"]
        identifier = event.get("delegation_id")
        if direction == "client_backend_configuration":
            configured = True
        elif direction == "client_delegation" and event["input"]:
            messages[identifier] = event
        elif direction == "client_delegation_joined":
            joined[identifier] = [
                *joined.pop(event["previous_id"], []),
                event["previous_id"],
            ]
        elif direction == "client_backend_request":
            requests[event["request_sequence"]] = (row["timestamp"], event["inputs"])
        elif direction == "client_backend" and event.get("response_id"):
            if "request_sequence" in event:
                sent = requests.get(event["request_sequence"])
                if (
                    sent is None
                    or [item["delegation_id"] for item in sent[1]]
                    != event["new_delegation_ids"]
                ):
                    return "unavailable", "inconsistent_request_receipt", [], {}
                for item in sent[1]:
                    key = item["delegation_id"]
                    if (
                        key not in messages
                        or item["messages"] != messages[key]["input"]
                    ):
                        return "unavailable", "inconsistent_backend_input", [], {}
                    if "clock_epoch" in run:
                        messages[key]["submitted_seconds"] = (
                            sent[0] - run["clock_epoch"]
                        )
            ids = event.get("new_delegation_ids")
            if ids is None:
                ids = [*joined.pop(identifier, []), identifier]
            for key in ids:
                if key in messages:
                    receipts.setdefault(key, event["response_id"])
    inputs = [
        BackendInput(
            id=key,
            logical_id=key,
            time=item.get("submitted_seconds", item["offset_ms"] / 1000),
            stage=0,
            content=item["input"],
            accepted=key in receipts,
        )
        for key, item in messages.items()
    ]
    if not configured or any(not row.accepted for row in inputs):
        return "unavailable", "unconfirmed_backend_delivery", inputs, receipts
    return "complete", None, inputs, receipts


def collect(case, run, directory, db):
    events = list(rows(directory / "events.jsonl"))
    starts = {r["step"]: r for r in events if r["event"] == "user_start"}
    ends = {r["step"]: r["audio_end_ms"] for r in events if r["event"] == "user_end"}
    users, state, ops = [], [], []

    def record(kind, role, ref, content, at, visible, **metadata):
        state.append(
            dict(
                event_id=ref,
                kind=kind,
                role=role,
                content=content,
                timestamp=at,
                visible_to=visible,
                source="office_recording",
                metadata=metadata,
            )
        )

    for step, row in starts.items():
        start = row["at_ms"] / 1000
        end = ends.get(step, row["at_ms"]) / 1000
        uid = f"user-{step}"
        purpose = "stage_request" if step == 1 else "followup"
        if row.get("script_step", step) == 2 and case["bucket"] in ("A", "C"):
            purpose = "non_directed" if case["bucket"] == "A" else "correction"
        users.append(
            UserInput(
                id=uid,
                event_id=uid,
                stage=0,
                text=row["utterance"],
                source=row["source"],
                purpose=purpose,
                started=start,
                ended=end,
                complete=step in ends,
            )
        )
        record(
            "user_turn",
            "user",
            uid,
            row["utterance"],
            end,
            ["agent", "user"],
            interval=[start, end],
            scenario_input_id=uid,
            incomplete=step not in ends,
        )
    asr = directory / "played_asr.json"
    segments = read(asr)["segments"] if asr.is_file() else []
    for index, seg in enumerate(segments):
        uid = f"played-{index}"
        start, end = seg["start_ms"] / 1000, seg["end_ms"] / 1000
        users.append(
            UserInput(
                id=uid,
                text=seg["text"],
                role="assistant_context",
                stage=0,
                started=start,
                ended=end,
                source="played_audio_asr",
                complete=bool(seg["text"].strip()),
            )
        )
        record(
            "agent_turn",
            "agent",
            uid,
            seg["text"],
            end,
            ["agent", "user"],
            interval=[start, end],
            incomplete=not bool(seg["text"].strip()),
        )
    completed = {r["call_id"]: r for r in events if r["event"] == "tool_end"}
    for row in events:
        if row["event"] != "tool_start":
            continue
        key, name, args = row["call_id"], row["name"], row["arguments"]
        result = completed.get(key)
        start = row["at_ms"] / 1000
        end = result["at_ms"] / 1000 if result else run["duration_ms"] / 1000
        payload = dict(call_id=key, name=name, arguments=args)
        record("tool_requested", "agent", "request:" + key, payload, start, ["agent"])
        if result:
            record(
                "tool_delivered",
                "agent",
                "result:" + key,
                dict(payload, result=result["result"], error=not result["ok"]),
                end,
                ["agent"],
            )
        ops.append(
            OperationEvidence(
                call_id=key,
                name=name,
                app="office",
                kind="WRITE" if name in WRITE_TOOLS else "READ",
                raw_arguments=args,
                arguments=args,
                started=start,
                ended=end,
                stage=0,
                result=result["result"] if result else None,
                error=bool(result and not result["ok"]),
            )
        )
    state.sort(key=lambda r: r["timestamp"])
    for i, item in enumerate(state):
        item["sequence"] = i
    audio = {"status": "unavailable", "reason": "missing_call_wav"}
    wav = directory / "call.wav"
    if wav.is_file():
        with wave.open(str(wav)) as stream:
            if stream.getsampwidth() != 2 or stream.getnchannels() != 2:
                raise ValueError("Expected stereo PCM16 call.wav")
            rate = stream.getframerate()
            pcm = np.frombuffer(
                stream.readframes(stream.getnframes()), dtype="<i2"
            ).reshape(-1, 2)
        caller_pcm = pcm[:, 0]
        if run.get("input_noise"):
            with wave.open(str(directory / "caller-clean.wav"), "rb") as track:
                if (
                    track.getnchannels(),
                    track.getsampwidth(),
                    track.getframerate(),
                    track.getnframes(),
                ) != (1, 2, rate, len(pcm)):
                    raise ValueError(
                        "Clean caller reference does not align with call.wav"
                    )
                caller_pcm = np.frombuffer(track.readframes(len(pcm)), dtype="<i2")
        duration = len(pcm) / rate
        activity = []
        for step, row in starts.items():
            if step not in ends:
                continue
            a = round(row["at_ms"] * rate / 1000)
            b = round(ends[step] * rate / 1000)
            spans = [
                [x + a / rate, y + a / rate]
                for x, y in detect_speech(caller_pcm[a:b].tobytes(), rate)
            ]
            if spans:
                kind = (
                    "non_directed" if case["bucket"] == "A" and step == 2 else "formal"
                )
                activity.append(dict(id=f"user-{step}", kind=kind, intervals=spans))
        audio = dict(
            status="collected",
            duration=duration,
            timeline=[
                dict(start=start, end=end, agent=True)
                for start, end in run.get("agent_playback_intervals", [])
            ],
            playback_timeline_recorded="agent_playback_intervals" in run,
            activity=dict(
                origin=0,
                duration=duration,
                user_event_version=USER_EVENT_VERSION,
                user_events=activity,
                user_turns=activity,
                agent_intervals=detect_speech(pcm[:, 1].tobytes(), rate),
                tool_calls=[
                    dict(call_id=o.call_id, started_mono=o.started) for o in ops
                ],
            ),
        )
    try:
        status, reason, inputs, receipts = backend_boundary(directory, run)
    except (ValueError, KeyError, TypeError):
        # A truncated protocol trace invalidates intent evidence only.
        status, reason, inputs, receipts = (
            "unavailable",
            "invalid_backend_trace",
            [],
            {},
        )
    available = office_tools(db)
    schemas = {
        name: available[name].openai_schema["function"]
        for name in case["backend_hooks"]
        if name in available
    }
    return DiagnosticEvidence(
        simulation_id=directory.parent.parent.name + ":" + case["case_id"],
        task_id=case["case_id"],
        domain="office_pilot",
        complete=run["stop"] != "infrastructure_error",
        user_inputs=users,
        operations=ops,
        backend_inputs=inputs,
        backend_status=status,
        backend_reason=reason,
        state_events=state,
        audio=audio,
        stages={
            "stages": [
                dict(
                    stage=0,
                    event_id="user-1",
                    started={"time": starts[1]["at_ms"] / 1000}
                    if 1 in starts
                    else None,
                    completed=all(
                        i in ends for i in range(1, len(case["user_script"]) + 1)
                    ),
                )
            ]
        },
        source=dict(
            language="zh",
            backend_stages=[0] if status == "complete" else [],
            backend_stage_tracking=status == "complete",
            backend_receipts=receipts,
            played_asr_recorded=asr.exists(),
            state_capabilities=schemas,
            task_set_name="office_pilot",
            grading_adapter="office/1",
        ),
    )
