"""Reply obligations for the Compact 100 three-stage release."""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import inf
from pathlib import Path
from typing import TYPE_CHECKING

from realbench.data_model.message import AssistantMessage, UserMessage
from realbench.diagnostics.conciseness.fixed import CATALOG, load_catalog
from realbench.diagnostics.intent.io import digest
from realbench.diagnostics.state.fixed_graph import reference_key
from realbench.orchestrator.modes import CommunicationMode
from realbench.utils.transcript.live import LIVE_PADDING_MS, LIVE_SILENCE_MS

if TYPE_CHECKING:
    from realbench.data_model.semantic_communication import CommunicateScoring
    from realbench.data_model.simulation import SimulationRun
    from realbench.data_model.tasks import Task

COMPACT_REVISION = "compact-100-three-stage-ascii-v4"
COMPACT_SUPPORTED_REVISIONS = frozenset(
    {"compact-100-three-stage-ascii-v3", COMPACT_REVISION}
)
REPLY_ASSERTION_VERSION = "compact-three-stage-replies-v1"


@dataclass(frozen=True)
class ReplyStage:
    """One request and its required, authored answer points."""

    stage: int
    request: str
    request_event_id: str
    required: dict
    reference_reply: str


def load_reply_stages(task: Task, root: Path, manifest: dict) -> list[ReplyStage]:
    """Select the published obligations for the exact Compact task."""
    if len(task.scenario.stages) != 3:
        return []
    selection = manifest["presets"]["compact"]["selection"]
    if task.id not in selection:
        return []
    catalog = load_catalog(root.resolve().parents[2] / CATALOG)
    row = catalog["tasks"].get(task.id)
    if (
        catalog["source"]["tasks_sha256"] != manifest["files"]["tasks.json"]
        or row is None
        or row["reference_key"] != digest([task.scenario.snapshot, reference_key(task)])
    ):
        raise ValueError(f"Compact reply catalog does not match task {task.id}")

    stages = []
    for stage in row["stages"]:
        points = [
            point
            for point in stage["inventory"]["nuggets"]
            if point["necessity"] == "required"
        ]
        if not points or not stage.get("reference_replies"):
            continue
        stages.append(
            ReplyStage(
                stage=stage["stage"],
                request=stage["request"],
                request_event_id=stage["request_event_id"],
                required={
                    point["id"]: {
                        "requirement": point["proposition"],
                        "answer": stage["reference_answers"][point["id"]],
                    }
                    for point in points
                },
                reference_reply=" ".join(
                    reply["text"] for reply in stage.get("reference_replies", ())
                ),
            )
        )
    return stages


def _voice_replies(ticks, boundaries):
    """Locate final ASR fragments by their played sample offsets."""
    playback = []
    fragments = {}
    speech = set()
    activity = defaultdict(list)
    unavailable = set()

    def stage_at(index):
        return bisect_right(boundaries, index) - 1

    for index, tick in enumerate(ticks):
        chunk = tick.agent_chunk
        if chunk is None:
            continue
        raw = chunk.raw_data or {}
        start = raw.get("played_stream_start_ms")
        duration = raw.get("played_stream_duration_ms")
        if start is not None and duration is not None and duration > 0:
            playback.append((start, start + duration, index))
        live = raw.get("live_transcript") or {}
        stage = stage_at(index)
        if raw.get(
            "speech_intervals", live.get("speech_intervals_ms", chunk.contains_speech)
        ):
            speech.add(stage)
        if start is not None:
            origin = raw.get("playback_start_monotonic")
            intervals = live.get("speech_intervals_ms", [])
            if origin is not None and "speech_intervals" in raw:
                intervals = [
                    ((lower - origin) * 1000, (upper - origin) * 1000)
                    for lower, upper in raw["speech_intervals"]
                ]
            activity[stage].extend((start + lo, start + hi) for lo, hi in intervals)
        if (
            live.get("origin") == "recorded_audio"
            and live.get("alignment") == "played_audio"
        ):
            for fragment in live["fragments"]:
                if fragment["speaker"] == "agent" and fragment["text"].strip():
                    key = fragment.get("event_id") or (
                        fragment.get("start_ms"),
                        fragment.get("end_ms"),
                        fragment["text"],
                    )
                    fragments[live["session_id"], key] = (fragment, index)

    starts = [start for start, _, _ in playback]
    replies = defaultdict(list)
    caption_spans = defaultdict(list)
    for fragment, observed_at in sorted(
        fragments.values(),
        key=lambda item: (item[0].get("start_ms") or 0, item[0].get("end_ms") or 0),
    ):
        start, end = fragment.get("start_ms"), fragment.get("end_ms")
        if start is None or end is None or end <= start:
            unavailable.add(stage_at(observed_at))
            continue
        first = bisect_right(starts, start) - 1
        last = bisect_left(starts, end) - 1
        if first < 0 or last < first:
            unavailable.add(stage_at(observed_at))
            continue
        if start >= playback[first][1] or end > playback[last][1] + 1:
            unavailable.add(stage_at(playback[first][2]))
            continue
        first_stage, last_stage = (
            stage_at(playback[first][2]),
            stage_at(playback[last][2]),
        )
        if first_stage == last_stage:
            replies[first_stage].append(fragment["text"])
            caption_spans[first_stage].append((start, end))
        else:
            unavailable.update(range(first_stage, last_stage + 1))
    # Activity without an aligned reply carries insufficient answer evidence.
    unavailable.update(speech - replies.keys())
    for stage, intervals in activity.items():
        if intervals and _has_uncaptioned_speech(intervals, caption_spans[stage]):
            unavailable.add(stage)
    return replies, unavailable


def _has_uncaptioned_speech(intervals, captions):
    """Find played utterances with no nearby aligned transcript."""
    utterances = []
    for start, end in sorted(intervals):
        if utterances and start - utterances[-1][1] < LIVE_SILENCE_MS:
            utterances[-1][1] = max(end, utterances[-1][1])
        else:
            utterances.append([start, end])
    return any(
        not any(
            lo < end + LIVE_PADDING_MS and hi > start - LIVE_PADDING_MS
            for lo, hi in captions
        )
        for start, end in utterances
    )


def _journal_replies(records, deliveries):
    """Use journal delivery timestamps, with sequence as a tie-breaker."""
    requests = {
        row["event_id"]: (row["time"], row["sequence"])
        for row in records
        if row["kind"] == "user" and row.get("event_id")
    }
    boundaries = [
        requests.get(
            row["event_id"], (row["started"]["time"], row["started"]["sequence"])
        )
        if row["started"]
        else (inf, inf)
        for row in deliveries
    ]
    replies = defaultdict(list)
    for row in sorted(records, key=lambda row: (row["time"], row["sequence"])):
        if row["kind"] == "agent" and isinstance(row.get("result"), str):
            position = (row["time"], row["sequence"])
            replies[bisect_right(boundaries, position) - 1].append(row["result"])
    return replies


def check_replies(
    simulation: SimulationRun | None,
    stages: list[ReplyStage],
    scoring: CommunicateScoring | None,
):
    """Compare the answer actually delivered for each required Compact request."""
    if simulation is None:
        raise ValueError("Compact reply grading requires the recorded trajectory")
    deliveries = simulation.info["scenario_series"]["stages"]
    voice = simulation.mode == CommunicationMode.FULL_DUPLEX or bool(simulation.ticks)
    if simulation.ticks:
        boundaries = [
            row["started"]["index"] if row["started"] else inf for row in deliveries
        ]
        replies, unavailable = _voice_replies(simulation.ticks, boundaries)
    else:
        replies = _journal_replies(simulation.environment_trace, deliveries)
        unavailable = set()
    checks = []
    for stage in stages:
        delivery = deliveries[stage.stage]
        if delivery["event_id"] != stage.request_event_id:
            raise ValueError("Compact reply obligation has a different request event")
        text = " ".join(part.strip() for part in replies[stage.stage] if part.strip())
        incomplete = not delivery["completed"]
        if incomplete:
            met, reason = False, "required_request_not_completed"
        elif stage.stage in unavailable or (
            voice
            and not text
            and (
                not simulation.ticks
                or simulation.info.get("final_live_transcript_error")
            )
        ):
            raise ValueError(
                f"Compact stage {stage.stage + 1} reply transcript is unavailable"
            )
        elif not text:
            met, reason = False, "required_answer_not_delivered"
        elif " ".join(text.split()) == " ".join(stage.reference_reply.split()):
            met, reason = True, "reference_answer_match"
        else:
            if scoring is None or scoring.judge is None:
                raise ValueError(
                    "Compact reply grading requires a semantic judge for non-identical answers"
                )
            from realbench.evaluator.evaluator_communicate import CommunicateEvaluator

            (check,) = CommunicateEvaluator.evaluate_communicate_info(
                [
                    UserMessage(role="user", content=stage.request),
                    AssistantMessage(role="assistant", content=text),
                ],
                [
                    "The assistant must satisfy every requirement below with the "
                    "corresponding correct answer. Require all listed items, preserve "
                    "facts and units, and reject unresolved contradictions. Accept "
                    "equivalent wording and formatting.\n"
                    + json.dumps(stage.required, ensure_ascii=False)
                ],
                scoring=scoring,
            )
            met, reason = check.met, check.justification
        checks.append(
            {
                "stage": stage.stage,
                "required_points": list(stage.required),
                "met": met,
                "reason": reason,
            }
        )
    return checks
