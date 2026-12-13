"""Completed-call GPT Live groups on the recorded playback clock.

Split at 1.5 seconds of silence, pad each side by 750 ms, and associate saved
caption ticks by overlap. A tick overlapping two clips belongs to the earlier
clip. Provider timestamps remain evidence. Observer ASR explicitly marked as
played_audio uses timestamps on the actual playback stream instead of its later
finalization tick.
"""

import hashlib
import json
from dataclasses import dataclass

from realbench.data_model.message import AssistantMessage, Tick
from realbench.data_model.transcript import (
    LiveTranscriptFragment,
    LiveTranscriptTick,
    UtteranceGroup,
)

LIVE_SEGMENT_VERSION = "live-tick-padding-v5"
LIVE_SILENCE_MS = 1500
LIVE_PADDING_MS = LIVE_SILENCE_MS // 2
MISSING_TRANSCRIPT_ERROR = "Recorded Live speech has no transcript"


def is_missing_transcript_segment(segment: dict) -> bool:
    """Return whether a recorded audio segment has no observer transcript."""
    return segment.get("audio_alignment_error") == MISSING_TRANSCRIPT_ERROR


def live_metadata(tick: Tick) -> LiveTranscriptTick | None:
    """Read explicit Live evidence, never infer a provider from missing IDs."""
    raw = tick.agent_chunk.raw_data if tick.agent_chunk else None
    value = raw.get("live_transcript") if isinstance(raw, dict) else None
    return LiveTranscriptTick.model_validate(value) if value is not None else None


@dataclass
class _Fragment:
    value: LiveTranscriptFragment
    index: int
    release_ms: float
    audio_start_ms: float | None = None
    audio_end_ms: float | None = None


@dataclass
class _AudioSpan:
    start_ms: float
    end_ms: float
    start_index: int
    end_index: int
    boundary: str = "audio_silence"
    response_id: str | None = None


def _nearest(position: float, spans: list[_AudioSpan]) -> tuple[int, float]:
    distances = [max(s.start_ms - position, 0, position - s.end_ms) for s in spans]
    distance = min(distances)
    return distances.index(distance), distance


def _session_groups(
    ticks: list[Tick],
    session: str,
    records: list[tuple[int, LiveTranscriptTick]],
    *,
    split_responses: bool,
) -> list[UtteranceGroup]:
    fragments = []
    seen_fragments = set()
    activity = []
    durations = {ticks[i].tick_duration_seconds for i, _ in records}
    direct = all(
        (ticks[i].agent_chunk.raw_data or {}).get("media_origin") is not None
        for i, _ in records
    )
    if not direct and (
        len(durations) != 1 or None in durations or next(iter(durations)) <= 0
    ):
        raise ValueError("Live grouping requires one recorded positive tick duration")
    duration = ticks[records[0][0]].tick_duration_seconds or 0.2
    session_start_ms = ticks[records[0][0]].tick_id * duration * 1000
    played_alignment = any(m.alignment == "played_audio" for _, m in records)
    version = "played-audio-asr-v3" if played_alignment else LIVE_SEGMENT_VERSION

    def media_ms(value):
        if value is None or not direct:
            return value
        for index, _ in records:
            raw = ticks[index].agent_chunk.raw_data
            offset, length = (
                raw["played_stream_start_ms"],
                raw["played_stream_duration_ms"],
            )
            if offset <= value <= offset + length:
                return (
                    (raw["playback_start_monotonic"] - raw["media_origin"]) * 1000
                    + value
                    - offset
                )
        return None

    for index, metadata in records:
        tick = ticks[index]
        raw = tick.agent_chunk.raw_data or {}
        start = (
            (raw["playback_start_monotonic"] - raw["media_origin"]) * 1000
            if direct
            else round(tick.tick_id * duration * 1000, 6)
        )
        if direct:
            packets = (
                [
                    packet
                    for packet in raw.get("media_timeline", [])
                    if packet["role"] == "agent" and packet.get("response_id")
                ]
                if split_responses
                else []
            )
            activity.extend(
                _AudioSpan(
                    (a - raw["media_origin"]) * 1000,
                    (b - raw["media_origin"]) * 1000,
                    index,
                    index,
                    response_id=response_id,
                )
                for a, b in raw["speech_intervals"]
                for a, b, response_id in (
                    [
                        (max(a, p["start"]), min(b, p["end"]), p["response_id"])
                        for p in packets
                        if a < p["end"] and p["start"] < b
                    ]
                    or [(a, b, None)]
                )
            )
        for a, b in [] if direct else metadata.speech_intervals_ms:
            if not 0 <= a < b <= duration * 1000 + 1e-6:
                # Older played-audio flush records stored session-relative
                # intervals on the final tick. Per-tick playback intervals
                # are authoritative, so ignore that duplicate session span
                # instead of rejecting the whole conversation.
                if metadata.alignment == "played_audio" and b > duration * 1000:
                    continue
                raise ValueError("Live speech interval lies outside its recorded tick")
            activity.append(
                _AudioSpan(round(start + a, 6), round(start + b, 6), index, index)
            )
        for fragment in metadata.fragments:
            if fragment.speaker == "agent" and fragment.text:
                if split_responses and fragment.event_id is not None:
                    if fragment.event_id in seen_fragments:
                        continue
                    seen_fragments.add(fragment.event_id)
                aligned = metadata.alignment == "played_audio"
                fragments.append(
                    _Fragment(
                        fragment,
                        index,
                        start,
                        (
                            media_ms(fragment.start_ms)
                            if direct
                            else session_start_ms + fragment.start_ms
                        )
                        if aligned and fragment.start_ms is not None
                        else None,
                        (
                            media_ms(fragment.end_ms)
                            if direct
                            else session_start_ms + fragment.end_ms
                        )
                        if aligned and fragment.end_ms is not None
                        else None,
                    )
                )
    spans: list[_AudioSpan] = []
    for span in sorted(activity, key=lambda s: (s.start_ms, s.end_ms)):
        new_response = (
            spans
            and span.response_id
            and spans[-1].response_id
            and span.response_id != spans[-1].response_id
        )
        if (
            not spans
            or new_response
            or span.start_ms - spans[-1].end_ms >= LIVE_SILENCE_MS
        ):
            span.boundary = "session_start" if not spans else "audio_silence"
            spans.append(span)
        else:
            spans[-1].end_ms = max(spans[-1].end_ms, span.end_ms)
            spans[-1].end_index = max(spans[-1].end_index, span.end_index)
            spans[-1].response_id = spans[-1].response_id or span.response_id
    if not spans and not fragments:
        return []
    # Preserve orphan text as unresolved evidence, never as a scored silence clip.
    orphan = not spans
    if orphan:
        spans = [
            _AudioSpan(
                fragments[0].release_ms,
                fragments[-1].release_ms + duration * 1000,
                fragments[0].index,
                fragments[-1].index,
                "unmatched_text",
            )
        ]
    session_start = 0 if direct else ticks[records[0][0]].tick_id * duration * 1000
    last_raw = ticks[records[-1][0]].agent_chunk.raw_data or {}
    session_end = (
        (last_raw["playback_start_monotonic"] - last_raw["media_origin"]) * 1000
        + last_raw["played_stream_duration_ms"]
        if direct
        else (ticks[records[-1][0]].tick_id + 1) * duration * 1000
    )
    bounds = [
        (
            max(session_start, s.start_ms - LIVE_PADDING_MS),
            min(session_end, s.end_ms + LIVE_PADDING_MS),
        )
        for s in spans
    ]
    members: list[list[_Fragment]] = [[] for _ in spans]
    problems: list[set[str]] = [set() for _ in spans]
    ties: list[set[int]] = [set() for _ in spans]
    outside: list[set[int]] = [set() for _ in spans]
    previous = 0
    for fragment in fragments:
        position = (
            fragment.audio_start_ms
            if fragment.audio_start_ms is not None
            else fragment.release_ms
        )
        tick_end = (
            fragment.audio_end_ms
            if fragment.audio_end_ms is not None
            else fragment.release_ms + duration * 1000
        )
        exact_matches = (
            [
                ordinal
                for ordinal, span in enumerate(spans)
                if position < span.end_ms and tick_end > span.start_ms
            ]
            if split_responses and fragment.audio_start_ms is not None
            else []
        )
        matches = exact_matches or [
            ordinal
            for ordinal, (start, end) in enumerate(bounds)
            if position < end and tick_end > start
        ]
        if matches:
            # A text-bearing tick crossing both clips belongs to the earlier clip.
            selected = matches[0]
            if len(matches) > 1:
                ties[selected].add(ticks[fragment.index].tick_id)
                if split_responses:
                    for ordinal in matches:
                        problems[ordinal].add("Transcript overlaps multiple replies")
        else:
            # Retain distant text with the nearest group; record the timing mismatch.
            selected, _ = _nearest(position, spans)
            outside[selected].add(ticks[fragment.index].tick_id)
        if split_responses and direct and fragment.audio_start_ms is None:
            problems[selected].add("Transcript has no playback timestamp")
        if selected < previous:
            raise ValueError("Live caption association would reorder recorded text")
        previous = selected
        members[selected].append(fragment)
    groups = []
    for ordinal, (span, part) in enumerate(zip(spans, members, strict=True)):
        if orphan:
            problems[ordinal].add("Live transcript has no recorded speech")
        if not part:
            problems[ordinal].add(MISSING_TRANSCRIPT_ERROR)
        identity = [
            session,
            version,
            span.start_ms,
            span.end_ms,
            bounds[ordinal],
            [(f.value.text, ticks[f.index].tick_id) for f in part],
        ]
        identifier = (
            "live-segment:"
            + hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()[:24]
        )
        error = "; ".join(sorted(problems[ordinal])) or None
        metadata = {
            "version": version,
            "evidence_origins": sorted({m.origin for _, m in records}),
            "silence_threshold_ms": LIVE_SILENCE_MS,
            "padding_ms": LIVE_PADDING_MS,
            "association_method": "played_audio_timestamps"
            if played_alignment
            else "recorded_tick_overlap_earlier",
            "earlier_clip_tie_tick_ids": sorted(ties[ordinal]),
            "outside_window_tick_ids": sorted(outside[ordinal]),
            "segment_id": identifier,
            "boundary": span.boundary,
            "association_status": "unmatched_text"
            if orphan
            else "unmatched_audio"
            if not part
            else "ambiguous"
            if error
            else "stable",
            "audio_alignment_error": error,
            "speech_start_us": round(span.start_ms * 1000),
            "speech_end_us": round(span.end_ms * 1000),
            "playback_start_us": round(bounds[ordinal][0] * 1000),
            "playback_end_us": round(bounds[ordinal][1] * 1000),
            "fragments": [f.value.model_dump() for f in part],
            "caption_tick_ids": [ticks[f.index].tick_id for f in part],
            "playback_response_ids": sorted(
                {
                    identity
                    for i in range(span.start_index, span.end_index + 1)
                    if ticks[i].agent_chunk is not None
                    for identity in ticks[i].agent_chunk.utterance_ids or []
                }
            ),
        }
        groups.append(
            UtteranceGroup(
                speaker="agent",
                start_index=span.start_index,
                end_index=span.end_index,
                start_tick=ticks[span.start_index].tick_id,
                end_tick=ticks[span.end_index].tick_id,
                chunks=[
                    AssistantMessage(
                        role="assistant",
                        content="".join(f.value.text for f in part),
                        contains_speech=True,
                        utterance_ids=[identifier],
                        raw_data={"live_segment": metadata},
                    )
                ],
            )
        )
    # Explicit cuts concern playback. Caller overlap alone is not proof of a cut.
    for index, _ in records:
        tick_raw = ticks[index].agent_chunk.raw_data
        cancellations = tick_raw.get("playback_cancellations")
        if cancellations is not None:
            # New Qwen recordings distinguish no-op clears from actual cuts and
            # identify the cancelled response. A new reply can play in the very
            # same tick; its audio must not inherit the old response's cut flag.
            for event in cancellations:
                if not event.get("interrupted"):
                    continue
                candidates = [
                    g
                    for g in groups
                    if g.start_index <= index
                    and event["response_id"]
                    in g.chunks[0].raw_data["live_segment"]["playback_response_ids"]
                ]
                if not candidates:
                    continue
                raw = candidates[-1].chunks[0].raw_data
                raw["was_truncated"] = True
                raw["live_segment"].setdefault("truncation_tick_ids", []).append(
                    ticks[index].tick_id
                )
            continue
        if not tick_raw.get("was_truncated"):
            continue
        started = [g for g in groups if g.start_index <= index]
        if not started:
            continue
        group = started[-1]
        # A clear/cancel notification may arrive when the caller starts a new
        # turn, long after the previous reply finished. It is not evidence that
        # the previous reply was cut. Attribute a cut only during its recorded
        # speech or in the immediately following tick (the buffer drain tick).
        # Use speech bounds, not padded clip bounds or caption-arrival times.
        if index > group.end_index + 1:
            continue
        raw = group.chunks[0].raw_data
        if len(started) > 1 and started[-2].start_index == group.start_index:
            for g in started[-2:]:
                g.chunks[0].raw_data["live_segment"].update(
                    association_status="ambiguous",
                    audio_alignment_error="Cannot attribute Live truncation within one tick",
                )
            continue
        raw["was_truncated"] = True
        raw["live_segment"].setdefault("truncation_tick_ids", []).append(
            ticks[index].tick_id
        )
    return groups


def live_utterance_groups(
    ticks: list[Tick], *, split_responses: bool = False
) -> list[UtteranceGroup]:
    """Group recorded audio first; retain unresolved text/audio with explicit reasons."""
    sessions: dict[str, list[tuple[int, LiveTranscriptTick]]] = {}
    for index, tick in enumerate(ticks):
        if metadata := live_metadata(tick):
            sessions.setdefault(metadata.session_id, []).append((index, metadata))
    return [
        group
        for session, records in sessions.items()
        for group in _session_groups(
            ticks, session, records, split_responses=split_responses
        )
    ]


def require_live_alignment(
    ticks: list[Tick], *, allow_missing_transcript: bool = False
) -> None:
    """Prevent uncertain units from silently scoring.

    Generated-text persistent grading may proceed when played-audio ASR has no
    caption for an interrupted fragment. Other alignment failures remain hard
    errors because they indicate corrupted timing evidence.
    """
    unresolved = [
        g.chunks[0].raw_data["live_segment"] for g in live_utterance_groups(ticks)
    ]
    unresolved = [
        m
        for m in unresolved
        if m["audio_alignment_error"] and not is_missing_transcript_segment(m)
    ]
    if unresolved:
        raise ValueError(
            "Unresolved Live audio/text association: "
            + json.dumps(
                [
                    {
                        "segment_id": m["segment_id"],
                        "reason": m["audio_alignment_error"],
                    }
                    for m in unresolved
                ]
            )
        )
