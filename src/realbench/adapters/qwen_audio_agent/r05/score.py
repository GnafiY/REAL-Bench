"""Transcribe saved R05 playback and summarize the two handoff latencies."""

import argparse
import asyncio
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from realbench.config import DEFAULT_QWEN_ASR_MODEL
from realbench.data_model.asr import HotwordSettings
from realbench.data_model.played_audio_asr import PlaybackASRConfig
from realbench.diagnostics.intent.io import write_json
from realbench.utils.errors import error_detail
from realbench.voice.audio_activity import SpeechDetector
from realbench.voice.transcription.played_audio.qwen import QwenPlayedAudioTranscriber
from realbench.voice.utils.audio_io import load_wav_file

ANSWER = re.compile(r"\bbirch[^\w]*gate\b", re.IGNORECASE)
PACKET_SECONDS = 0.02


def first_eligible(ready, origin, cutoff, speech, quiet_seconds):
    """Find the first post-ready quiet window using caller presentation timestamps."""
    previous_end = origin
    for start, end in speech:
        candidate = max(ready, previous_end + quiet_seconds)
        if candidate < start:
            return candidate
        previous_end = max(previous_end, end)
    candidate = max(ready, previous_end + quiet_seconds)
    return candidate if candidate <= cutoff else None


async def recognize(path, origin, ready, config):
    """Run the existing segmented Qwen recognizer on actual post-ready playback."""
    audio = load_wav_file(path)
    rate = audio.format.sample_rate
    first_sample = max(0, math.ceil((ready - origin) * rate))
    pcm = audio.data[first_sample * 2 :]
    playback_start = origin + first_sample / rate
    fragments = []
    detector = SpeechDetector(rate, threshold=config.asr_speech_rms - 1)
    if any(pcm):
        observer = QwenPlayedAudioTranscriber(config, language="en")
        await observer.connect()
        try:
            width = round(rate * PACKET_SECONDS) * 2
            quiet_packets = math.ceil(config.asr_silence_seconds / PACKET_SECONDS)
            voiced = quiet = 0
            for offset in range(0, len(pcm), width):
                packet = pcm[offset : offset + width]
                await observer.send_native(packet, rate)
                if detector.feed(packet, final=True):
                    voiced += 1
                    quiet = 0
                else:
                    quiet += 1
                # Drain in natural pauses and bound the queue for long continuous audio.
                if voiced and (quiet >= quiet_packets or voiced * PACKET_SECONDS >= 12):
                    fragments.extend(await observer.flush_pending())
                    voiced = 0
            fragments.extend(await observer.flush_pending())
        finally:
            await observer.close()
    return [
        {
            "text": f.text.strip(),
            "start": playback_start + f.start_ms / 1000,
            "end": playback_start + f.end_ms / 1000,
        }
        for f in fragments
        if f.start_ms is not None and f.end_ms is not None
    ]


def first_answer(fragments, max_pause):
    """Select the first timed result segment, including a split answer phrase."""
    for index, fragment in enumerate(fragments):
        if ANSWER.search(fragment["text"]):
            return fragment
        if index + 1 < len(fragments):
            following = fragments[index + 1]
            if (
                following["start"] - fragment["end"] <= max_pause
                and re.search(r"\bbirch\W*$", fragment["text"], re.IGNORECASE)
                and re.match(r"^\W*gate\b", following["text"], re.IGNORECASE)
            ):
                return {
                    "text": fragment["text"] + " " + following["text"],
                    "start": fragment["start"],
                    "end": following["end"],
                }
    return None


def difference_ms(later, earlier):
    """Keep signed latencies whenever both observed timestamps exist."""
    return (
        (later - earlier) * 1000 if later is not None and earlier is not None else None
    )


async def score_run(output, events, asr):
    """Score one recorded call, retaining missing and partial outcomes."""
    by_kind = defaultdict(list)
    for event in events:
        by_kind[event["event"]].append(event)

    def first(kind):
        return next(iter(by_kind[kind]), {})

    started, finished = first("run_started"), first("run_finished")
    origin, cutoff = started["t"], finished["t"]
    failed = finished["error"] is not None
    speech = sorted(
        (a, min(b, cutoff))
        for packet in by_kind["caller_packet"]
        for a, b in packet["speech"]
        if cutoff is not None and a < cutoff
    )
    accept = next(
        (e for e in by_kind["accept"] if cutoff is not None and e["t"] <= cutoff), {}
    )
    request_id = accept.get("request_id")
    ready = next(
        (
            e["t"]
            for e in by_kind["ready"]
            if e["request_id"] == request_id and e["t"] <= cutoff
        ),
        None,
    )
    request_end = first("request_end").get("t")
    if request_end is not None and (cutoff is None or request_end > cutoff):
        request_end = None
    eligible = (
        first_eligible(
            ready, origin, cutoff, speech, started["settings"]["quiet_ms"] / 1000
        )
        if ready is not None and cutoff is not None
        else None
    )
    heard = None
    asr_failed = False
    run_id = started["run_id"]
    if ready is not None and cutoff is not None:
        track = output / run_id / "played.wav"
        transcript_path = track.with_name("transcript.json")
        transcript = (
            json.loads(transcript_path.read_text()) if transcript_path.exists() else {}
        )
        profile = {
            "provider": asr.asr_provider,
            "model": asr.asr_model,
            "segment_seconds": asr.asr_segment_seconds,
            "silence_seconds": asr.asr_silence_seconds,
            "speech_rms": asr.asr_speech_rms,
        }
        if transcript.get("status") != "complete" or any(
            transcript.get(key) != value for key, value in profile.items()
        ):
            transcript = dict(profile)
            try:
                fragments = await recognize(track, origin, ready, asr)
                transcript.update(status="complete", fragments=fragments)
            except Exception as error:
                transcript.update(
                    status="unavailable",
                    error=error_detail(error, include_message=True),
                )
            write_json(transcript_path, transcript)
        asr_failed = transcript["status"] != "complete"
        if not asr_failed:
            heard = first_answer(transcript["fragments"], asr.asr_silence_seconds)

    t_heard = heard["start"] if heard else None
    downlink = difference_ms(accept.get("t"), request_end)
    uplink = difference_ms(t_heard, eligible)
    early_playback = None
    if t_heard is not None:
        early_playback = eligible is None or t_heard < eligible
    return {
        "run_id": run_id,
        "scenario": started["scenario"],
        "trial": started.get("trial"),
        "request_id": request_id,
        "backend_session_id": accept.get("backend_session_id"),
        "native_task_ids": list(
            dict.fromkeys(e["task_id"] for e in by_kind["native_task"])
        ),
        "timestamps": {
            "t_end": request_end,
            "t_accept": accept.get("t"),
            "t_ready": ready,
            "t_eligible": eligible,
            "t_heard": t_heard,
        },
        "heard_fragment": heard,
        "downlink_ms": downlink,
        "uplink_ms": uplink,
        "r05_ms": downlink + uplink
        if downlink is not None and uplink is not None
        else None,
        "early_handoff": downlink < 0 if downlink is not None else None,
        "early_playback": early_playback,
        "caller_speech_overlap": (
            any(a < heard["end"] and b > t_heard for a, b in speech) if heard else None
        ),
        "ready_during_caller_speech": (
            any(a <= ready < b for a, b in speech) if ready is not None else None
        ),
        "missed_delegation": not failed and request_id is None,
        "result_not_ready": not failed and request_id is not None and ready is None,
        "delivery_timeout": not failed
        and ready is not None
        and not asr_failed
        and not heard,
        "audio_or_asr_unavailable": failed or asr_failed,
    }


def distribution(values):
    """Return sample count, mean and linearly interpolated latency percentiles."""
    values = sorted(x for x in values if x is not None)
    if not values:
        return dict(n=0, mean=None, p50=None, p90=None)
    rank = 0.9 * (len(values) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    return dict(
        n=len(values),
        mean=statistics.fmean(values),
        p50=statistics.median(values),
        p90=values[low] + (rank - low) * (values[high] - values[low]),
    )


def scenario_summary(runs):
    """Use all attempted runs as the denominator for outcome rates."""
    latencies = ("downlink_ms", "uplink_ms", "r05_ms")
    flags = (
        "early_handoff",
        "early_playback",
        "caller_speech_overlap",
        "ready_during_caller_speech",
        "missed_delegation",
        "result_not_ready",
        "delivery_timeout",
        "audio_or_asr_unavailable",
    )
    counts = {flag: sum(run[flag] is True for run in runs) for flag in flags}
    return {
        "n": len(runs),
        "latencies": {key: distribution(run[key] for run in runs) for key in latencies},
        "outcome_counts": counts,
        "outcome_rates": {key: count / len(runs) for key, count in counts.items()},
    }


async def score(output, asr):
    """Read captured runs and save the offline aggregate alongside them."""
    grouped = defaultdict(list)
    with (output / "events.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            grouped[row["run_id"]].append(row)
    runs = [await score_run(output, events, asr) for events in grouped.values()]
    by_scene = defaultdict(list)
    for run in runs:
        by_scene[run["scenario"]].append(run)
    summary = {
        "schema_version": 1,
        "scenarios": {
            scene: scenario_summary(samples) for scene, samples in by_scene.items()
        },
        "runs": runs,
    }
    write_json(output / "summary.json", summary)
    return summary


def playback_profile(config):
    """Use the configured Qwen HTTP observer for offline recognition."""
    if config.asr_provider != "qwen" or config.asr_model != DEFAULT_QWEN_ASR_MODEL:
        raise ValueError(
            f"R05 playback scoring requires Qwen HTTP ASR ({DEFAULT_QWEN_ASR_MODEL})"
        )
    return config.model_copy(
        update={"asr_recheck_enabled": False, "asr_hotwords": HotwordSettings()}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--api-config-dir", default="config")
    args = parser.parse_args()
    asr = playback_profile(PlaybackASRConfig.from_api_config(args.api_config_dir))
    asyncio.run(score(args.output, asr))
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
