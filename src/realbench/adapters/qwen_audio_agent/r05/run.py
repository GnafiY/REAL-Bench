"""Run the fixed-input R05 experiment through the native Qwen voice adapter."""

import argparse
import base64
import hashlib
import json
import sys
import time
from pathlib import Path
from queue import Empty, SimpleQueue
from uuid import uuid4

from realbench.adapters.qwen_audio_agent.adapter import DiscreteTimeQwenAgentAdapter
from realbench.adapters.qwen_audio_agent.config import (
    QWEN_AGENT_INPUT_AUDIO_FORMAT,
    QwenAgentConfig,
)
from realbench.adapters.qwen_audio_agent.provider import QwenAgentProvider
from realbench.adapters.qwen_audio_agent.runtime import DockerRuntime
from realbench.data_model.audio import AudioData
from realbench.data_model.r05 import R05Config
from realbench.diagnostics.intent.io import write_jsonl
from realbench.utils.errors import error_detail
from realbench.voice.audio_activity import CONFIG, detect_speech
from realbench.voice.utils.audio_io import load_wav_file, save_wav_file

TICK_MS = 200
RATE = QWEN_AGENT_INPUT_AUDIO_FORMAT.sample_rate
SAMPLES_PER_TICK = RATE * TICK_MS // 1000
SILENCE = bytes(2 * SAMPLES_PER_TICK)
SCENES = ("quiet", "caller_speaking")
ASSETS = Path(__file__).with_name("assets")
FIXTURE_FILES = ("Dockerfile", "acp_fixture.mjs", "install.mjs", "release_gate.mjs")
REQUEST_END_SAMPLE = 44_800
INTERRUPTION_RELEASE_SAMPLE = 37_440  # End of a voiced 20 ms packet near the midpoint.
QUIET_RETURN_SECONDS = 0.6
POLICY = (
    "You are an English-speaking order pickup assistant. Delegate order lookup "
    "questions to your backend with the order number. Tell the caller the pickup "
    "gate when the lookup result comes back."
)


class ExperimentProvider(QwenAgentProvider):
    """Collect experiment events and release the fixture on the media connection."""

    def __init__(self, config, trace_path):
        super().__init__(config, trace_path)
        self.persistent_tasks_enabled = True
        self.observations = SimpleQueue()
        self.release_after_packet = None

    def record(self, event):
        super().record(event)
        kind = event["type"]
        if kind in {"diagnostic_backend_r05_accept", "diagnostic_backend_r05_ready"}:
            self.observations.put(
                {
                    "event": kind.removeprefix("diagnostic_backend_r05_"),
                    "t": int(event["monotonic_ns"]) / 1e9,
                    "request_id": event["request_id"],
                    "backend_session_id": event["backend_session_id"],
                }
            )
        elif kind == "backend_task_state":
            self.observations.put(
                {
                    "event": "native_task",
                    "t": event["received_monotonic"],
                    "task_id": event["task_id"],
                    "state": event["state"],
                    "result_available": event["result_available"],
                }
            )

    def take_observations(self):
        """Drain the observations recorded on the adapter's background loop."""
        events = []
        while True:
            try:
                events.append(self.observations.get_nowait())
            except Empty:
                return events

    async def release(self, request_id):
        """Signal the waiting ACP prompt and retain the host-side send time."""
        sent = time.monotonic()
        await super().send({"type": "r05_release", "request_id": request_id})
        self.observations.put({"event": "release", "t": sent, "request_id": request_id})

    async def send(self, event):
        await super().send(event)
        if event["type"] == "input_audio" and self.release_after_packet is not None:
            packet, request_id = self.release_after_packet
            if self.sent_audio_chunks == packet:
                self.release_after_packet = None
                await self.release(request_id)


def load_fixtures():
    """Load the same two recordings and source-sample annotations for every trial."""
    clips = {}
    provenance = {}
    for name in ("request", "interruption"):
        path = ASSETS / f"{name}.wav"
        audio = load_wav_file(path)
        if audio.format != QWEN_AGENT_INPUT_AUDIO_FORMAT:
            raise ValueError(f"{path.name} must contain 16 kHz mono PCM16")
        clips[name] = audio.data
        provenance[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return clips, provenance


def render_wav(track, rows, origin, cutoff, audio_format):
    """Put observed packets on their real clock, leaving timing gaps as silence."""
    rate = audio_format.sample_rate
    pcm = bytearray(2 * max(0, round((cutoff - origin) * rate)))
    for row in rows:
        offset = 2 * round((row["start"] - origin) * rate)
        data = base64.b64decode(row["audio"])[: max(0, len(pcm) - offset)]
        pcm[offset : offset + len(data)] = data
    save_wav_file(AudioData(data=bytes(pcm), format=audio_format), track)


def record_input(rows, source, start_sample, speech, events):
    """Map annotated source samples onto the times the caller packets were sent."""
    for row in rows:
        samples = len(base64.b64decode(row["audio"])) // 2
        end_sample = start_sample + samples
        intervals = [
            [
                row["start"] + (max(left, start_sample) - start_sample) / RATE,
                row["start"] + (min(right, end_sample) - start_sample) / RATE,
            ]
            for left, right in speech
            if min(right, end_sample) > max(left, start_sample)
        ]
        events.append(
            {
                "event": "caller_packet",
                "t": row["start"],
                "end": row["end"],
                "source": source,
                "speech": intervals,
            }
        )
        if source == "request" and start_sample < REQUEST_END_SAMPLE <= end_sample:
            events.append(
                {
                    "event": "request_end",
                    "t": row["start"] + (REQUEST_END_SAMPLE - start_sample) / RATE,
                }
            )
        start_sample = end_sample


def run_case(config, output, scene, trial, clips, settings):
    """Play one fresh call, then retain both WAV tracks and the boundary events."""
    run_id = uuid4().hex
    directory = output / run_id
    directory.mkdir()
    provider = ExperimentProvider(config, directory / "bridge.jsonl")
    adapter = DiscreteTimeQwenAgentAdapter(
        TICK_MS, config, provider=provider, send_audio_instant=False
    )
    activity = {
        source: [
            (round(a * RATE), round(b * RATE)) for a, b in detect_speech(pcm, RATE)
        ]
        for source, pcm in clips.items()
    }
    activity["silence"] = []
    events, caller, played = [], [], []
    accepted = None
    released = False
    interruption_offset = 0
    origin = cutoff = None
    failure = None
    try:
        adapter.connect(POLICY, [])
        origin = time.monotonic()
        deadline = origin + settings["deadline_seconds"]
        request_offset = 0
        tick = 0
        while time.monotonic() < deadline:
            tick += 1
            fresh = provider.take_observations()
            events.extend(fresh)
            if accepted is None:
                accepted = next((e for e in fresh if e["event"] == "accept"), None)

            source, offset, audio = "silence", 0, SILENCE
            if tick > 1 and request_offset * 2 < len(clips["request"]):
                source, offset = "request", request_offset
                request_offset += SAMPLES_PER_TICK
            elif accepted is not None:
                if scene == "caller_speaking" and interruption_offset * 2 < len(
                    clips["interruption"]
                ):
                    source, offset = "interruption", interruption_offset
                    interruption_offset += SAMPLES_PER_TICK
                    if offset < INTERRUPTION_RELEASE_SAMPLE <= interruption_offset:
                        packet_samples = adapter._caller_packet_size(RATE, 2) // 2
                        packet = (
                            INTERRUPTION_RELEASE_SAMPLE - offset
                        ) // packet_samples
                        provider.release_after_packet = (
                            provider.sent_audio_chunks + packet,
                            accepted["request_id"],
                        )
                elif (
                    scene == "quiet"
                    and not released
                    and time.monotonic() >= accepted["t"] + QUIET_RETURN_SECONDS
                ):
                    adapter._bg_loop.run_coroutine(
                        provider.release(accepted["request_id"]), timeout=5
                    )
                    released = True
            if source != "silence":
                audio = clips[source][2 * offset : 2 * (offset + SAMPLES_PER_TICK)]
                audio = audio.ljust(len(SILENCE), b"\0")

            adapter._input_context = {
                "audio": audio,
                "duration": TICK_MS / 1000,
                "speech": (0, 0),
                "utterance_ids": [source],
            }
            result = adapter.run_tick(audio, tick)
            rows = [row for row in result.media_timeline if row["role"] == "user"]
            caller.extend(rows)
            record_input(rows, source, offset, activity[source], events)
            played.extend(
                row for row in result.media_timeline if row["role"] == "agent"
            )
            cutoff = min(result.media_cutoff, deadline)
        tail = adapter.finish_media()
        if tail:
            played.extend(
                row for row in tail["media_timeline"] if row["role"] == "agent"
            )
    except Exception as error:
        failure = error_detail(error, include_message=True)
    finally:
        try:
            adapter.disconnect()
        except Exception as error:
            failure = failure or error_detail(error, include_message=True)
        events.extend(provider.take_observations())
        if cutoff is not None:
            render_wav(
                directory / "caller.wav", caller, origin, cutoff, adapter.audio_format
            )
            render_wav(
                directory / "played.wav",
                played,
                origin,
                cutoff,
                adapter.playback_audio_format,
            )

    metadata = provider.metadata
    events.append(
        {
            "event": "run_started",
            "t": origin,
            "settings": settings,
            "image": config.image,
            "image_id": metadata.get("image_id"),
            "frontend_model": metadata.get("frontend_model"),
            "frontend_provider": metadata.get("frontend_provider"),
            "gateway_revision": metadata.get("qwen_source_revision"),
            "session_id": provider.session_id,
        }
    )
    events.append({"event": "run_finished", "t": cutoff, "error": failure})
    return [
        dict(event, run_id=run_id, scenario=scene, trial=trial)
        for event in sorted(events, key=lambda row: row["t"] or float("-inf"))
    ]


def fixture_image(config):
    """Reuse a fixture image built from the selected local Qwen image."""
    context = Path(__file__).parent
    docker = DockerRuntime(config)
    base_id = docker._command("image", "inspect", "--format", "{{.Id}}", config.image)
    fingerprint = hashlib.sha256(base_id.encode())
    for name in FIXTURE_FILES:
        fingerprint.update((context / name).read_bytes())
    image = f"realbench-qwen-agent:r05-{fingerprint.hexdigest()[:24]}"
    if not docker._command("image", "ls", "--quiet", image):
        docker._command(
            "build",
            "--build-arg",
            f"BASE_IMAGE={config.image}",
            "-t",
            image,
            str(context),
        )
    return image


def capture(config, output, profile, *, image=None):
    """Capture one pair per repeat and resume previously completed calls."""
    if not sys.platform.startswith("linux"):
        raise ValueError("R05 uses the Docker container's shared Linux monotonic clock")
    config = config.model_copy(update={"image": image or fixture_image(config)})
    clips, hashes = load_fixtures()
    settings = {
        **profile.model_dump(),
        "clock": "linux_CLOCK_MONOTONIC",
        "tick_ms": TICK_MS,
        "quiet_return_seconds": QUIET_RETURN_SECONDS,
        "request_end_sample": REQUEST_END_SAMPLE,
        "interruption_release_sample": INTERRUPTION_RELEASE_SAMPLE,
        "asset_sample_rate": RATE,
        "asset_sha256": hashes,
        "speech_detector": CONFIG,
        "qwen": config.model_dump(mode="json"),
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "events.jsonl"
    cases = {}
    if path.exists():
        with path.open() as file:
            for line in file:
                row = json.loads(line)
                if row["event"] == "run_started" and row["settings"] != settings:
                    raise ValueError(
                        "R05 capture settings changed; use a new output path"
                    )
                cases.setdefault((row["trial"], row["scenario"]), []).append(row)

    for trial in range(profile.repeats):
        for scene in SCENES:
            key = trial, scene
            if any(
                row["event"] == "run_finished" and row["error"] is None
                for row in cases.get(key, ())
            ):
                continue
            cases[key] = events = run_case(
                config, output, scene, trial, clips, settings
            )
            write_jsonl(path, [row for case in cases.values() for row in case])
            finished = next(row for row in events if row["event"] == "run_finished")
            error = finished["error"]
            print(
                f"R05 {scene} {finished['run_id']} "
                f"{error['error_type'] if error else 'finished'}",
                flush=True,
            )
    return all(
        row["error"] is None
        for case in cases.values()
        for row in case
        if row["event"] == "run_finished"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-config", type=Path, required=True)
    parser.add_argument("--image", help="Use an already built R05 fixture image")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1, help="Trials per scenario")
    parser.add_argument("--deadline-seconds", type=float, default=25)
    parser.add_argument("--quiet-ms", type=float, default=200)
    args = parser.parse_args()
    config = QwenAgentConfig.model_validate_json(args.qwen_config.read_text())
    profile = R05Config(
        repeats=args.repeats,
        deadline_seconds=args.deadline_seconds,
        quiet_ms=args.quiet_ms,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    return 0 if capture(config, args.output, profile, image=args.image) else 1


if __name__ == "__main__":
    raise SystemExit(main())
