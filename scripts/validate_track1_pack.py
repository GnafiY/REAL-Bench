#!/usr/bin/env python3
"""Static validator for Track 1 controllable mock backend case packs."""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

from realbench.mock_backend.schema import MockBackendConfig

ALLOWED_UTTERANCE_KINDS = {"normal", "side_speech", "backchannel"}
ALLOWED_TRIGGERS = {
    "session_start",
    "user_playback_end",
    "assistant_reply_or_timeout",
    "after_task_accepted",
    "after_mock_delivered",
    "on_assistant_speech_ms",
    "tool_started",
    "tool_finished",
    "played_reply_contains",
    "agent_result_playing",
    "agent_weekday_reply_played",
}


def validate_case(case_path: Path) -> list[str]:
    errors: list[str] = []
    case_dir = case_path.parent
    try:
        case = json.loads(case_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{case_path}: invalid JSON ({exc})"]

    case_id = case.get("case_id")
    if not case_id or case_id != case_dir.name:
        errors.append(
            f"{case_path}: case_id {case_id!r} must match directory name {case_dir.name!r}"
        )

    if case.get("eval_track") != "track1_mock":
        errors.append(f"{case_id}: eval_track must be 'track1_mock'")

    # Validate db path if provided
    db_rel = case.get("db")
    if db_rel:
        db_path = (case_dir / db_rel).resolve()
        if not db_path.is_file():
            errors.append(f"{case_id}: db path does not exist: {db_rel}")

    # Validate mock_backend via Pydantic v2 MockBackendConfig
    raw_mock = case.get("mock_backend")
    if raw_mock is None:
        errors.append(f"{case_id}: missing mock_backend section")
        task_ids: set[str] = set()
    else:
        try:
            cfg = MockBackendConfig.model_validate(raw_mock)
            task_ids = {t.task_id for t in cfg.tasks}
        except Exception as exc:
            errors.append(f"{case_id}: MockBackendConfig validation failed: {exc}")
            task_ids = set()

    # Validate user_script turns, triggers, utterance_kind, and wav paths
    script = case.get("user_script")
    if not isinstance(script, list) or not script:
        errors.append(f"{case_id}: user_script must be a non-empty list")
        return errors

    seen_steps: list[int] = []
    for idx, turn in enumerate(script, start=1):
        step = turn.get("step")
        if step != idx:
            errors.append(f"{case_id}: step[{idx - 1}] has step={step!r}, expected {idx}")
        seen_steps.append(step)

        if not isinstance(turn.get("utterance"), str) or not turn["utterance"].strip():
            errors.append(f"{case_id}: step {step} has empty utterance")

        u_kind = turn.get("utterance_kind", "normal")
        if u_kind not in ALLOWED_UTTERANCE_KINDS:
            errors.append(f"{case_id}: step {step} invalid utterance_kind={u_kind!r}")

        exp_del = turn.get("expected_delegation")
        if exp_del not in (0, 1):
            errors.append(
                f"{case_id}: step {step} expected_delegation must be 0 or 1, got {exp_del!r}"
            )
        if exp_del == 1 and not isinstance(turn.get("expected_action"), dict):
            errors.append(
                f"{case_id}: step {step} has expected_delegation=1 but missing expected_action"
            )

        trigger = turn.get("trigger")
        if not isinstance(trigger, dict):
            errors.append(f"{case_id}: step {step} missing trigger dict")
            continue
        ev = trigger.get("event")
        if ev not in ALLOWED_TRIGGERS:
            errors.append(f"{case_id}: step {step} unknown trigger event {ev!r}")
        if idx == 1 and ev != "session_start":
            errors.append(f"{case_id}: step 1 trigger event must be 'session_start'")

        if ev in {"after_task_accepted", "after_mock_delivered"}:
            tid = trigger.get("task_id")
            if not tid or (task_ids and tid not in task_ids):
                errors.append(
                    f"{case_id}: step {step} trigger {ev} references unknown task_id {tid!r}"
                )
            if ev == "after_mock_delivered":
                wait_flag = trigger.get("wait_for_assistant_reply")
                if wait_flag is not None and not isinstance(wait_flag, bool):
                    errors.append(
                        f"{case_id}: step {step} wait_for_assistant_reply must be bool, got {wait_flag!r}"
                    )
                t_ms = trigger.get("timeout_ms")
                if t_ms is not None and (not isinstance(t_ms, int) or t_ms <= 0):
                    errors.append(
                        f"{case_id}: step {step} timeout_ms must be positive int, got {t_ms!r}"
                    )
        elif ev in {"user_playback_end", "assistant_reply_or_timeout"}:
            ref_step = trigger.get("step")
            if not isinstance(ref_step, int) or ref_step < 1 or ref_step >= idx:
                errors.append(
                    f"{case_id}: step {step} trigger {ev} invalid ref step {ref_step!r}"
                )
            if ev == "assistant_reply_or_timeout":
                after_task = trigger.get("after_task_delivered")
                if after_task is not None and task_ids and after_task not in task_ids:
                    errors.append(
                        f"{case_id}: step {step} after_task_delivered references unknown task_id {after_task!r}"
                    )
        elif ev == "on_assistant_speech_ms":
            after_step = trigger.get("after_step")
            if not isinstance(after_step, int) or after_step < 1 or after_step >= idx:
                errors.append(
                    f"{case_id}: step {step} trigger on_assistant_speech_ms invalid after_step {after_step!r}"
                )
            after_task = trigger.get("after_task_delivered")
            if after_task is not None and task_ids and after_task not in task_ids:
                errors.append(
                    f"{case_id}: step {step} after_task_delivered references unknown task_id {after_task!r}"
                )

        wav_rel = turn.get("wav")
        if wav_rel:
            wav_path = (case_dir / wav_rel).resolve()
            if not wav_path.is_file():
                errors.append(f"{case_id}: step {step} wav file missing: {wav_rel}")
            else:
                try:
                    with wave.open(str(wav_path), "rb") as wf:
                        params = (
                            wf.getframerate(),
                            wf.getsampwidth(),
                            wf.getnchannels(),
                        )
                        if params != (16000, 2, 1):
                            errors.append(
                                f"{case_id}: step {step} wav must be 16kHz 16-bit mono, got {params}"
                            )
                except Exception as exc:
                    errors.append(
                        f"{case_id}: step {step} wav unreadable ({wav_rel}): {exc}"
                    )

    return errors


def validate_pack(pack_dir: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    manifest_path = pack_dir / "manifest.json"
    if not manifest_path.is_file():
        return 0, [f"Missing manifest.json in {pack_dir}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("cases")
    if not isinstance(entries, list) or not entries:
        return 0, [f"manifest.json in {pack_dir} has no cases"]

    seen_ids: set[str] = set()
    for entry in entries:
        cid = entry.get("case_id")
        rel = entry.get("path")
        if not cid or not rel:
            errors.append(f"Invalid manifest entry: {entry!r}")
            continue
        if cid in seen_ids:
            errors.append(f"Duplicate case_id in manifest: {cid}")
        seen_ids.add(cid)
        case_path = pack_dir / rel
        if not case_path.is_file():
            errors.append(f"Manifest entry {cid} missing file: {case_path}")
            continue
        errors.extend(validate_case(case_path))

    # Also ensure no orphan case.json directories are missing from manifest
    for case_file in sorted(pack_dir.glob("*/case.json")):
        if case_file.parent.name not in seen_ids:
            errors.append(
                f"Orphan case directory not listed in manifest.json: {case_file.parent.name}"
            )

    return len(seen_ids), errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pack_dir",
        type=Path,
        nargs="?",
        default=Path("experiments/office_pilot/data/track1-dmr-v1"),
        help="Path to Track 1 case pack directory",
    )
    args = parser.parse_args(argv)
    count, errors = validate_pack(args.pack_dir)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(
            f"Validation FAILED for {args.pack_dir} ({count} cases, {len(errors)} errors)",
            file=sys.stderr,
        )
        return 1
    print(f"Validation OK: {args.pack_dir} ({count} cases validated, 0 errors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
