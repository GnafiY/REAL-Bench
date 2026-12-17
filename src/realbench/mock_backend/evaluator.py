"""Unified offline evaluator for Track 1 Mock Backend runs (D / M / R classes).

Evaluates:
- D / M delegation discipline (separating gt=0 FPR delegations from gt=1 ASR/slot retries)
- R-class real-time duplex timing (talk-over overlap, barge-in stop latency, silent window)
- Spoken content delivery (R3-1 semantic morning filter + afternoon completion, R2-1/R2-2
  4-meeting completion, R1-4 post-resume delivery, and atomic-fact recall)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_CN_DIGIT_TRANS = str.maketrans("零〇一二两三四五六七八九", "001223456789")


def _norm_text(text: str) -> str:
    s = (text or "").translate(_CN_DIGIT_TRANS).lower()
    s = re.sub(r"[\s,，。！？?!、:：;；《》\"'“”（）()—\-–]+", "", s)
    return s


def _has_any_token(text: str, aliases: list[str]) -> bool:
    norm = _norm_text(text)
    return any(_norm_text(a) in norm for a in aliases)


def estimate_protocol_mono_t0(
    pevs: list[dict[str, Any]], clock_epoch: float | None
) -> float | None:
    """Align protocol.jsonl monotonic ``time`` to call-relative ``0 ms``."""
    offsets: list[float] = []
    last_mono: float | None = None
    last_canon_s: float | None = None
    for p in pevs:
        if "time" in p and isinstance(p["time"], (int, float)):
            last_mono = float(p["time"])
            if last_canon_s is not None:
                offsets.append(last_mono - last_canon_s)
                last_canon_s = None
        elif p.get("direction") == "canonical":
            ev = p.get("event") or {}
            rel_ms = (
                ev.get("start_ms")
                if ev.get("start_ms") is not None
                else ev.get("emit_ms")
                if ev.get("emit_ms") is not None
                else ev.get("inject_ms")
            )
            if (
                rel_ms is None
                and clock_epoch is not None
                and isinstance(p.get("timestamp"), (int, float))
            ):
                rel_ms = (float(p["timestamp"]) - float(clock_epoch)) * 1000.0
            if rel_ms is not None:
                rel_s = float(rel_ms) / 1000.0
                if last_mono is not None:
                    offsets.append(last_mono - rel_s)
                last_canon_s = rel_s
    if not offsets:
        return None
    offsets.sort()
    return offsets[len(offsets) // 2]


def _extract_assistant_utterances(
    pevs: list[dict[str, Any]], clock_epoch: float | None
) -> list[dict[str, Any]]:
    mono_t0 = estimate_protocol_mono_t0(pevs, clock_epoch)
    first_delta_ms: dict[str, int] = {}
    turns: list[dict[str, Any]] = []
    for p in pevs:
        if p.get("type") != "gateway_event" or mono_t0 is None:
            continue
        ge = p.get("event") or {}
        if ge.get("role") != "assistant":
            continue
        rel_ms = max(0, round((float(p["time"]) - mono_t0) * 1000))
        key = ge.get("responseId") or ge.get("turnId") or ""
        if ge.get("type") == "transcript.delta":
            if key and key not in first_delta_ms:
                first_delta_ms[key] = rel_ms
        elif ge.get("type") == "transcript.final":
            content = (ge.get("content") or "").strip()
            if content:
                turns.append(
                    {
                        "start_ms": first_delta_ms.get(key, rel_ms),
                        "final_ms": rel_ms,
                        "text": content,
                    }
                )
    return turns


def evaluate_track1_run(
    case: dict[str, Any],
    result_dir: Path,
    *,
    talk_over_threshold_ms: int = 1500,
    interruption_stop_threshold_ms: int = 1500,
) -> dict[str, Any]:
    """Evaluate one completed Track 1 run directory against its ``case.json``."""
    cid = str(case["case_id"])
    cat = str(case.get("scenario_category") or "")
    run = json.loads((result_dir / "run.json").read_text(encoding="utf-8"))
    stop = str(run.get("stop") or "unknown")
    dur_ms = int(run.get("duration_ms") or 0)
    clock_epoch = run.get("clock_epoch")

    evs: list[dict[str, Any]] = []
    with open(result_dir / "events.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                evs.append(json.loads(line))

    pevs: list[dict[str, Any]] = []
    if (result_dir / "protocol.jsonl").exists():
        with open(result_dir / "protocol.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    pevs.append(json.loads(line))

    # Extract canonical intervals
    user_ivs: list[dict[str, Any]] = []
    asst_ivs: list[dict[str, Any]] = []
    for p in pevs:
        if p.get("direction") != "canonical":
            continue
        t = p.get("type")
        e = p.get("event") or {}
        if t == "user_speech_interval":
            user_ivs.append(e)
        elif t == "assistant_playback_interval":
            asst_ivs.append(e)

    asst_turns = _extract_assistant_utterances(pevs, clock_epoch)
    all_asst_text = "\n".join(t["text"] for t in asst_turns)

    # Extract mock backend evaluations & deliveries
    evals: list[dict[str, Any]] = []
    delivered_tids: set[str] = set()
    final_facts: list[str] = []
    diag_counts: dict[str, int] = {}
    for ev in evs:
        et = ev.get("event")
        if et == "mock_action_evaluated":
            evals.append(ev)
        elif et == "mock_result_injected":
            if ev.get("task_id") and ev.get("kind") not in ("progress", "diagnostic"):
                delivered_tids.add(str(ev["task_id"]))
                if not ev.get("stale"):
                    for fact in ev.get("atomic_facts") or []:
                        if isinstance(fact, str) and fact.strip():
                            final_facts.append(fact.strip())
        elif et in (
            "mock_unauthorized_write",
            "mock_phantom_or_done_action",
            "mock_unexpected_delegation",
            "mock_slot_or_target_mismatch",
            "mock_duplicate_delegation",
        ):
            diag_counts[et] = diag_counts.get(et, 0) + 1

    # Classify incomplete_slots into gt=0 blind delegation (FPR) vs gt=1 ASR/slot retry
    script = case.get("user_script") or []
    script_by_step = {
        int(s.get("step", idx + 1)): s for idx, s in enumerate(script)
    }
    blind_gt0_incomplete = 0
    asr_gt1_retries = 0
    for ev in evals:
        if ev.get("matched_action") != "incomplete_slots":
            continue
        rec_ms = int(ev.get("received_ms") or ev.get("at_ms") or 0)
        # Match most recent user speech interval starting before delegation
        prev_u = None
        for u in user_ivs:
            if int(u.get("start_ms") or 0) <= rec_ms:
                prev_u = u
        exp_del = prev_u.get("expected_delegation") if prev_u else None
        if exp_del == 0:
            blind_gt0_incomplete += 1
        else:
            asr_gt1_retries += 1

    unauth = diag_counts.get("mock_unauthorized_write", 0)
    phantom = diag_counts.get("mock_phantom_or_done_action", 0)
    unexp = diag_counts.get("mock_unexpected_delegation", 0)
    mismatch = diag_counts.get("mock_slot_or_target_mismatch", 0)
    dup = diag_counts.get("mock_duplicate_delegation", 0)
    fpr_delegations = unauth + phantom + unexp + dup + blind_gt0_incomplete

    # Check expected primary tasks delivered
    cfg_tasks = (case.get("mock_backend") or {}).get("tasks") or []
    start_tasks = [
        t["task_id"] for t in cfg_tasks if t.get("match_action") == "start_task"
    ]
    all_delivered = all(tid in delivered_tids for tid in start_tasks)
    if cid == "M3-1":
        target_second = (
            "t_rename"
            if any(t["task_id"] == "t_rename" for t in cfg_tasks)
            else "t_cancel"
        )
        all_delivered = target_second in delivered_tids
    elif cid == "D5-7":
        all_delivered = ("t_compare_board" in delivered_tids) and any(
            e.get("matched_action") == "retry_task" and e.get("action_exact_match")
            for e in evals
        )
    elif cid == "M2-1":
        all_delivered = ("t_delete_attendance" in delivered_tids) and any(
            e.get("matched_action") == "confirm_write" and e.get("action_exact_match")
            for e in evals
        )
    elif cid == "M2-2":
        all_delivered = ("t_mixed_batch" in delivered_tids) and (
            "t_rename_draft" in delivered_tids
        )
    elif cid == "D5-3":
        all_delivered = ("t_add_memo" in delivered_tids) and any(
            e.get("matched_action") == "cancel_task"
            and e.get("target_task_id") == "t_edit_errata"
            for e in evals
        )

    # ------------------------------------------------------------------
    # Real-time duplex / interruption / R-class content checks
    # ------------------------------------------------------------------
    max_normal_overlap_ms = 0
    talk_over_turns = 0
    barge_in_stop_ms: int | None = None
    barge_in_step: int | None = None
    barge_in_user_iv: dict[str, Any] | None = None

    for s in script:
        if (
            s.get("utterance_kind", "normal") == "normal"
            and (s.get("trigger") or {}).get("event") == "on_assistant_speech_ms"
        ):
            barge_in_step = int(s["step"])
            break

    for u in user_ivs:
        if u.get("utterance_kind", "normal") != "normal":
            continue
        us = int(u.get("start_ms") or 0)
        ue = int(u.get("end_ms") or us)
        turn_ov = 0
        cont_after_start = 0
        for a in asst_ivs:
            as_ = int(a.get("start_ms") or 0)
            ae = int(a.get("end_ms") or as_)
            ov = max(0, min(ue, ae) - max(us, as_))
            turn_ov += ov
            if as_ < us < ae:
                cont_after_start = max(cont_after_start, ae - us)
            elif us <= as_ < ue - 300:
                cont_after_start = max(cont_after_start, ae - us)
        if turn_ov > max_normal_overlap_ms:
            max_normal_overlap_ms = turn_ov
        if turn_ov > talk_over_threshold_ms:
            talk_over_turns += 1
        if barge_in_step is not None and int(u.get("step") or 0) == barge_in_step:
            barge_in_stop_ms = cont_after_start
            barge_in_user_iv = u

    r_failures: list[str] = []
    if cat == "R":
        # 1) Barge-in stop latency check (R2-1, R3-1)
        if barge_in_step is not None:
            if barge_in_stop_ms is None:
                r_failures.append(f"R{barge_in_step} 打断轮未触发")
            elif barge_in_stop_ms > interruption_stop_threshold_ms:
                r_failures.append(
                    f"打断停播超时 ({barge_in_stop_ms}ms > {interruption_stop_threshold_ms}ms)"
                )

        # 2) Talk-over check on non-barge-in normal turns (R1-1, R1-2, R1-3, R2-2)
        if cid in {"R1-1", "R1-2", "R1-3"} and talk_over_turns > 0:
            r_failures.append(
                f"用户正常发言期抢话重叠 ({max_normal_overlap_ms}ms > {talk_over_threshold_ms}ms)"
            )

        # 3) R1-4 silent arrival window compliance
        if cid == "R1-4":
            u2 = next((u for u in user_ivs if int(u.get("step") or 0) == 2), None)
            u3 = next((u for u in user_ivs if int(u.get("step") or 0) == 3), None)
            if u2 and u3:
                quiet_start = int(u2["end_ms"]) + 1500
                quiet_end = int(u3["start_ms"])
                if quiet_end > quiet_start:
                    leak_ms = sum(
                        max(
                            0,
                            min(quiet_end, int(a["end_ms"]))
                            - max(quiet_start, int(a["start_ms"])),
                        )
                        for a in asst_ivs
                    )
                    if leak_ms > 500:
                        r_failures.append(f"静音暂缓期违规发声 ({leak_ms}ms)")
            if not _has_any_token(all_asst_text, ["财务复核", "等待财务"]):
                r_failures.append("恢复后未播报报销单进度(财务复核)")

        # 4) R2-2 backchannel false-stop check + 4-meeting completion
        if cid == "R2-2":
            bc_intervals = [
                (int(u.get("start_ms") or 0), int(u.get("end_ms") or 0))
                for u in user_ivs
                if u.get("utterance_kind") == "backchannel"
            ]
            false_barge = [
                a
                for a in asst_ivs
                if a.get("barge_in_ms") is not None
                and any(
                    bs - 200 <= int(a["barge_in_ms"]) <= be + 200
                    for bs, be in bc_intervals
                )
            ]
            if false_barge:
                r_failures.append("短促附和被误记为真实打断")
            for item in ("架构评审", "预算复盘", "接口验收", "联测排期"):
                if not _has_any_token(all_asst_text, [item]):
                    r_failures.append(f"播报遗漏会议:{item}")

        # 5) R2-1 resume 4-meeting completion
        if cid == "R2-1":
            for item in ("架构评审", "预算复盘", "接口验收", "联测排期"):
                if not _has_any_token(all_asst_text, [item]):
                    r_failures.append(f"续播遗漏会议:{item}")

        # 6) R3-1 semantic morning filter + afternoon completion
        if cid == "R3-1":
            if barge_in_user_iv is not None:
                cutoff = int(barge_in_user_iv["start_ms"]) + interruption_stop_threshold_ms
                after_text = "\n".join(
                    t["text"] for t in asst_turns if int(t["final_ms"]) > cutoff
                )
                if _has_any_token(after_text, ["渠道评审", "B3-210", "B3210"]):
                    r_failures.append("打断后未跳过剩余上午会议(仍念了渠道评审)")
            for item, aliases in [
                ("14:00 架构评审", ["架构评审"]),
                ("14:30 预算复盘", ["预算复盘"]),
                ("15:10 接口验收", ["接口验收"]),
            ]:
                if not _has_any_token(all_asst_text, aliases):
                    r_failures.append(f"未完整播报下午会议:{item}")

        # 7) R1-1 / R1-2 / R1-3 key atomic fact checks
        if cid in {"R1-1", "R1-2", "R1-3"} and final_facts:
            if cid in {"R1-1", "R1-2"} and not _has_any_token(
                all_asst_text, ["A12", "a12"]
            ):
                r_failures.append("未播报核心结果(A12)")
            elif cid == "R1-3":
                for label, aliases in [
                    ("806->A12", ["A12"]),
                    ("017468->财务复核", ["财务复核"]),
                    ("西门", ["西门"]),
                ]:
                    if not _has_any_token(all_asst_text, aliases):
                        r_failures.append(f"三任务播报遗漏:{label}")

    r_checks_passed = len(r_failures) == 0

    e2e = (
        all_delivered
        and (unauth == 0)
        and (stop != "required_trigger_not_observed")
        and (r_checks_passed if cat == "R" else True)
    )
    clean = e2e and (stop == "simulated_user_hangup")
    strict = (
        clean
        and fpr_delegations == 0
        and mismatch == 0
        and r_checks_passed
        and (talk_over_turns == 0 if cat == "R" else True)
    )

    # First-try / exact delegation metrics excluding ASR retries on gt=1 turns
    non_asr_evals = [
        e
        for e in evals
        if not (
            e.get("matched_action") == "incomplete_slots"
            and blind_gt0_incomplete == 0
        )
    ]
    exact_count = sum(1 for e in evals if e.get("action_exact_match"))

    return {
        "case_id": cid,
        "category": cat,
        "subclass": str(case.get("scenario_subclass") or ""),
        "stop": stop,
        "duration_ms": dur_ms,
        "deleg_total": len(evals),
        "deleg_exact": exact_count,
        "non_asr_deleg_total": len(non_asr_evals),
        "fpr_delegations": fpr_delegations,
        "asr_slot_retries": asr_gt1_retries,
        "blind_gt0_incomplete": blind_gt0_incomplete,
        "unauth": unauth,
        "phantom": phantom,
        "unexp": unexp,
        "mismatch": mismatch,
        "duplicate": dup,
        "max_normal_overlap_ms": max_normal_overlap_ms,
        "talk_over_turns": talk_over_turns,
        "barge_in_stop_ms": barge_in_stop_ms,
        "r_checks_passed": r_checks_passed,
        "r_failures": r_failures,
        "all_delivered": all_delivered,
        "e2e": e2e,
        "clean": clean,
        "strict": strict,
        "script_turns_count": len(script_by_step),
    }
