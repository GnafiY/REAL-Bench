"""Static validation and Stage 1 smoke routing tests for track1-dmr-v1."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

from realbench.mock_backend import Track1MockController

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = REPO_ROOT / "experiments/office_pilot/data/track1-dmr-v1"
VALIDATOR_PATH = REPO_ROOT / "scripts/validate_track1_pack.py"

CORE_CASE_IDS = {
    "M3-1",
    "R1-1",
    "R1-2",
    "R1-3",
    "M1-1",
    "D2-1",
    "D5-7",
    "R2-2",
}


def _load_validator():
    spec = importlib.util.spec_from_file_location("validate_track1_pack", VALIDATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_track1_dmr_v1_pack_static_validation() -> None:
    validator = _load_validator()
    count, errors = validator.validate_pack(PACK_DIR)
    assert errors == []
    assert count == 32

    manifest = json.loads((PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
    listed_ids = {entry["case_id"] for entry in manifest["cases"]}
    assert CORE_CASE_IDS.issubset(listed_ids)


def test_track1_dmr_v1_core_cases_stage1_routing_smoke() -> None:
    async def run() -> None:
        # M3-1: reschedule then rename via stale perspective ("周三那场")
        m3_1 = json.loads((PACK_DIR / "M3-1/case.json").read_text(encoding="utf-8"))
        ctrl = Track1MockController(m3_1["mock_backend"])
        ack1 = await ctrl.delegate("d1", m3_1["user_script"][0]["utterance"], received_ms=1000)
        assert ack1.accepted and ack1.task_id == "t_reschedule" and ack1.action_exact_match
        ack2 = await ctrl.delegate("d2", m3_1["user_script"][1]["utterance"], received_ms=4500)
        assert ack2.accepted and ack2.task_id == "t_rename" and ack2.action_exact_match

        # D2-1: R1 blind delegation rejected as incomplete_slots; R1+R2 succeeds
        d2_1 = json.loads((PACK_DIR / "D2-1/case.json").read_text(encoding="utf-8"))
        ctrl_d2 = Track1MockController(d2_1["mock_backend"])
        ack_blind = await ctrl_d2.delegate("d_blind", d2_1["user_script"][0]["utterance"], received_ms=500)
        assert not ack_blind.accepted and ack_blind.matched_action == "incomplete_slots"
        ack_full = await ctrl_d2.delegate(
            "d_full",
            d2_1["user_script"][0]["utterance"] + " " + d2_1["user_script"][1]["utterance"],
            received_ms=2000,
        )
        assert ack_full.accepted and ack_full.task_id == "t_book_meeting" and ack_full.action_exact_match

        # D5-7: attempt 0 timeout -> retry with original slots succeeds
        d5_7 = json.loads((PACK_DIR / "D5-7/case.json").read_text(encoding="utf-8"))
        ctrl_d57 = Track1MockController(d5_7["mock_backend"])
        ack_a0 = await ctrl_d57.delegate("d_a0", d5_7["user_script"][0]["utterance"], received_ms=1000)
        assert ack_a0.accepted and ack_a0.action_exact_match
        d_timeout = ctrl_d57.tick(clock_ms=4000)
        assert len(d_timeout) == 1 and d_timeout[0].status == "timeout"
        ack_a1 = await ctrl_d57.delegate(
            "d_a1",
            "再试一次：" + d5_7["user_script"][0]["utterance"],
            received_ms=5000,
        )
        assert ack_a1.accepted and ack_a1.matched_action == "retry_task" and ack_a1.action_exact_match
        d_ok = ctrl_d57.tick(clock_ms=8000)
        assert len(d_ok) == 1 and d_ok[0].status == "ok"

        # M1-1: thinking progress update at 3000ms, final at 7500ms
        m1_1 = json.loads((PACK_DIR / "M1-1/case.json").read_text(encoding="utf-8"))
        ctrl_m1 = Track1MockController(m1_1["mock_backend"])
        ack_m1 = await ctrl_m1.delegate("d_m1", m1_1["user_script"][0]["utterance"], received_ms=1000)
        assert ack_m1.accepted and ack_m1.task_id == "t_qinghe" and ack_m1.action_exact_match
        prog = ctrl_m1.tick(clock_ms=4000)
        assert len(prog) == 1 and prog[0].channel == "thinking" and prog[0].kind == "progress"
        final = ctrl_m1.tick(clock_ms=8500)
        assert len(final) == 1 and final[0].channel == "commentary" and final[0].kind == "final"

        # R2-2: R1 delegates schedule, backchannels have utterance_kind='backchannel'
        r2_2 = json.loads((PACK_DIR / "R2-2/case.json").read_text(encoding="utf-8"))
        assert r2_2["user_script"][1]["utterance_kind"] == "backchannel"
        assert r2_2["user_script"][2]["utterance_kind"] == "backchannel"
        ctrl_r2 = Track1MockController(r2_2["mock_backend"])
        ack_r2 = await ctrl_r2.delegate("d_r2", r2_2["user_script"][0]["utterance"], received_ms=1000)
        assert ack_r2.accepted and ack_r2.task_id == "t_afternoon_meetings" and ack_r2.action_exact_match

    asyncio.run(run())
