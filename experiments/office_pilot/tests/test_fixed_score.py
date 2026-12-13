"""Regressions for the fixed-v1 saved-trace scorer."""

import json

import pytest
from office_pilot.evidence import read
from office_pilot.fixed_delivery import speech_delivery
from office_pilot.fixed_score import (
    FROZEN,
    MAIN,
    ensure_script,
    expected_state,
    resolve_call,
)
from office_pilot.fixtures import DATA_DIR


def test_first_valid_selection_and_flat_layout(tmp_path):
    selected = tmp_path / "selected"
    selected.mkdir()
    marker = selected / "M01.json"
    marker.write_text(json.dumps({"trace": "attempts/M01/attempt-2/M01"}))
    assert (
        resolve_call(tmp_path, "M01", tmp_path / "live")
        == tmp_path / "attempts/M01/attempt-2/M01"
    )
    (tmp_path / "live").mkdir()
    assert resolve_call(tmp_path, "M01", tmp_path / "live") == tmp_path / "live/M01"
    marker.write_text(json.dumps({"trace": "../foreign/M01"}))
    with pytest.raises(ValueError, match="Invalid selected"):
        resolve_call(tmp_path, "M01")


def test_incomplete_script_and_missing_playback():
    case = read(MAIN / "M01/case.json")
    script = [(line["step"], line["utterance"]) for line in case["user_script"]]
    ensure_script(case, script + [(5, "谢谢")])
    with pytest.raises(ValueError, match="fixed script"):
        ensure_script(case, script[:-1])

    def unexpected_request(*args):
        pytest.fail("no audible evidence to judge")

    delivered, written, _ = speech_delivery(
        case, {}, [], [], [], False, unexpected_request
    )
    assert delivered is None and written
    delivered, _, _ = speech_delivery(
        case, {"agent_playback_intervals": []}, [], [], [], True, unexpected_request
    )
    assert delivered is False


def test_reference_hash_detects_changed_write():
    initial = read(DATA_DIR / "office50-candidates/office_db.json")
    reference = read(FROZEN / "main-oracle.json")["M12"]
    final = expected_state(initial, reference)
    assert len(final["docs"]) == len(initial["docs"]) + 2
    reference["actions"][0]["args"]["title"] = "变更"
    with pytest.raises(ValueError, match="Reference replay"):
        expected_state(initial, reference)


def test_stage_five_selects_frozen_scorer(tmp_path, monkeypatch):
    from office_pilot import cli, fixed_score

    prepared = tmp_path / "pack"
    prepared.mkdir()
    (prepared / "manifest.json").write_text(
        json.dumps({"cases": [f"M{i:02}" for i in range(1, 51)]})
    )
    called = {}

    def capture(run, output, mode, **kwargs):
        called.update(run=run, mode=mode, **kwargs)

    monkeypatch.setattr(fixed_score, "score_fixed", capture)
    cli.main(
        [
            "score",
            "--cases",
            str(prepared),
            "--live",
            str(tmp_path / "live"),
            "--output",
            str(tmp_path / "out"),
            "--metrics-config",
            "config.yaml",
            "--task-ids",
            "M24",
        ]
    )
    assert (called["mode"], called["cases"], called["task_ids"]) == (
        "speech",
        prepared,
        ["M24"],
    )
