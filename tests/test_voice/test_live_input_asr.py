import json

import pytest


def test_input_wer_uses_only_caller_and_deduplicated_native_input(tmp_path):
    pytest.importorskip("jiwer")
    from scripts.score_live_input_asr import score_call

    evidence = tmp_path / "diagnostics/evidence"
    evidence.mkdir(parents=True)
    turns = [
        {"role": "assistant_context", "text": "Wrong speaker"},
        {"role": "user", "started": 2, "text": "1,200 seats.", "complete": True},
        {"role": "user", "started": 1, "text": "Book", "complete": True},
    ]
    path = evidence / "user-inputs.jsonl"
    path.write_text("\n".join(map(json.dumps, turns)))
    taps = tmp_path / "audio/taps"
    taps.mkdir(parents=True)
    events = [
        {"type": "session.started", "session": {"delegation": {"type": "client"}}},
        {"type": "session.output_transcript.delta", "delta": "wrong speaker"},
        {
            "type": "session.input_transcript.delta",
            "start_ms": 20,
            "delta": " 1200",
            "event_id": "b",
        },
        {
            "type": "session.input_transcript.delta",
            "start_ms": 10,
            "delta": "BOOK",
            "event_id": "a",
        },
        {
            "type": "session.input_transcript.delta",
            "start_ms": 10,
            "delta": "BOOK",
            "event_id": "a",
        },
        {"type": "session.closed"},
    ]
    trace = taps / "live.jsonl"
    trace.write_text(
        "\n".join(json.dumps({"direction": "received", "event": e}) for e in events)
    )
    scored = score_call(tmp_path)
    assert (scored["reference_words"], scored["deletions"], scored["wer"]) == (
        3,
        1,
        1 / 3,
    )
    assert scored["edits"][0]["reference"] == "seats"
    turns[1]["complete"] = False
    path.write_text("\n".join(map(json.dumps, turns)))
    with pytest.raises(ValueError, match="partial"):
        score_call(tmp_path)
