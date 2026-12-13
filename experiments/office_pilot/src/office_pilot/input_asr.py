"""Caller TTS text versus GPT-Live native input transcription, over a whole call."""

import json
import subprocess
import unicodedata

from jiwer import process_words

from realbench.diagnostics.intent.io import write_json

# ICU dictionary segmentation gives Mandarin WER a word-level unit.
SEGMENT = """
const fs = require('node:fs');
const seg = new Intl.Segmenter('zh-CN', {granularity: 'word'});
const words = JSON.parse(fs.readFileSync(0, 'utf8')).map(
    s => [...seg.segment(s)].filter(w => w.isWordLike).map(w => w.segment));
process.stdout.write(JSON.stringify({icu: process.versions.icu, words}));
"""


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(" " if unicodedata.category(c)[0] in "PZ" else c for c in text)


def caller_reference(directory, run):
    if run.get("stop") == "infrastructure_error":
        raise ValueError("infrastructure_error")
    turns = []
    ended = []
    with (directory / "events.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "user_start":
                if row["step"] != len(turns) + 1 or not row["utterance"].strip():
                    raise ValueError("missing_caller_tts_reference")
                turns.append(row["utterance"])
            elif row["event"] == "user_end":
                ended.append(row["step"])
    if (
        not turns
        or ended != list(range(1, len(turns) + 1))
        or len(turns) != run["turns_sent"]
    ):
        raise ValueError("incomplete_caller_audio")
    return turns


def live_hypothesis(directory):
    fragments = []
    seen = set()
    starts = closes = 0
    with (directory / "protocol.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["direction"] != "received":
                continue
            event = row["event"]
            kind = event["type"]
            if kind == "session.started":
                starts += 1
            elif kind == "session.closed":
                closes += 1
            elif kind == "session.input_transcript.delta":
                identifier = event.get("event_id")
                if identifier and identifier in seen:
                    continue
                seen.add(identifier)
                fragments.append((event["start_ms"], event["delta"]))
    if (starts, closes) != (1, 1):
        raise ValueError("incomplete_live_session")
    fragments.sort(key=lambda item: item[0])
    return "".join(delta for _, delta in fragments)


def error_rate(reference, hypothesis):
    if not reference:
        raise ValueError("empty_normalized_reference")
    alignment = process_words(" ".join(reference), " ".join(hypothesis))
    return dict(
        reference_units=len(reference),
        substitutions=alignment.substitutions,
        deletions=alignment.deletions,
        insertions=alignment.insertions,
        rate=alignment.wer,
    )


def score_caller(directory):
    run = json.loads((directory / "run.json").read_text())
    if run["simulation"] not in {"gpt-live-client", "gpt-live-responses"}:
        raise ValueError("live_frontend_input_transcript_unavailable")
    turns = caller_reference(directory, run)
    hyp = live_hypothesis(directory)
    ref_text, hyp_text = map(normalized, (" ".join(turns), hyp))
    result = dict(
        reference_turns=turns,
        hypothesis=hyp,
        cer=error_rate("".join(ref_text.split()), "".join(hyp_text.split())),
    )
    try:
        js = subprocess.run(
            ["node", "-e", SEGMENT],
            input=json.dumps([ref_text, hyp_text]),
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return dict(
            **result, wer=None, wer_unavailable="node_intl_segmenter_unavailable"
        )
    tokens = json.loads(js.stdout)
    return dict(**result, wer=error_rate(*tokens["words"]), icu=tokens["icu"])


def report(live, output, ids):
    """Pool edit counts and reference units over scored calls (corpus micro-average)."""
    return report_directories({name: live / name for name in ids}, output)


def report_directories(directories, output):
    """Pool calls selected from one or more attempt directories."""
    calls = {}
    for name, directory in directories.items():
        try:
            if directory is None:
                raise ValueError("invalid_or_missing_evidence")
            calls[name] = score_caller(directory)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            calls[name] = {"unavailable": str(exc)}
    result = {
        "protocol": "office-live-input-asr-zh-v1",
        "aggregation": "micro",
        "selected_calls": len(calls),
        "calls": calls,
    }
    for metric in ("cer", "wer"):
        rows = [call[metric] for call in calls.values() if call.get(metric)]
        counts = {
            k: sum(r[k] for r in rows)
            for k in ("reference_units", "substitutions", "deletions", "insertions")
        }
        errors = counts["substitutions"] + counts["deletions"] + counts["insertions"]
        rate = errors / counts["reference_units"] if rows else None
        result[f"micro_{metric}"] = rate
        result[metric] = dict(
            **counts,
            scored_calls=len(rows),
            rate=rate,
        )
    write_json(output, result)
    return result
