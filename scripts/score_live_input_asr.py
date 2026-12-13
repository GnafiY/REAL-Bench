"""Score English GPT-Live client input ASR against delivered caller text.

Usage: python scripts/score_live_input_asr.py RUN_DIRECTORY [--output report.json]
Requires the voice extra and a completed run with --audio-taps. Report corpus
WER across whole calls using caller-only reference turns and native Live input
deltas. Case and punctuation are normalized. Written emails, spelled names
and spoken numbers can still differ from their reference orthography.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

from jiwer import process_words


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"\b\d{1,3}(?:,\d{3})+\b", lambda m: m[0].replace(",", ""), text)
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text))


def live_input(path):
    """Reconstruct the raw input transcript, independent of backend delegations."""
    started = closed = False
    fragments = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["direction"] != "received":
                continue
            event = row["event"]
            kind = event["type"]
            if kind == "session.started":
                if started:
                    raise ValueError("multiple Live sessions in one trace")
                if event["session"]["delegation"]["type"] != "client":
                    raise ValueError("expected a client delegation session")
                started = True
            elif kind == "session.closed":
                closed = True
            elif kind == "session.input_transcript.delta":
                event_id = event.get("event_id")
                if event_id and event_id in seen:
                    continue
                if event_id:
                    seen.add(event_id)
                fragments.append((event["start_ms"], event["delta"]))
    if not (started and closed):
        raise ValueError("missing Live session start or end")
    fragments.sort(key=lambda item: item[0])
    return "".join(delta for _, delta in fragments)


def score_call(root):
    path = root / "diagnostics/evidence/user-inputs.jsonl"
    with path.open(encoding="utf-8") as stream:
        turns = [r for line in stream if (r := json.loads(line))["role"] == "user"]
    if any(
        not turn["complete"] or turn.get("unavailable_reason") or not turn["text"]
        for turn in turns
    ):
        raise ValueError("partial or unavailable caller reference")
    turns.sort(key=lambda turn: turn["started"])
    reference = normalize(" ".join(turn["text"] for turn in turns))
    if not reference:
        raise ValueError("empty caller reference")
    hypothesis = normalize(live_input(root / "audio/taps/live.jsonl"))
    alignment = process_words(reference, hypothesis)
    edits = [
        {
            "type": chunk.type,
            "reference_word_index": chunk.ref_start_idx,
            "hypothesis_word_index": chunk.hyp_start_idx,
            "reference": " ".join(
                alignment.references[0][chunk.ref_start_idx : chunk.ref_end_idx]
            ),
            "hypothesis": " ".join(
                alignment.hypotheses[0][chunk.hyp_start_idx : chunk.hyp_end_idx]
            ),
        }
        for chunk in alignment.alignments[0]
        if chunk.type != "equal"
    ]
    return {
        "caller_turns": len(turns),
        "reference_words": len(alignment.references[0]),
        "substitutions": alignment.substitutions,
        "deletions": alignment.deletions,
        "insertions": alignment.insertions,
        "wer": alignment.wer,
        "edits": edits,
    }


def score_run(directory):
    run = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    calls = []
    for sim in run["simulation_index"]:
        task, identifier = sim["task_id"], sim["id"]
        row = {"task_id": task, "simulation_id": identifier, "trial": sim["trial"]}
        root = directory / "artifacts" / f"task_{task}" / f"sim_{identifier}"
        try:
            row.update(score_call(root))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row["unavailable"] = str(exc)
        calls.append(row)
    scored = [row for row in calls if "wer" in row]
    totals = {
        key: sum(row[key] for row in scored)
        for key in (
            "caller_turns",
            "reference_words",
            "substitutions",
            "deletions",
            "insertions",
        )
    }
    errors = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    return {
        "metric": "live-client-input-wer-en-v1",
        "scored_calls": len(scored),
        "indexed_calls": len(calls),
        "tasks_without_indexed_call": sorted(
            {task["id"] for task in run["tasks"]} - {row["task_id"] for row in calls}
        ),
        **totals,
        "wer": errors / totals["reference_words"] if scored else None,
        "calls": calls,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(score_run(args.run_directory), indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
