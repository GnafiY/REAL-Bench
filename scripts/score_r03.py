"""Score the text handed to a backend using saved REAL-Bench evidence."""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import tiktoken

from realbench.config import DEFAULT_API_CONFIG_DIR
from realbench.data_model.diagnostics import DiagnosticEvidence
from realbench.diagnostics.config import MetricsConfig
from realbench.diagnostics.intent.io import write_json, write_jsonl
from realbench.diagnostics.model import DiagnosticJsonModel, RequestBudget
from realbench.diagnostics.r03 import (
    TOKENIZER,
    HandoffScore,
    JudgeDecision,
    handoff_judge,
    score_evidence,
    score_metadata,
    summarize,
    with_handoff_times,
)


def saved_rows(directory: Path, filename: str, embedded: list[dict]) -> list[dict]:
    """Read a JSONL sidecar or the same rows embedded in an older bundle."""
    path = directory / filename
    if not path.is_file():
        return embedded
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def score_simulation(
    evidence_path: Path,
    encoding: tiktoken.Encoding,
    judge: Callable[[dict], JudgeDecision] | None,
) -> tuple[list[HandoffScore], str]:
    """Read one archived evidence bundle, including legacy sidecars."""
    raw = json.loads(evidence_path.read_text(encoding="utf-8"))
    directory = evidence_path.parent
    for key, filename in (
        ("backend_inputs", "backend-inputs.jsonl"),
        ("user_inputs", "user-inputs.jsonl"),
    ):
        raw[key] = saved_rows(directory, filename, raw.get(key, []))
    evidence = with_handoff_times(DiagnosticEvidence.model_validate(raw), directory)
    return score_evidence(evidence, encoding, judge)


def simulation_evidence(simulation: Path) -> Path | None:
    """Use the saved bundle at the known simulation location."""
    directory = simulation / "diagnostics" / "evidence"
    candidate = directory / "evidence.json"
    if any(part.is_symlink() for part in (directory.parent, directory, candidate)):
        return None
    return candidate if candidate.is_file() else None


def evidence_paths(path: Path) -> list[Path]:
    """Locate saved evidence for a supplied run, simulation, or evidence directory."""
    if path.is_file() and path.name == "evidence.json":
        return [path]
    direct = path / "evidence.json"
    if not direct.is_symlink() and direct.is_file():
        return [direct]
    single = simulation_evidence(path)
    if single is not None:
        return [single]
    artifacts = path / "artifacts" if (path / "artifacts").is_dir() else path
    if artifacts.is_symlink():
        return []
    return sorted(
        candidate
        for task in artifacts.glob("task_*")
        if not task.is_symlink() and task.is_dir()
        for simulation in task.glob("sim_*")
        if not simulation.is_symlink() and simulation.is_dir()
        if (candidate := simulation_evidence(simulation)) is not None
    )


def configured_judge(
    api_config_dir: str, directory: Path
) -> tuple[str, Callable[[dict], JudgeDecision]]:
    """Use the same Judge profile and labeling mechanism as main diagnostics."""
    config = MetricsConfig.model_validate(
        {"measures": ["r03"], "api_config_dir": api_config_dir}
    )
    model = DiagnosticJsonModel(config, "r03", directory, RequestBudget(None))
    return config.profile("r03").model, handoff_judge(model)


def main() -> None:
    """Read saved evidence and write an independent R03 report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="+", type=Path, help="Saved run, simulation, or evidence paths"
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="Directory for the R03 report"
    )
    parser.add_argument(
        "--counts-only",
        action="store_true",
        help="Count tokens without calling the judge",
    )
    parser.add_argument(
        "--api-config-dir",
        default=DEFAULT_API_CONFIG_DIR,
        help="Directory for the existing JUDGE profile",
    )
    args = parser.parse_args()

    files = {}
    for path in args.paths:
        found = evidence_paths(path.resolve())
        if not found:
            parser.error(f"No saved evidence found at {path}")
        files.update(dict.fromkeys(found))

    model, judge = (
        (None, None)
        if args.counts_only
        else configured_judge(args.api_config_dir, args.output_dir / "requests")
    )
    encoding = tiktoken.get_encoding(TOKENIZER)
    scores = []
    statuses = Counter()
    for path in files:
        rows, status = score_simulation(path, encoding, judge)
        scores.extend(rows)
        statuses[status] += 1

    metadata = score_metadata(model)
    write_jsonl(
        args.output_dir / "handoffs.jsonl",
        [row.model_dump(mode="json") | metadata for row in scores],
    )
    summary_path = args.output_dir / "summary.json"
    write_json(
        summary_path,
        metadata
        | {
            "simulations": dict(statuses),
            "prompt": summarize(scores, "prompt"),
            "steer": summarize(scores, "steer"),
        },
    )
    print(summary_path.resolve())


if __name__ == "__main__":
    main()
