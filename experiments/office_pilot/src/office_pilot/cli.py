"""Generate and evaluate Mandarin office voice scenarios."""

import argparse
import asyncio
from pathlib import Path

from .fixtures import DATA_DIR, SCENES, legacy_pilot


def main(argv=None):
    parser = argparse.ArgumentParser(prog="office-pilot", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    gen = commands.add_parser(
        "generate-seeds", help="Author and review a batch of seeds"
    )
    gen.add_argument("--theme", required=True)
    gen.add_argument("--count", type=int, required=True)
    gen.add_argument("--buckets", choices=SCENES, nargs="+", default=list(SCENES))
    gen.add_argument("--db", type=Path, default=DATA_DIR / "office_db.json")
    gen.add_argument("--output", required=True, type=Path)
    gen.add_argument("--resume", action="store_true")

    prep = commands.add_parser(
        "prepare-scenarios", help="Build case files and synthesize timed caller audio"
    )
    inputs = prep.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path)
    inputs.add_argument("--seed-batch", type=Path)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--resume", action="store_true")

    gate = commands.add_parser("text-gate", help="Run three clean-text trials per case")
    gate.add_argument("cases", type=Path)
    gate.add_argument("output", type=Path)

    live = commands.add_parser(
        "run-live", help="Run a prepared case against GPT-Live or Qwen Audio Agent"
    )
    live.add_argument(
        "--qwen-agent-config",
        type=Path,
        help="Select Qwen Audio Agent using this image configuration",
    )
    live.add_argument(
        "--pilot",
        type=Path,
        help="Prepared case directory (default: original office pilot)",
    )
    live.add_argument("--output", type=Path, required=True)
    live.add_argument("--case", required=True)
    live.add_argument(
        "--delegation-mode", choices=["client", "responses"], default="client"
    )
    live.add_argument(
        "--office-noise-snr-db",
        type=float,
        help="Continuous synthetic ventilation noise relative to active scripted speech",
    )
    live.add_argument(
        "--mock-backend",
        action="store_true",
        help="Force Track 1 controllable mock backend mode (auto-enabled when case.json contains mock_backend)",
    )
    live.add_argument(
        "--mock-router-model",
        help="Optional lightweight LLM model name for Stage 2 mock router fallback",
    )
    live.add_argument("--timeout", type=int, default=300)
    live.add_argument("--trigger-wait", type=int, default=120)
    live.add_argument("--final-wait", type=int, default=90)

    asr = commands.add_parser(
        "transcribe-playback", help="Transcribe the agent channel from a saved call"
    )
    asr.add_argument("directory", type=Path)

    scoring = commands.add_parser("score", help="Stage 5: grade saved office calls")
    for option in ("cases", "live", "output", "metrics-config"):
        scoring.add_argument("--" + option, type=Path, required=True)
    scoring.add_argument("--task-ids", nargs="+")
    fixed = commands.add_parser(
        "score-fixed", help="Grade frozen office50 main-set speech or text traces"
    )
    fixed.add_argument("--run", type=Path, required=True)
    fixed.add_argument("--output", type=Path, required=True)
    fixed.add_argument("--mode", choices=["speech", "text"], required=True)
    fixed.add_argument(
        "--cases", type=Path, help="Prepared speech cases (default RUN/pack)"
    )
    fixed.add_argument(
        "--metrics-config",
        type=Path,
        default=Path(__file__).resolve().parents[4] / "examples/office-metrics.yaml",
    )
    fixed.add_argument("--task-ids", nargs="+")
    fixed.add_argument(
        "--judge-cache",
        type=Path,
        help="Prior judge requests, keyed by case ID and prompt hash",
    )
    fixed.add_argument("--outcome-only", action="store_true")
    fixed.add_argument(
        "--cache-only",
        action="store_true",
        help="Only reuse validated judge responses, with --outcome-only",
    )
    inputs_asr = commands.add_parser(
        "score-input-asr", help="Compare caller TTS text with Live input transcripts"
    )
    inputs_asr.add_argument("--live", type=Path, required=True)
    inputs_asr.add_argument("--output", type=Path, required=True)
    inputs_asr.add_argument("--task-ids", nargs="+")

    args = parser.parse_args(argv)
    if args.command == "generate-seeds":
        if args.count < 1 or not args.theme.strip():
            gen.error("Provide a non-empty theme and a positive count")
        from .generate_seeds import build

        build(args)
    elif args.command == "prepare-scenarios":
        from .prepare_scenarios import prepare

        prepare(args.source, args.output, args.resume, args.seed_batch)
    elif args.command == "text-gate":
        from realbench.utils.env_config import load_provider_environment

        from .text_gate import main as text_gate

        args.output.touch(exist_ok=False)
        load_provider_environment()
        asyncio.run(text_gate(args.cases, args.output))
    elif args.command == "run-live":
        from loguru import logger

        from .run_live import run

        args.pilot = args.pilot or legacy_pilot()
        logger.disable("realbench")
        run(args)
    elif args.command == "transcribe-playback":
        from .transcribe_playback import observe

        asyncio.run(observe(args.directory))
    elif args.command == "score-fixed":
        from .fixed_score import score_fixed

        options = vars(args).copy()
        options.pop("command")
        score_fixed(**options)
    elif args.command == "score":
        from .evidence import read
        from .fixed_score import score_fixed
        from .input_asr import report
        from .score import score

        manifest = args.cases / "manifest.json"
        if manifest.is_file():
            entries = read(manifest).get("cases", [])
            ids = [e.get("case_id") if isinstance(e, dict) else e for e in entries]
            if ids and set(ids) == {f"M{i:02}" for i in range(1, 51)}:
                score_fixed(
                    args.live.parent,
                    args.output,
                    "speech",
                    cases=args.cases,
                    task_ids=args.task_ids,
                    metrics_config=args.metrics_config,
                    live_dir=args.live,
                )
                return
        summary = score(
            args.cases, args.live, args.output, args.metrics_config, args.task_ids
        )
        report(args.live, args.output / "input_asr.json", summary["cases"])
    elif args.command == "score-input-asr":
        from .input_asr import report

        ids = args.task_ids or sorted(p.name for p in args.live.iterdir() if p.is_dir())
        report(args.live, args.output, ids)


if __name__ == "__main__":
    main()
