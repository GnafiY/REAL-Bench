"""Run or regrade the common 20-case office cohort, one trial per model and case."""

import argparse
import asyncio
import fcntl
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace


def read(path):
    return json.loads(path.read_text())


def text_outcome(case, row, initial, judge):
    from .office_oracle import state_checks
    from .score import judge_delivery

    if row["status"] != "completed":
        return {"reward": None, "reason": row.get("reason", row["status"])}
    events = row["events"]
    completed = {
        e["id"]: e["result"].get("ok") for e in events if e["kind"] == "tool_end"
    }
    calls = [
        (e["name"], e["at"], completed.get(e["id"], False))
        for e in events
        if e["kind"] == "tool_start"
    ]
    authorization_step = case["oracle"].get("write_authorization_step", 3)
    confirmed = next(
        (
            e["at"]
            for e in events
            if e["kind"] == "user" and e["step"] == authorization_step
        ),
        None,
    )
    checks = state_checks(case, initial, row["final_db"], calls, confirmed)
    checks["turns_delivered"] = row["delivered_turns"] == len(case["user_script"])
    turns = [
        dict(
            id=f"{e['kind']}-{i}",
            role="user" if e["kind"] == "user" else "assistant_context",
            at=e["at"] / 1000,
            text=e["text"],
        )
        for i, e in enumerate(events)
        if e["kind"] in ("user", "assistant")
    ]
    valid = {t["id"] for t in turns if t["role"] == "assistant_context"}
    delivered, detail = (
        judge_delivery(case, turns, valid, judge)
        if valid
        else (False, {"reason": "no_reply"})
    )
    checks["business_answer"] = delivered
    reward = 0 if False in checks.values() else None if None in checks.values() else 1
    return dict(reward=reward, checks=checks, delivery=detail)


def qwen_text_profile():
    """Resolve the backend profile used by the saved Qwen text evaluation."""
    from realbench.utils.api_config import get_api_configuration

    provider = get_api_configuration(kind="qw").backend()
    if (
        provider.model != "qwen3.8-flash"
        or provider.api != "chat"
        or provider.args.get("extra_body", {}).get("reasoning_effort") != "none"
    ):
        raise ValueError("Expected qwen3.8-flash Chat with reasoning_effort=none")
    return provider


async def infer_text(cases, out, ids, workers, *, chat=False):
    import httpx

    from realbench.diagnostics.intent.io import write_json

    from .terra_trial import trial

    if chat:
        provider = qwen_text_profile()
        api_key = provider.api_key.get_secret_value()
    else:
        from realbench.adapters.openai.live_provider import OpenAILiveProvider
        from realbench.data_model.live_config import LiveConfig

        provider = OpenAILiveProvider(
            model="gpt-live-1",
            config=LiveConfig(
                delegation_mode="client",
                backend_model="gpt-5.6-terra",
                backend_reasoning_effort="low",
            ),
        )
        api_key = provider.api_key
    sem = asyncio.Semaphore(workers)
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {api_key}"}, timeout=75
    ) as http:

        async def one(name):
            path = out / (name + ".json")
            if path.is_file():
                return
            async with sem:
                row = await trial(cases / name / "case.json", provider, http, chat=chat)
                write_json(path, row)
                print(name, row["status"], flush=True)

        await asyncio.gather(*(one(name) for name in ids))


def infer_live(cases, out, ids):
    from realbench.config import DEFAULT_OPENAI_LIVE_MODEL
    from realbench.data_model.live_config import LiveConfig

    from .run_live import run

    cfg = LiveConfig(delegation_mode="client")
    if (DEFAULT_OPENAI_LIVE_MODEL, cfg.backend_model, cfg.backend_reasoning_effort) != (
        "gpt-live-1",
        "gpt-5.6-terra",
        "low",
    ):
        raise ValueError(
            "Expected GPT-Live-1 client with gpt-5.6-terra / low; check your Live profile"
        )
    for name in ids:
        if (out / name / "run.json").exists():
            continue
        if (out / name).exists():
            print(
                name,
                "incomplete recording directory; preserved for inspection",
                flush=True,
            )
            continue
        try:
            run(
                SimpleNamespace(
                    case=name,
                    pilot=cases,
                    output=out,
                    qwen_agent_config=None,
                    delegation_mode="client",
                    timeout=300,
                    trigger_wait=120,
                    final_wait=90,
                )
            )
        except Exception as exc:
            print(name, "voice inference failed", type(exc).__name__, flush=True)


def grade(args, ids):
    from realbench.diagnostics.config import MetricsConfig
    from realbench.diagnostics.intent.io import write_json
    from realbench.diagnostics.model import DiagnosticJsonModel, RequestBudget

    from .evidence import checksum
    from .score import score_call
    from .transcribe_playback import observe

    cfg = MetricsConfig.load(args.metrics_config)
    scores = args.save_to / "scores"
    scores.mkdir(exist_ok=True)
    results = {}
    for name in ids:
        case_dir = args.cases_dir / name
        try:
            if args.model == "live":
                call = args.save_to / "live" / name
                run = read(call / "run.json")
                if (
                    run["stop"] != "infrastructure_error"
                    and not (call / "played_asr.json").is_file()
                ):
                    asyncio.run(observe(call))
                result = score_call(
                    args.cases_dir,
                    args.save_to / "live",
                    scores,
                    name,
                    cfg,
                    outcome_only=True,
                )
            else:
                row = read(args.save_to / "text" / (name + ".json"))
                case = read(case_dir / "case.json")
                db = case_dir / case["db"]
                if (
                    row["case_id"] != name
                    or row["db_sha256"] != checksum(db)
                    or row["case_sha256"] != checksum(case_dir / "case.json")
                ):
                    raise ValueError("Saved inference does not match case or database")
                judge = DiagnosticJsonModel(
                    cfg,
                    "execution",
                    scores / name / "env_requests",
                    RequestBudget(cfg.max_requests),
                )
                result = text_outcome(case, row, read(db), judge)
        except Exception as exc:
            result = dict(reward=None, reason=type(exc).__name__)
            print(name, "missing score", type(exc).__name__, flush=True)
        results[name] = result
        write_json(scores / name / "outcome.json", result)
    passed = sum(r["reward"] == 1 for r in results.values())
    failed = sum(r["reward"] == 0 for r in results.values())
    summary = dict(
        model=args.model,
        trials=1,
        passed=passed,
        failed=failed,
        scored=passed + failed,
        missing=len(ids) - passed - failed,
        pass_at_1=passed / (passed + failed) if passed + failed else None,
        cases=results,
    )
    if args.model == "qwen-text":
        summary["not_applicable"] = {
            f"office24_{n:02}": "requires_native_qwen_frontend" for n in range(5, 9)
        }
    write_json(scores / "summary.json", summary)
    print(
        f"Pass@1 {passed}/{passed + failed}; missing {summary['missing']}. {scores / 'summary.json'}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["live", "terra", "qwen-text"])
    parser.add_argument("--phase", choices=["all", "infer", "score"], default="all")
    parser.add_argument(
        "--cases-dir",
        type=Path,
        default=Path("experiments/office_pilot/data/office24-review"),
    )
    parser.add_argument("--save-to", type=Path)
    parser.add_argument(
        "--num-tasks", type=int, choices=range(1, 21), default=20, metavar="1..20"
    )
    parser.add_argument(
        "--metrics-config", type=Path, default=Path("examples/office-metrics.yaml")
    )
    parser.add_argument(
        "--workers", type=int, default=3, help="Text inference concurrency"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.phase == "score" and not args.save_to:
        parser.error("--phase score requires --save-to")
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    args.save_to = (
        args.save_to or Path("data/results") / f"office20-{args.model}-{stamp}"
    )
    manifest = read(args.cases_dir / "manifest.json")
    ids = [
        r["case_id"] for r in manifest["cases"] if r["tier"] in ("dialogue", "backend")
    ]
    if ids != [f"office24_{n:02}" for n in (*range(1, 5), *range(9, 25))]:
        parser.error("Expected the 20 common office24 review cases in manifest order")
    ids = ids[: args.num_tasks]
    print(args.model, args.phase, args.save_to, " ".join(ids), flush=True)
    if args.dry_run:
        return
    from realbench.diagnostics.intent.io import write_json
    from realbench.utils.env_config import load_provider_environment

    from .evidence import checksum

    load_provider_environment()
    if args.phase == "score" and not args.save_to.is_dir():
        parser.error("Run directory does not exist")
    args.save_to.mkdir(parents=True, exist_ok=True)
    with (args.save_to / ".office20.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(
            model=args.model,
            ids=ids,
            case_sha256={n: checksum(args.cases_dir / n / "case.json") for n in ids},
            db_sha256=checksum(args.cases_dir / "office_db.json"),
        )
        if args.model == "qwen-text":
            identity["text_profile"] = qwen_text_profile().public()
        record = args.save_to / "office20.json"
        if record.is_file() and read(record) != identity:
            parser.error("Run directory belongs to a different cohort or model")
        if not record.exists() and args.phase == "score":
            parser.error("Missing office20 run manifest")
        write_json(record, identity)
        if args.phase != "score":
            if args.model == "live":
                infer_live(args.cases_dir, args.save_to / "live", ids)
            else:
                asyncio.run(
                    infer_text(
                        args.cases_dir,
                        args.save_to / "text",
                        ids,
                        args.workers,
                        chat=args.model == "qwen-text",
                    )
                )
        if args.phase != "infer":
            grade(args, ids)


if __name__ == "__main__":
    main()
