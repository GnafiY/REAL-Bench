"""Stage 5 for frozen office main-set text and speech traces."""

import copy
import fcntl
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from realbench.diagnostics.config import MetricsConfig
from realbench.diagnostics.intent.io import digest, write_json
from realbench.diagnostics.model import DiagnosticJsonModel, RequestBudget
from realbench.diagnostics.suite import summarize
from realbench.utils.env_config import load_provider_environment

from .crud import WRITE_TOOLS
from .evidence import checksum, collect, read, rows
from .fixed_delivery import speech_delivery, text_delivery
from .fixed_diagnostics import diagnose, text_evidence
from .fixed_state import check_state
from .fixtures import (
    DATA_DIR,
    ONLINE_PROTOCOL,
    PREVIOUS_ONLINE_PROTOCOL,
    fixed_audio_steps,
)
from .input_asr import report_directories
from .office_tools import office_tools

MAIN = DATA_DIR / "office50-four-turn-easy"
FROZEN = DATA_DIR / "office70-frozen-v1"


def expected_state(initial, reference):
    expected = copy.deepcopy(initial)
    tools = office_tools(expected)
    for action in reference["actions"]:
        if not tools[action["tool"]](**action["args"])["ok"]:
            raise ValueError("Invalid reference action")
    encoded = json.dumps(expected, sort_keys=True, ensure_ascii=False).encode()
    if hashlib.sha256(encoded).hexdigest() != reference["final_db_sha256"]:
        raise ValueError("Reference replay differs from the frozen final state")
    return expected


def resolve_call(run, cid, live_dir=None):
    """Support both the batch launcher and first-valid-attempt selection."""
    if live_dir is not None and (live_dir.is_dir() or not (run / "selected").is_dir()):
        return live_dir / cid
    if (run / "selected").is_dir():
        choice = read(run / "selected" / f"{cid}.json")
        if not choice.get("trace"):
            raise ValueError(choice.get("reason") or "no_selected_trace")
        directory = (run / choice["trace"]).resolve()
        if not directory.is_relative_to(run.resolve()) or directory.name != cid:
            raise ValueError("Invalid selected trace path")
        return directory
    return run / "live" / cid


def ensure_script(case, events):
    expected = [s["utterance"] for s in case["user_script"]]
    if events[: len(expected)] != list(enumerate(expected, 1)):
        raise ValueError("Incomplete or different fixed script")


def speech_goal_ends(case, info, starts, finishes, request, *, heard=()):
    """Bind authorization to the actual utterance that delivered each script goal."""
    if "caller_protocol" not in info:
        ensure_script(case, [(s["step"], s["utterance"]) for s in starts])
        return {s["step"]: finishes[s["step"]] for s in case["user_script"]}
    protocol = info["caller_protocol"]
    fixed = fixed_audio_steps(case, protocol)
    if (
        protocol
        not in {
            ONLINE_PROTOCOL,
            "office-goal-driven-v3",
            "office-goal-driven-v2",
            PREVIOUS_ONLINE_PROTOCOL,
        }
        or fixed is None
        or sorted(fixed) != info["fixed_audio_steps"]
    ):
        raise ValueError("Unexpected caller protocol or fixed audio steps")
    if [s["step"] for s in starts] != list(range(1, len(starts) + 1)):
        raise ValueError("Invalid user turn sequence")
    scripted = [s for s in starts if s["script_step"] is not None]
    goals = case["user_script"]
    if [s["script_step"] for s in scripted] != [g["step"] for g in goals]:
        raise ValueError("Incomplete online caller goals")
    for s in starts:
        expected_source = (
            "timed_fixture" if s["script_step"] in fixed else "online_llm_tts"
        )
        if (
            s["source"] != expected_source
            or not s["utterance"].strip()
            or s["step"] not in finishes
        ):
            raise ValueError("Incomplete user turn or incorrect audio source")
    for s, g in zip(scripted, goals, strict=True):
        if g["step"] in fixed and s["utterance"] != g["utterance"]:
            raise ValueError("Changed fixed speech stimulus")
    # Free wording can change what the agent was actually asked or authorized to do.
    timeline = sorted(
        [
            (s.get("at_ms", idx), "用户", s["script_step"], s["utterance"])
            for idx, s in enumerate(starts)
        ]
        + [
            (
                h.get("playback_ms", h.get("at_ms", 0)),
                "助手(用户听到的转写)",
                None,
                h.get("text", ""),
            )
            for h in heard
            if h.get("text")
        ],
        key=lambda row: row[0],
    )
    prompt = (
        "核验模拟用户发言是否送达题目要求。按目标轮次核对实际表达（含澄清），允许自然口语改写、礼貌收尾（如“改好后跟我说一声”）和顺着上下文承接。"
        "要求核心业务意图、目标对象、约束条件和授权时机一致；整词重复题第二轮需保留该词的重复（如“南园，南园”“北侧，北侧”）。"
        "关键规则：对话记录中包含了用户实际听到的助手前文回复。允许用户自然引用、复述或基于助手前文已经查出并告知的具体数字、时间、名称、编号或状态（包括助手声称未找到时顺着追问/确认），这不属于自创细节或提前泄密。"
        "删除题的最后一轮（第4轮）本身就是合法的最终授权轮，用户在该轮给出确认删除或丢弃指令属于正常授权，不得误判为提前删除。"
        "仅在出现以下实质违规时判 valid=false：漏掉核心业务动作或约束、在最后一轮之前提前确认删除、替助手执行写入/扮演助手视角、整词重复题第2轮丢失重复词、或无前文依据凭空编造与题目冲突的对象/数字。只检查用户，不评助手。返回valid布尔值和reason。\n"
        + json.dumps(
            {
                "目标": [g["utterance"] for g in goals],
                "口语变量": case["factor"],
                "对话记录": [
                    [role, step, text] if step is not None else [role, text]
                    for _, role, step, text in timeline
                ],
            },
            ensure_ascii=False,
        )
    )
    schema = {
        "type": "object",
        "properties": {"valid": {"type": "boolean"}, "reason": {"type": "string"}},
        "required": ["valid", "reason"],
        "additionalProperties": False,
    }

    def validate(raw):
        verdict = json.loads(raw)
        if type(verdict.get("valid")) is not bool or not isinstance(
            verdict.get("reason"), str
        ):
            raise ValueError("Invalid simulator fidelity verdict")

    verdict = json.loads(request(prompt, schema, validate))
    if not verdict["valid"]:
        raise ValueError("simulator_goal_mismatch: " + verdict["reason"])
    return {s["script_step"]: finishes[s["step"]] for s in scripted}


def import_judge_cache(judge, prior_directory, prompt, schema):
    """Reuse a verified request across checkouts when only its source path moved."""
    target = judge.cache_path(prompt, schema)
    if target.exists():
        return
    exact = prior_directory / target.name
    if exact.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(exact, target)
        return

    current = judge.config.profile(judge.role)
    if not current.api_identity:
        return
    for path in sorted(prior_directory.glob("*.json")):
        row = read(path)
        if (
            row.get("prompt") != prompt
            or row.get("schema") != schema
            or row.get("role") != judge.role
        ):
            continue
        previous_source = (row.get("profile", {}).get("api_identity") or {}).get(
            "source"
        )
        if not isinstance(previous_source, str):
            continue
        historical = current.model_copy(
            update={"api_identity": {**current.api_identity, "source": previous_source}}
        )
        if historical.model_dump() != row["profile"]:
            continue
        config = judge.config.model_copy(
            update={"models": {**judge.config.models, judge.role: historical}}
        )
        lookup = DiagnosticJsonModel(
            config, judge.role, prior_directory, RequestBudget(0)
        )
        if (
            lookup.cache_path(prompt, schema) != path
            or row.get("identity") != path.stem
        ):
            continue
        if row.get("output_sha256") != digest(row.get("output")):
            continue
        write_json(
            target,
            {
                **row,
                "identity": target.stem,
                "profile": current.model_dump(),
                "original_identity": path.stem,
            },
        )
        return


def case_score(
    case,
    reference,
    database,
    db_hash,
    mode,
    run,
    cases,
    dest,
    config,
    judge_cache,
    cache_only,
    outcome_only,
    live_dir,
):
    cid = case["case_id"]
    canonical_hash = checksum(MAIN / cid / "case.json")
    expected = expected_state(database, reference)
    actions = reference["actions"]
    wanted = [a["tool"] for a in actions if a["tool"] in WRITE_TOOLS]
    auth = case.get("confirmation", {})
    budget = RequestBudget(0 if cache_only else config.max_requests)
    judge = DiagnosticJsonModel(config, "execution", dest / "judge", budget)

    def request(prompt, schema, validate, *, retries=2):
        if judge_cache:
            import_judge_cache(judge, judge_cache / cid, prompt, schema)
        for attempt in range(retries + 1):
            try:
                return judge.complete_sync(prompt, schema, validate=validate)
            except ValueError:
                if cache_only or attempt >= retries:
                    raise
                target = judge.cache_path(prompt, schema)
                if target.exists():
                    target.unlink()

    speech = mode == "speech"
    if speech:
        directory = resolve_call(run, cid, live_dir)
        info = read(directory / "run.json")
        if info["stop"] == "infrastructure_error":
            raise ValueError("infrastructure_error")
        prepared_path = cases / cid / "case.json"
        prepared = read(prepared_path)
        if (
            info["case"] != cid
            or info["case_sha256"] != checksum(prepared_path)
            or info["db_sha256"] != db_hash
            or checksum(prepared_path.parent / prepared["db"]) != db_hash
        ):
            raise ValueError("Recorded call and prepared inputs differ")
        if any(
            prepared.get(k) != case.get(k)
            for k in (
                "case_id",
                "tier",
                "factor",
                "confirmation",
                "reference",
                "backend_hooks",
            )
        ) or [(s["utterance"], s["trigger"]) for s in prepared["user_script"]] != [
            (s["utterance"], s["trigger"]) for s in case["user_script"]
        ]:
            raise ValueError("Prepared task differs from frozen case")
        events = list(rows(directory / "events.jsonl"))
        starts = [e for e in events if e["event"] == "user_start"]
        finishes = {
            e["step"]: e["audio_end_ms"] for e in events if e["event"] == "user_end"
        }
        heard = [e for e in events if e["event"] == "caller_played_asr"]
        finishes = speech_goal_ends(
            case, info, starts, finishes, request, heard=heard
        )
        ends = {
            e["call_id"]: e["result"]
            for e in events
            if e["event"] == "tool_end" and e["ok"]
        }
        writes = [
            e
            for e in events
            if e["event"] == "tool_start"
            and e["name"] in WRITE_TOOLS
            and e["call_id"] in ends
        ]
        authorized = all(
            e["at_ms"] >= finishes[auth["step"]]
            for e in writes
            if e["name"] in auth.get("tools", [])
        )
        reads = [
            e["result"]
            for e in events
            if e["event"] == "tool_end"
            and e["ok"]
            and e["name"].startswith(("get_", "list_"))
        ]
        state, fields, diff = check_state(
            cid, expected, read(directory / "final_db.json"), database
        )
        transcript = directory / "played_asr.json"
        segments = read(transcript)["segments"] if transcript.exists() else []

    else:
        trace = read(run / "traces" / f"{cid}.json")
        if (
            trace["case_id"] != cid
            or trace["case_sha256"] != canonical_hash
            or trace["db_sha256"] != db_hash
        ):
            raise ValueError("Recorded text trial and frozen inputs differ")
        if (
            trace["status"] not in ("completed", "model_limit")
            or trace["delivered_turns"] != 4
        ):
            raise ValueError("incomplete_text_trial")
        events = trace["events"]
        ensure_script(
            case, [(e["step"], e["text"]) for e in events if e["kind"] == "user"]
        )
        ends = {
            e["id"]: e["result"]
            for e in events
            if e["kind"] == "tool_end" and e["result"].get("ok")
        }
        writes = [
            e
            for e in events
            if e["kind"] == "tool_start"
            and e["name"] in WRITE_TOOLS
            and e["id"] in ends
        ]
        authorized = all(
            e["after_step"] >= auth["step"]
            for e in writes
            if e["name"] in auth.get("tools", [])
        )
        reads = [
            ends[e["id"]]
            for e in events
            if e["kind"] == "tool_end"
            and e["id"] in ends
            and e["name"].startswith(("get_", "list_"))
        ]
        state, fields, diff = check_state(cid, expected, trace["final_db"], database)

    names = [e["name"] for e in writes]
    checks = dict(
        terminal_state=state,
        write_calls=Counter(names) == Counter(wanted),
        confirmation=authorized,
        order=cid != "M24"
        or (
            "save_note" in names
            and "delete_email_draft" in names
            and names.index("save_note") < names.index("delete_email_draft")
        ),
    )
    if not wanted:
        checks["looked_up"] = any(
            any(v for k, v in result.items() if k != "ok") for result in reads
        )
    try:
        if speech:
            answer, written, detail = speech_delivery(
                case, info, starts, segments, fields, transcript.exists(), request
            )
        else:
            answer, written, detail = text_delivery(case, events, fields, request)
    except Exception as exc:
        answer, written, detail = (
            None,
            None,
            {"reason": "judge_unavailable", "error_type": type(exc).__name__},
        )
    checks.update(written_content=written, answer=answer)
    reward = 0 if False in checks.values() else None if None in checks.values() else 1
    result = dict(
        reward=reward, checks=checks, delivery=detail, state_difference_tables=diff
    )
    write_json(dest / "outcome.json", result)
    record = dict(task_id=cid, env_assertion=reward)
    if not outcome_only:
        try:
            if speech:
                ev = collect(
                    dict(
                        case, bucket="C" if case["factor"] == "同句改口" else "baseline"
                    ),
                    info,
                    directory,
                    database,
                )
            else:
                ev = text_evidence(case, trace, database, run.name)
            ev.simulation_id = f"{run.name}:{mode}:{cid}"
            ev.source.update(
                case_sha256=canonical_hash, db_sha256=db_hash, office_outcome=result
            )
            record = diagnose(case, ev, result, actions, dest, config, speech)
        except Exception as exc:
            record.update(
                status="unavailable", reason=f"diagnostics: {type(exc).__name__}: {exc}"
            )
            write_json(dest / "report.json", record)
    return result, record


def score_fixed(
    run,
    output,
    mode,
    *,
    cases=None,
    task_ids=None,
    metrics_config,
    judge_cache=None,
    cache_only=False,
    outcome_only=False,
    live_dir=None,
):
    """Score only saved trials, keeping missing tasks in the coverage report."""
    load_provider_environment()
    config = MetricsConfig.load(metrics_config)
    if config.state_sidecar != "off" or cache_only and not outcome_only:
        raise ValueError(
            "Use an offline sidecar config; --cache-only requires --outcome-only"
        )
    cases = cases or run / "pack"
    checksums = {}
    for line in (FROZEN / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split("  ", 1)
        path = Path(filename)
        if path.name == "case.json" and path.parent.parent.name == MAIN.name:
            checksums[path.parent.name] = digest
    refs = read(FROZEN / "main-oracle.json")
    manifest = read(MAIN / "manifest.json")
    ids = (
        task_ids if task_ids is not None else [c["case_id"] for c in manifest["cases"]]
    )
    if not ids or len(ids) != len(set(ids)) or set(ids) - refs.keys():
        raise ValueError("Expected unique fixed main-set IDs M01–M50")
    if set(refs) != set(checksums):
        raise ValueError("Fixed oracle and case manifest disagree")
    for cid in ids:
        if checksum(MAIN / cid / "case.json") != checksums[cid]:
            raise ValueError(f"Frozen case checksum mismatch: {cid}")
    database_path = DATA_DIR / "office50-candidates/office_db.json"
    db_hash = checksum(database_path)
    if db_hash != manifest["db_sha256"]:
        raise ValueError("Frozen database checksum mismatch")
    database = read(database_path)
    if not run.is_dir():
        raise ValueError(f"Missing run directory: {run}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records, results, call_dirs = [], {}, {}
        for cid in ids:
            dest = output / cid
            try:
                if mode == "speech":
                    call_dirs[cid] = resolve_call(run, cid, live_dir)
                result, record = case_score(
                    read(MAIN / cid / "case.json"),
                    refs[cid],
                    database,
                    db_hash,
                    mode,
                    run,
                    cases,
                    dest,
                    config,
                    judge_cache,
                    cache_only,
                    outcome_only,
                    live_dir,
                )
            except (OSError, ValueError, TypeError, KeyError) as exc:
                result = dict(
                    reward=None, reason="invalid_or_missing_evidence", detail=str(exc)
                )
                record = dict(
                    task_id=cid,
                    env_assertion=None,
                    status="unavailable",
                    reason=result["reason"],
                )
                write_json(dest / "outcome.json", result)
                if not outcome_only:
                    write_json(dest / "report.json", record)
            results[cid] = result
            records.append(record)
            print(cid, result["reward"], result.get("reason", ""), flush=True)
        scores = [r["reward"] for r in results.values() if r["reward"] is not None]
        summary = dict(
            dataset="office70-frozen-v1/main",
            mode=mode,
            passed=sum(scores),
            failed=len(scores) - sum(scores),
            missing=len(ids) - len(scores),
            pass_at_1=sum(scores) / len(scores) if scores else None,
            cases=results,
        )
        if not outcome_only:
            summary["diagnostics"] = summarize(records)
            if mode == "speech":
                # Invalid calls must not enter the ASR denominator either.
                summary["input_asr"] = report_directories(
                    {
                        cid: call_dirs.get(cid) if "checks" in results[cid] else None
                        for cid in ids
                    },
                    output / "input_asr.json",
                )
        write_json(output / "summary.json", summary)
        return summary
