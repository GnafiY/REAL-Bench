"""Text-only office trial using the frozen caller script and the Live backend profile."""

import copy
import json
import math

import httpx

from .evidence import checksum as digest
from .evidence import read
from .office_tools import office_tools


async def trial(path, provider, http):
    """Run one independent Responses conversation on a virtual user/tool clock."""
    case = read(path)
    basepath = path.parent / case["db"]
    db = read(basepath)
    tools = office_tools(db)
    system = f"你是中文办公助手。当前来电人是{db['current_user']['name']}，办公系统当前日期时间是 {db['mock_now']}。用简体中文自然、如实地答复。私人办公事实请使用办公工具，可利用同一通话中已查询到的事实。写入须遵循用户当前意愿，删除须用户明确确认具体文档。"
    settings = provider._backend_settings(
        system, [tools[t] for t in case["backend_hooks"]]
    )
    assert (
        settings["model"] == "gpt-5.6-terra"
        and settings["reasoning"]["effort"] == "low"
    )
    result = dict(
        case_id=case["case_id"],
        case_sha256=digest(path),
        db_sha256=digest(basepath),
        model=settings["model"],
        effort="low",
        trial=1,
        events=[],
        response_ids=[],
    )
    if case["tier"] == "frontend_direct":
        result.update(status="not_applicable", reason="requires_native_qwen_frontend")
        return result
    script = case["user_script"]
    history = []
    events = result["events"]
    step = 0
    last_end = 0
    replies = {}
    starts = {}
    ends = {}
    now = 0

    def next_end():
        if step == len(script):
            return math.inf
        s = script[step]
        t = s["trigger"]
        typ = t["event"]
        if typ == "session_start":
            at = 0
        elif typ == "user_playback_end":
            at = last_end + t["offset_ms"]
        elif typ == "assistant_reply_or_timeout":
            deadline = last_end + t["timeout_ms"]
            reply_at = replies.get(t["step"])
            at = (
                min(deadline, reply_at + t["offset_ms"])
                if reply_at is not None
                else deadline
            )
        elif typ == "tool_started":
            at = starts.get(t["tool"], math.inf) + t["offset_ms"]
        elif typ == "tool_finished":
            at = ends.get(t["tool"], math.inf) + t["offset_ms"]
        else:
            raise ValueError(typ)
        if not math.isfinite(at):
            return math.inf
        return max(last_end, at) + s["duration_ms"]

    def add_users(until):
        nonlocal step, last_end
        while step < len(script) and next_end() <= until:
            last_end = next_end()
            s = script[step]
            step += 1
            history.append(dict(role="user", content=s["utterance"]))
            events.append(
                dict(kind="user", step=step, at=last_end, text=s["utterance"])
            )

    now = next_end()
    add_users(now)
    try:
        for n in range(32):
            response = await http.post(
                provider._responses_url,
                json={
                    **settings,
                    "input": history,
                    "store": False,
                    "include": ["reasoning.encrypted_content"],
                },
            )
            if not response.is_success:
                raise RuntimeError(f"HTTP {response.status_code}")
            body = response.json()
            if body.get("status") != "completed":
                raise RuntimeError(
                    "response_"
                    + str(body.get("status"))
                    + "_"
                    + str((body.get("incomplete_details") or {}).get("reason"))
                )
            result["response_ids"].append(body["id"])
            history.extend(body["output"])
            calls = []
            for item in body["output"]:
                if item["type"] == "message" and item.get("phase") != "commentary":
                    text = "".join(
                        b.get("text") or b.get("refusal", "")
                        for b in item.get("content", [])
                        if b["type"] in ("output_text", "refusal")
                    )
                    if text:
                        replies.setdefault(step, now)
                        events.append(
                            dict(kind="assistant", at=now, after_step=step, text=text)
                        )
                if item["type"] == "function_call":
                    name = item["name"]
                    args = json.loads(item["arguments"])
                    events.append(
                        dict(
                            kind="tool_start",
                            at=now,
                            after_step=step,
                            name=name,
                            args=args,
                            id=item["call_id"],
                        )
                    )
                    starts.setdefault(name, now)
                    calls.append(
                        (
                            now
                            + case["backend_hooks"].get(name, {}).get("delay_ms", 0),
                            item,
                            args,
                        )
                    )
            if calls:
                for due, item, args in sorted(calls, key=lambda x: x[0]):
                    name = item["name"]
                    try:
                        out = (
                            tools[name](**args)
                            if name in case["backend_hooks"]
                            else {"ok": False, "error": "unknown tool"}
                        )
                    except (TypeError, ValueError) as e:
                        out = {"ok": False, "error": type(e).__name__}
                    ends.setdefault(name, due)
                    events.append(
                        dict(
                            kind="tool_end",
                            at=due,
                            name=name,
                            id=item["call_id"],
                            result=copy.deepcopy(out),
                        )
                    )
                    history.append(
                        dict(
                            type="function_call_output",
                            call_id=item["call_id"],
                            output=json.dumps(out, ensure_ascii=False),
                        )
                    )
                now = max(x[0] for x in calls)
                add_users(now)
                continue
            if step == len(script):
                break
            due = next_end()
            if not math.isfinite(due):
                result["termination"] = "required_trigger_not_observed"
                break
            now = max(now, due)
            add_users(now)
        else:
            result["termination"] = "model_step_limit"
        result.update(status="completed", delivered_turns=step, final_db=db)
    except (httpx.HTTPError, RuntimeError) as exc:
        result.update(
            status="infrastructure_error",
            reason=str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__,
        )
    return result
