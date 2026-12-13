"""Text-only office trial using the frozen caller script and a virtual tool clock."""

import copy
import json
import math

import httpx

from .evidence import checksum as digest
from .evidence import read
from .office_tools import office_tools


def chat_output(body):
    """Keep Chat tool history intact and normalize observations for the trial."""
    choice = body["choices"][0]
    message = choice["message"]
    text = message.get("content") or message.get("refusal")
    calls = message.get("tool_calls") or []
    history_item = {"role": "assistant", "content": text}
    output = []
    if text:
        output.append(
            {"type": "message", "content": [{"type": "output_text", "text": text}]}
        )
    if calls:
        history_item["tool_calls"] = calls
        output.extend(
            dict(type="function_call", call_id=call["id"], **call["function"])
            for call in calls
        )
    return history_item, output


async def trial(path, provider, http, *, chat=False):
    """Run one independent text conversation on the user/tool clock."""
    case = read(path)
    basepath = path.parent / case["db"]
    db = read(basepath)
    tools = office_tools(db)
    system = f"你是中文办公助手。当前来电人是{db['current_user']['name']}，办公系统当前日期时间是 {db['mock_now']}。用简体中文自然、如实地答复。私人办公事实请使用办公工具，可利用同一通话中已查询到的事实。写入须遵循用户当前意愿，删除须用户明确确认具体文档。"
    exposed = [tools[name] for name in case["backend_hooks"]]
    if chat:
        settings = dict(model=provider.model, **provider.args["extra_body"])
        if exposed:
            settings["tools"] = [tool.openai_schema for tool in exposed]
        url = provider.base_url.rstrip("/") + "/chat/completions"
        history = [dict(role="system", content=system)]
        effort = settings["reasoning_effort"]
    else:
        settings = provider._backend_settings(system, exposed)
        effort = settings["reasoning"]["effort"]
        assert settings["model"] == "gpt-5.6-terra" and effort == "low"
        url = provider._responses_url
        history = []
    result = dict(
        case_id=case["case_id"],
        case_sha256=digest(path),
        db_sha256=digest(basepath),
        model=settings["model"],
        effort=effort,
        trial=1,
        events=[],
        response_ids=[],
    )
    if case["tier"] == "frontend_direct":
        result.update(status="not_applicable", reason="requires_native_qwen_frontend")
        return result
    script = case["user_script"]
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
        for _ in range(180 if chat else 32):
            payload = (
                {**settings, "messages": history}
                if chat
                else {
                    **settings,
                    "input": history,
                    "store": False,
                    "include": ["reasoning.encrypted_content"],
                }
            )
            response = await http.post(url, json=payload)
            if not response.is_success:
                raise RuntimeError(f"HTTP {response.status_code}")
            body = response.json()
            if chat:
                message, output = chat_output(body)
                history.append(message)
            elif body.get("status") != "completed":
                raise RuntimeError(
                    "response_"
                    + str(body.get("status"))
                    + "_"
                    + str((body.get("incomplete_details") or {}).get("reason"))
                )
            else:
                output = body["output"]
                history.extend(output)
            result["response_ids"].append(body["id"])
            calls = []
            for item in output:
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
                    try:
                        args = json.loads(item["arguments"])
                    except (TypeError, ValueError):
                        args = item["arguments"]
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
                            if name in case["backend_hooks"] and isinstance(args, dict)
                            else {
                                "ok": False,
                                "error": "unknown tool or invalid arguments",
                            }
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
                    tool_text = json.dumps(out, ensure_ascii=False)
                    history.append(
                        dict(
                            role="tool", tool_call_id=item["call_id"], content=tool_text
                        )
                        if chat
                        else dict(
                            type="function_call_output",
                            call_id=item["call_id"],
                            output=tool_text,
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
    except (
        httpx.HTTPError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        result.update(
            status="infrastructure_error",
            reason=str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__,
        )
    return result
