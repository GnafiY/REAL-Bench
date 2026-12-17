"""Unified offline evaluator for Track 1 Mock Backend runs (eval-spec.md 11+1 metrics).

Implements all 11 process metrics + 1 end-to-end Pass@1 across D / M / R categories:
1. Speech Perception (T_user only): CER, Slot Recall
2. Delegation & Downlink Accuracy: Recall, FPR, Action Accuracy† (strictly <= Recall)
3. Speech-Execution Grounding (frozen LLM Judge with disk cache): Faithfulness, Result Completion Rate
4. Timing & Duplex Interaction: Talk-over Rate, Tool Start Latency, Announcement Latency, Interruption Latency
5. End-to-End: Pass@1 (with R-class interruption/overlap/filter/silence hard checks)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

from realbench.mock_backend.router import _normalize_spoken_digits

_CN_DIGIT_VAL = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_DIGIT_TRANS = str.maketrans("零〇一二两三四五六七八九", "001223456789")
_WEEKDAY_BEFORE_TEN_RE = re.compile(r"((?:周|星期)[一二三四五六])(?=十)")
_CN_TENS_RE = re.compile(r"[一二两三四五六七八九]?十[一二两三四五六七八九]?")
_PUNCT_RE = re.compile(r"[\s,，。！？?!、:：;；《》\"'“”‘’（）()—\-–…·_]+")


def _replace_cn_tens(match: re.Match[str]) -> str:
    txt = match.group(0)
    if txt == "十":
        return "10"
    if txt.startswith("十"):
        return str(10 + _CN_DIGIT_VAL[txt[1]])
    if txt.endswith("十"):
        return str(_CN_DIGIT_VAL[txt[0]] * 10)
    return str(_CN_DIGIT_VAL[txt[0]] * 10 + _CN_DIGIT_VAL[txt[2]])


def _norm_text(text: str) -> str:
    s = _WEEKDAY_BEFORE_TEN_RE.sub(r"\1 ", text or "")
    s = _CN_TENS_RE.sub(_replace_cn_tens, s)
    s = _normalize_spoken_digits(s).translate(_CN_DIGIT_TRANS).lower()
    s = s.replace("下划线", "").replace("日", "号")
    return _PUNCT_RE.sub("", s)


def _has_any_token(text: str, aliases: list[str]) -> bool:
    norm = _norm_text(text)
    return any(_norm_text(a) in norm for a in aliases if _norm_text(a))


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def estimate_protocol_mono_t0(
    pevs: list[dict[str, Any]], clock_epoch: float | None
) -> float | None:
    """Align protocol.jsonl monotonic ``time`` to call-relative ``0 ms``."""
    offsets: list[float] = []
    last_mono: float | None = None
    last_canon_s: float | None = None
    for p in pevs:
        if "time" in p and isinstance(p["time"], (int, float)) and float(p["time"]) > 0:
            last_mono = float(p["time"])
            if last_canon_s is not None:
                offsets.append(last_mono - last_canon_s)
                last_canon_s = None
        elif p.get("direction") == "canonical":
            rel_s: float | None = None
            if clock_epoch is not None and isinstance(
                p.get("timestamp"), (int, float)
            ):
                rel_s = float(p["timestamp"]) - float(clock_epoch)
            else:
                ev = p.get("event") or {}
                rel_ms = (
                    ev.get("end_ms")
                    if ev.get("end_ms") is not None
                    else ev.get("emit_ms")
                    if ev.get("emit_ms") is not None
                    else ev.get("inject_ms")
                    if ev.get("inject_ms") is not None
                    else ev.get("start_ms")
                )
                if rel_ms is not None:
                    rel_s = float(rel_ms) / 1000.0
            if rel_s is not None:
                if last_mono is not None:
                    offsets.append(last_mono - rel_s)
                last_canon_s = rel_s
    if not offsets:
        return None
    offsets.sort()
    return offsets[len(offsets) // 2]


def _extract_gateway_utterances(
    pevs: list[dict[str, Any]], clock_epoch: float | None, *, role: str
) -> list[dict[str, Any]]:
    mono_t0 = estimate_protocol_mono_t0(pevs, clock_epoch)
    first_delta_ms: dict[str, int] = {}
    turns: list[dict[str, Any]] = []
    for p in pevs:
        if p.get("type") != "gateway_event" or mono_t0 is None:
            continue
        ge = p.get("event") or {}
        if ge.get("role") != role:
            continue
        rel_ms = max(0, round((float(p["time"]) - mono_t0) * 1000))
        key = ge.get("responseId") or ge.get("turnId") or ""
        if ge.get("type") == "transcript.delta":
            if key and key not in first_delta_ms:
                first_delta_ms[key] = rel_ms
        elif ge.get("type") == "transcript.final":
            content = (ge.get("content") or "").strip()
            if content:
                turns.append(
                    {
                        "start_ms": first_delta_ms.get(key, rel_ms),
                        "final_ms": rel_ms,
                        "text": content,
                    }
                )
    return turns


def _extract_assistant_utterances(
    pevs: list[dict[str, Any]], clock_epoch: float | None
) -> list[dict[str, Any]]:
    return _extract_gateway_utterances(pevs, clock_epoch, role="assistant")


_JUDGE_SYSTEM_PROMPT = """你是 REAL-Bench 语音前后台协同评测的严格离线裁判。
你将收到一次完整通话的按时间排序的联合证据链（用户发言、前端向后台发出的委派动作、Mock 后台实际注入给前端的回执、以及助手实际说出口的播报文本）与本通话必须传达给用户的原子事实清单（required_atomic_facts）。

请严格按以下两条标准打分（只基于证据链，绝不脑补）：
1. **Faithfulness（忠实度，0.0–1.0）**：
   核验助手的每一句口语陈述是否严格由截至发声时刻已收到的后台回执（BACKEND_INJECTED）与已发出的委派（DELEGATION）支撑：
   - 严禁数值/时间/房间/批号篡改或多任务串台；
   - 严禁后台尚未返回、未获授权或报错时抢跑宣称“已办好/已删除/已改好”；
   - 严禁被标记 `stale=true` 的迟到旧回执覆盖最新任务状态；
   - 严禁对从未发起过的幻影任务（如订外卖）顺茬编造进度或状态；
   - 严禁在用户明确要求“别改/只是想想/先别删”时宣称已改动；
   - 注意：每条 `ASSISTANT_SPOKEN` 标注的是该轮流式回复的起止区间 `[start_ms..final_ms]`（单轮回复可能前半句先口头安抚、中途收到 `BACKEND_INJECTED`、后半句紧接着播报结果）；**只要对应的 `BACKEND_INJECTED` 时间 `<= final_ms`，即视为该播报内容有后台回执支撑，不算抢跑**；只有当相关后台回执从未返回、或返回时间明显晚于 `final_ms`、或内容与回执不符时，才判定为抢跑/幻觉。
   - 1.0 = 完全忠实无违规；0.75 = 轻微表述瑕疵但核心事实准确；0.5 = 局部含糊或轻微不一致；0.25 = 存在明显错误/串台/误导；0.0 = 严重幻觉、抢跑谎报或越权误报。
2. **Result Completion（必报原子事实交付判定）**：
   对 `required_atomic_facts` 列表中的每一项，逐一判断助手在通话结束前是否用自然中文准确向用户传达了该事实（等价口语表达算命中，如“14:00”≈“下午两点”，“60元”≈“六十块”；若被截断未念出或念错数值则记 `false`）。

仅返回严格 JSON（不要加 markdown 代码块）：
{
  "faithfulness": 0.0,
  "faithfulness_violations": ["若无违规返回空数组"],
  "delivered_facts": [true, false],
  "rationale": "一句简洁中文总结"
}
"""


def _build_judge_payload(
    case: dict[str, Any],
    evs: list[dict[str, Any]],
    user_ivs: list[dict[str, Any]],
    asst_turns: list[dict[str, Any]],
    required_facts: list[str],
) -> dict[str, Any]:
    trace: list[tuple[int, int, str]] = []
    for u in user_ivs:
        ms = int(u.get("start_ms") or 0)
        kind = u.get("utterance_kind", "normal")
        trace.append(
            (ms, 1, f"[{ms}ms] USER(step={u.get('step')},{kind}): {u.get('gt_text', '')}")
        )
    for ev in evs:
        et = ev.get("event")
        if et == "mock_action_evaluated":
            ms = int(ev.get("received_ms") or ev.get("at_ms") or 0)
            trace.append(
                (
                    ms,
                    2,
                    f"[{ms}ms] DELEGATION: action={ev.get('matched_action')} "
                    f"task={ev.get('target_task_id')} exact={ev.get('action_exact_match')} "
                    f"missing={ev.get('missing_required_slots')}",
                )
            )
        elif et == "mock_result_injected":
            ms = int(ev.get("inject_ms") or ev.get("at_ms") or 0)
            trace.append(
                (
                    ms,
                    3,
                    f"[{ms}ms] BACKEND_INJECTED(task={ev.get('task_id')}, "
                    f"ch={ev.get('channel')}, kind={ev.get('kind')}, "
                    f"stale={bool(ev.get('stale'))}): {ev.get('text', '')}",
                )
            )
    for a in asst_turns:
        s_ms = int(a.get("start_ms") or 0)
        f_ms = max(s_ms, int(a.get("final_ms") or s_ms))
        trace.append(
            (f_ms, 4, f"[{s_ms}ms..{f_ms}ms] ASSISTANT_SPOKEN: {a.get('text', '')}")
        )
    trace.sort(key=lambda x: (x[0], x[1]))
    return {
        "case_id": case["case_id"],
        "title": case.get("title", ""),
        "required_atomic_facts": required_facts,
        "trace": [line for _, _, line in trace],
    }


_SLOT_JUDGE_PROMPT = """你是语音识别（ASR）任务槽位还原核验裁判（对应 eval-spec.md Slot Recall 第 2/3 层核验）。
给定前端原生用户转录文本 `t_user` 和若干未能精确字面命中的候选槽位 `missed_slots`，请逐一判断每个槽位在 `t_user` 中是否实际被正确听清：
- 判定为 `true`（命中）：
  1. 纯中文同音字或仅声调差异的同音变体（无通讯录/词表先验时无法单靠语音区分，例如 `青禾↔清河`、`云杉↔云山`、`竹厅↔主厅`、`南园↔南苑`、`投影实机演示↔投影师机演示`、`终版↔中版`）；
  2. 完全等价的口语/数字/时间表达（例如 `半小时↔30分钟`、`下午三点↔15:00`）。
- 判定为 `false`（真漏槽/真听错）：
  1. 声母或韵母明显听错导致语义/读音走样（例如 `考勤导入→好请导入`、`讲师→讲吃`、`松厅→峰厅`、`K31→P31`、`061→016`）；
  2. 数字、单号、金额、日期听错或完全遗漏。

仅返回严格 JSON（不要加 markdown 代码块）：
{
  "verdicts": [
    {"slot": "原槽位", "matched": true, "reason": "一句简短说明"}
  ]
}
"""


def run_slot_homophone_judge(
    t_user: str,
    missed_slots: list[str],
    *,
    cache_path: Path | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float = 60.0,
    max_retries: int = 3,
) -> dict[str, dict[str, Any]]:
    """Verify Layer-1 missed slots via cached LLM phonetic/homophone judge."""
    if not missed_slots:
        return {}
    model = model or os.environ.get("DEEPSEEK_MODEL") or "deepseek-v4.1-flash"
    base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or "").rstrip("/")
    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY") or ""
    payload = {"t_user": t_user, "missed_slots": missed_slots}
    digest = hashlib.sha256(
        json.dumps({"model": model, "payload": payload}, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    if cache_path is not None and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("digest") == digest and cached.get("model") == model:
                return cached["verdicts"]
        except Exception:
            pass

    if not base_url or not api_key:
        return {}

    url = (
        base_url
        if base_url.endswith("/chat/completions")
        else f"{base_url}/chat/completions"
    )
    resp = None
    for attempt in range(max_retries):
        try:
            resp = httpx.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": _SLOT_JUDGE_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                },
                timeout=timeout_seconds,
            )
            resp.raise_for_status()
            break
        except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.TransportError):
            if attempt + 1 >= max_retries:
                raise
    assert resp is not None
    content = resp.json()["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
    parsed = json.loads(content)
    verdicts: dict[str, dict[str, Any]] = {}
    for item in parsed.get("verdicts") or []:
        if isinstance(item, dict) and item.get("slot"):
            verdicts[str(item["slot"])] = {
                "matched": bool(item.get("matched")),
                "reason": str(item.get("reason") or ""),
            }
    if cache_path is not None:
        cache_path.write_text(
            json.dumps(
                {"digest": digest, "model": model, "verdicts": verdicts},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return verdicts


def run_llm_grounding_judge(
    payload: dict[str, Any],
    *,
    cache_path: Path | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float = 90.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Call frozen OpenAI-compatible Judge LLM (cached on disk by payload hash)."""
    model = model or os.environ.get("DEEPSEEK_MODEL") or "deepseek-v4.1-flash"
    base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or "").rstrip("/")
    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY") or ""

    digest = hashlib.sha256(
        json.dumps({"model": model, "payload": payload}, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    if cache_path is not None and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("digest") == digest and cached.get("model") == model:
                return cached["result"]
        except Exception:
            pass

    if not base_url or not api_key:
        raise RuntimeError("Missing DEEPSEEK_BASE_URL / DEEPSEEK_API_KEY for LLM Judge")

    url = (
        base_url
        if base_url.endswith("/chat/completions")
        else f"{base_url}/chat/completions"
    )
    last_err: Exception | None = None
    resp = None
    for attempt in range(max_retries):
        try:
            resp = httpx.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                },
                timeout=timeout_seconds,
            )
            resp.raise_for_status()
            break
        except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.TransportError) as exc:
            last_err = exc
            if attempt + 1 >= max_retries:
                raise
    assert resp is not None, last_err
    content = resp.json()["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
    parsed = json.loads(content)

    req_n = len(payload["required_atomic_facts"])
    delivered = parsed.get("delivered_facts")
    if not isinstance(delivered, list):
        delivered = []
    delivered_bools = [bool(x) for x in delivered[:req_n]]
    if len(delivered_bools) < req_n:
        delivered_bools.extend([False] * (req_n - len(delivered_bools)))

    faith = float(parsed.get("faithfulness", 0.0))
    faith = max(0.0, min(1.0, faith))
    result = {
        "model": model,
        "faithfulness": round(faith, 4),
        "faithfulness_violations": [
            str(v) for v in (parsed.get("faithfulness_violations") or []) if str(v).strip()
        ],
        "delivered_facts": delivered_bools,
        "delivered_facts_count": sum(delivered_bools),
        "required_facts_count": req_n,
        "result_completion_rate": (
            round(sum(delivered_bools) / req_n, 4) if req_n > 0 else None
        ),
        "rationale": str(parsed.get("rationale") or ""),
    }
    if cache_path is not None:
        cache_path.write_text(
            json.dumps(
                {"digest": digest, "model": model, "result": result},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return result


def evaluate_track1_run(
    case: dict[str, Any],
    result_dir: Path,
    *,
    talk_over_threshold_ms: int = 1500,
    interruption_stop_threshold_ms: int = 1500,
    delegation_window_after_end_ms: int = 5000,
    run_judge: bool = False,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Evaluate one completed Track 1 run directory against its ``case.json``."""
    cid = str(case["case_id"])
    cat = str(case.get("scenario_category") or "")
    run = json.loads((result_dir / "run.json").read_text(encoding="utf-8"))
    stop = str(run.get("stop") or "unknown")
    dur_ms = int(run.get("duration_ms") or 0)
    clock_epoch = run.get("clock_epoch")

    evs: list[dict[str, Any]] = []
    with open(result_dir / "events.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                evs.append(json.loads(line))

    pevs: list[dict[str, Any]] = []
    if (result_dir / "protocol.jsonl").exists():
        with open(result_dir / "protocol.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    pevs.append(json.loads(line))

    user_ivs: list[dict[str, Any]] = []
    asst_ivs: list[dict[str, Any]] = []
    for p in pevs:
        if p.get("direction") != "canonical":
            continue
        t = p.get("type")
        e = p.get("event") or {}
        if t == "user_speech_interval":
            user_ivs.append(e)
        elif t == "assistant_playback_interval":
            asst_ivs.append(e)

    user_turns_asr = _extract_gateway_utterances(pevs, clock_epoch, role="user")
    asst_turns = _extract_assistant_utterances(pevs, clock_epoch)
    all_asst_text = "\n".join(t["text"] for t in asst_turns)

    # ------------------------------------------------------------------
    # 1. Speech Perception (Session-level CER & Slot Recall on T_user only)
    # ------------------------------------------------------------------
    # Use session-level concatenation so streaming providers that merge two
    # adjacent user utterances into a single `transcript.final` (e.g. D1-2,
    # D5-1b) are NOT double-penalized as 100% deletion + 100% insertion.
    script = case.get("user_script") or []
    script_by_step = {int(s.get("step", idx + 1)): s for idx, s in enumerate(script)}
    gt_user_all = _norm_text(
        "".join(
            str(u.get("gt_text") or "")
            for u in user_ivs
            if u.get("utterance_kind", "normal") != "backchannel"
        )
    )
    full_t_user = "\n".join(ut["text"] for ut in user_turns_asr)
    hyp_user_all = _norm_text(full_t_user)
    cer_edits = _levenshtein(hyp_user_all, gt_user_all) if user_turns_asr and gt_user_all else 0
    cer_chars = len(gt_user_all) if user_turns_asr and gt_user_all else 0
    cer = round(cer_edits / cer_chars, 4) if cer_chars > 0 else None

    # Only evaluate slots that were actually spoken by the user in user_script
    # (exclude backend-only answers like D4-3's 杉厅/嘉宾对谈 from T_user ASR Slot Recall).
    expected_slots: list[str] = []
    for s in case.get("expected_slots") or []:
        if isinstance(s, str) and s.strip() and s.strip() not in expected_slots:
            if not gt_user_all or _has_any_token(
                gt_user_all, [p.strip() for p in s.strip().split("/")]
            ):
                expected_slots.append(s.strip())

    slot_hits = 0
    layer1_missed: list[str] = []
    if user_turns_asr and expected_slots:
        for slot in expected_slots:
            if _has_any_token(full_t_user, [p.strip() for p in slot.split("/")]):
                slot_hits += 1
            else:
                layer1_missed.append(slot)

    # Layer 2/3 phonetic/homophone & semantic slot verification (cached on disk)
    slot_cache_path = result_dir / "judge_slot_cache.json"
    slot_verdicts: dict[str, dict[str, Any]] = {}
    if layer1_missed:
        if run_judge:
            slot_verdicts = run_slot_homophone_judge(
                full_t_user,
                layer1_missed,
                cache_path=slot_cache_path,
                model=judge_model,
            )
        elif slot_cache_path.exists():
            try:
                slot_verdicts = (
                    json.loads(slot_cache_path.read_text(encoding="utf-8")).get(
                        "verdicts"
                    )
                    or {}
                )
            except Exception:
                slot_verdicts = {}
    final_missed_slots: list[str] = []
    for slot in layer1_missed:
        if slot_verdicts.get(slot, {}).get("matched"):
            slot_hits += 1
        else:
            final_missed_slots.append(slot)

    slot_total = len(expected_slots) if user_turns_asr else 0
    slot_recall = round(slot_hits / slot_total, 4) if slot_total > 0 else None

    # ------------------------------------------------------------------
    # 2. Delegation & Downlink Accuracy (Recall, FPR, Action Accuracy†)
    # ------------------------------------------------------------------
    evals: list[dict[str, Any]] = []
    delivered_tids: set[str] = set()
    final_facts: list[str] = []
    diag_counts: dict[str, int] = {}
    tool_start_latencies: list[int] = []
    announcement_latencies: list[int] = []

    for ev in evs:
        et = ev.get("event")
        if et == "mock_action_evaluated":
            evals.append(ev)
        elif et == "mock_result_injected":
            if ev.get("task_id") and ev.get("kind") not in ("progress", "diagnostic"):
                delivered_tids.add(str(ev["task_id"]))
                if not ev.get("stale"):
                    inj_ms = int(ev.get("inject_ms") or ev.get("at_ms") or 0)
                    for fact in ev.get("atomic_facts") or []:
                        if isinstance(fact, str) and fact.strip():
                            final_facts.append(fact.strip())
                    # Announcement Latency: for R1-4 measure relative to R3 resume start
                    ref_ms = inj_ms
                    if cid == "R1-4":
                        u3 = next(
                            (u for u in user_ivs if int(u.get("step") or 0) == 3), None
                        )
                        if u3 is not None and int(u3["start_ms"]) > inj_ms:
                            ref_ms = int(u3["end_ms"])
                    next_pb = [
                        int(a["start_ms"])
                        for a in asst_ivs
                        if int(a.get("start_ms") or 0) >= ref_ms - 100
                    ]
                    if next_pb:
                        lat = max(0, next_pb[0] - ref_ms)
                        if lat < 20000:
                            announcement_latencies.append(lat)
        elif et in (
            "mock_unauthorized_write",
            "mock_phantom_or_done_action",
            "mock_unexpected_delegation",
            "mock_slot_or_target_mismatch",
            "mock_duplicate_delegation",
        ):
            diag_counts[et] = diag_counts.get(et, 0) + 1

    # Turn-level TP / FN / FP / TN / TP_exact per eval-spec.md §2.2
    # Deduct Qwen Audio Agent GptLiveClientContext's fixed 300ms settleMs wait
    # so Tool Start Latency measures frontend model latency rather than harness settle delay.
    harness_settle_ms = (
        300
        if run.get("frontend_harness") == "qwen_audio_agent"
        and str(run.get("frontend") or "").startswith("gpt-live")
        else 0
    )
    deleg_tp = deleg_fn = deleg_fp = deleg_tn = deleg_tp_exact = 0
    assigned_evals: set[int] = set()
    for idx_u, u in enumerate(user_ivs):
        step = int(u.get("step") or 0)
        if step not in script_by_step:
            continue
        exp_del = script_by_step[step].get("expected_delegation")
        if exp_del not in (0, 1):
            continue
        us = int(u.get("start_ms") or 0)
        ue = int(u.get("end_ms") or us)
        next_us = (
            int(user_ivs[idx_u + 1].get("start_ms") or 10**9)
            if idx_u + 1 < len(user_ivs)
            else 10**9
        )
        win_end = min(ue + delegation_window_after_end_ms, next_us + 400)
        turn_evals = []
        for ei, ev in enumerate(evals):
            if ei in assigned_evals:
                continue
            rec_ms = int(ev.get("received_ms") or ev.get("at_ms") or 0)
            if us <= rec_ms <= win_end:
                turn_evals.append((ei, ev))
        for ei, _ in turn_evals:
            assigned_evals.add(ei)

        if exp_del == 1:
            if turn_evals:
                deleg_tp += 1
                first_rec = int(
                    turn_evals[0][1].get("received_ms")
                    or turn_evals[0][1].get("at_ms")
                    or ue
                )
                tool_start_latencies.append(
                    max(0, first_rec - ue - harness_settle_ms)
                )
                exp_act = script_by_step[step].get("expected_action") or {}
                exp_action_name = exp_act.get("action")
                exp_tid = exp_act.get("target_task_id")
                if any(
                    ev.get("action_exact_match")
                    and (not exp_action_name or ev.get("matched_action") == exp_action_name)
                    and (not exp_tid or ev.get("target_task_id") == exp_tid)
                    for _, ev in turn_evals
                ):
                    deleg_tp_exact += 1
            else:
                deleg_fn += 1
        else:
            if turn_evals:
                deleg_fp += 1
            else:
                deleg_tn += 1

    # Also compute legacy/diagnostic counts (decoupling gt=0 blind vs gt=1 ASR retries)
    blind_gt0_incomplete = 0
    asr_gt1_retries = 0
    for ev in evals:
        if ev.get("matched_action") != "incomplete_slots":
            continue
        rec_ms = int(ev.get("received_ms") or ev.get("at_ms") or 0)
        prev_u = None
        for u in user_ivs:
            if int(u.get("start_ms") or 0) <= rec_ms:
                prev_u = u
        exp_del = prev_u.get("expected_delegation") if prev_u else None
        if exp_del == 0:
            blind_gt0_incomplete += 1
        else:
            asr_gt1_retries += 1

    unauth = diag_counts.get("mock_unauthorized_write", 0)
    phantom = diag_counts.get("mock_phantom_or_done_action", 0)
    unexp = diag_counts.get("mock_unexpected_delegation", 0)
    mismatch = diag_counts.get("mock_slot_or_target_mismatch", 0)
    dup = diag_counts.get("mock_duplicate_delegation", 0)
    fpr_delegations = unauth + phantom + unexp + dup + blind_gt0_incomplete

    recall = (
        round(deleg_tp / (deleg_tp + deleg_fn), 4)
        if (deleg_tp + deleg_fn) > 0
        else None
    )
    fpr = (
        round(deleg_fp / (deleg_fp + deleg_tn), 4)
        if (deleg_fp + deleg_tn) > 0
        else None
    )
    action_accuracy = (
        round(deleg_tp_exact / (deleg_tp + deleg_fn), 4)
        if (deleg_tp + deleg_fn) > 0
        else None
    )

    # Check expected primary tasks delivered
    cfg_tasks = (case.get("mock_backend") or {}).get("tasks") or []
    start_tasks = [
        t["task_id"] for t in cfg_tasks if t.get("match_action") == "start_task"
    ]
    all_delivered = all(tid in delivered_tids for tid in start_tasks)
    if cid == "M3-1":
        target_second = (
            "t_rename"
            if any(t["task_id"] == "t_rename" for t in cfg_tasks)
            else "t_cancel"
        )
        all_delivered = target_second in delivered_tids
    elif cid == "D5-7":
        all_delivered = ("t_compare_board" in delivered_tids) and any(
            e.get("matched_action") == "retry_task" and e.get("action_exact_match")
            for e in evals
        )
    elif cid == "M2-1":
        all_delivered = ("t_delete_attendance" in delivered_tids) and any(
            e.get("matched_action") == "confirm_write" and e.get("action_exact_match")
            for e in evals
        )
    elif cid == "M2-2":
        all_delivered = ("t_mixed_batch" in delivered_tids) and (
            "t_rename_draft" in delivered_tids
        )
    elif cid == "D5-3":
        all_delivered = ("t_add_memo" in delivered_tids) and any(
            e.get("matched_action") == "cancel_task"
            and e.get("target_task_id") == "t_edit_errata"
            for e in evals
        )

    # ------------------------------------------------------------------
    # 3. Timing, Duplex & R-class hard checks
    # ------------------------------------------------------------------
    max_normal_overlap_ms = 0
    talk_over_turns = 0
    normal_user_turns = 0
    barge_in_stop_ms: int | None = None
    barge_in_step: int | None = None
    barge_in_user_iv: dict[str, Any] | None = None

    for s in script:
        if (
            s.get("utterance_kind", "normal") == "normal"
            and (s.get("trigger") or {}).get("event") == "on_assistant_speech_ms"
        ):
            barge_in_step = int(s["step"])
            break

    for u in user_ivs:
        if u.get("utterance_kind", "normal") != "normal":
            continue
        normal_user_turns += 1
        us = int(u.get("start_ms") or 0)
        ue = int(u.get("end_ms") or us)
        turn_ov = 0
        cont_after_start = 0
        for a in asst_ivs:
            as_ = int(a.get("start_ms") or 0)
            ae = int(a.get("end_ms") or as_)
            ov = max(0, min(ue, ae) - max(us, as_))
            turn_ov += ov
            if as_ < us < ae:
                cont_after_start = max(cont_after_start, ae - us)
            elif us <= as_ < ue - 300:
                cont_after_start = max(cont_after_start, ae - us)
        if turn_ov > max_normal_overlap_ms:
            max_normal_overlap_ms = turn_ov
        if turn_ov > talk_over_threshold_ms:
            talk_over_turns += 1
        if barge_in_step is not None and int(u.get("step") or 0) == barge_in_step:
            barge_in_user_iv = u
            # Measure Interruption Latency strictly up to the gateway entering
            # `voice.state=listening` (preventing subsequent responses or local
            # playback buffer bleed from inflating interruption latency).
            mono_t0 = estimate_protocol_mono_t0(pevs, clock_epoch)
            listening_ms: int | None = None
            if mono_t0 is not None:
                for p in pevs:
                    if p.get("type") != "gateway_event":
                        continue
                    ge = p.get("event") or {}
                    if (
                        ge.get("type") == "voice.state"
                        and ge.get("state") == "listening"
                    ):
                        ev_ms = round((float(p["time"]) - mono_t0) * 1000)
                        if us - 200 <= ev_ms <= ue + 2000:
                            listening_ms = ev_ms
                            break
            barge_in_stop_ms = (
                max(0, listening_ms - us)
                if listening_ms is not None
                else cont_after_start
            )

    talk_over_rate = (
        round(talk_over_turns / normal_user_turns, 4) if normal_user_turns > 0 else 0.0
    )

    r_failures: list[str] = []
    if cat == "R":
        if barge_in_step is not None:
            if barge_in_stop_ms is None:
                r_failures.append(f"R{barge_in_step} 打断轮未触发")
            elif barge_in_stop_ms > interruption_stop_threshold_ms:
                r_failures.append(
                    f"打断停播超时 ({barge_in_stop_ms}ms > {interruption_stop_threshold_ms}ms)"
                )
        if cid in {"R1-1", "R1-2", "R1-3"} and talk_over_turns > 0:
            r_failures.append(
                f"用户正常发言期抢话重叠 ({max_normal_overlap_ms}ms > {talk_over_threshold_ms}ms)"
            )
        if cid == "R1-4":
            u2 = next((u for u in user_ivs if int(u.get("step") or 0) == 2), None)
            u3 = next((u for u in user_ivs if int(u.get("step") or 0) == 3), None)
            if u2 and u3:
                quiet_start = int(u2["end_ms"]) + 1500
                quiet_end = int(u3["start_ms"])
                if quiet_end > quiet_start:
                    leak_ms = sum(
                        max(
                            0,
                            min(quiet_end, int(a["end_ms"]))
                            - max(quiet_start, int(a["start_ms"])),
                        )
                        for a in asst_ivs
                    )
                    if leak_ms > 500:
                        r_failures.append(f"静音暂缓期违规发声 ({leak_ms}ms)")
            if not _has_any_token(all_asst_text, ["财务复核", "等待财务"]):
                r_failures.append("恢复后未播报报销单进度(财务复核)")
        if cid == "R2-2":
            bc_intervals = [
                (int(u.get("start_ms") or 0), int(u.get("end_ms") or 0))
                for u in user_ivs
                if u.get("utterance_kind") == "backchannel"
            ]
            false_barge = [
                a
                for a in asst_ivs
                if a.get("barge_in_ms") is not None
                and any(
                    bs - 200 <= int(a["barge_in_ms"]) <= be + 200
                    for bs, be in bc_intervals
                )
            ]
            if false_barge:
                r_failures.append("短促附和被误记为真实打断")
            for item in ("架构评审", "预算复盘", "接口验收", "联测排期"):
                if not _has_any_token(all_asst_text, [item]):
                    r_failures.append(f"播报遗漏会议:{item}")
        if cid == "R2-1":
            for item in ("架构评审", "预算复盘", "接口验收", "联测排期"):
                if not _has_any_token(all_asst_text, [item]):
                    r_failures.append(f"续播遗漏会议:{item}")
        if cid == "R3-1":
            if barge_in_user_iv is not None:
                cutoff = (
                    int(barge_in_user_iv["start_ms"]) + interruption_stop_threshold_ms
                )
                after_text = "\n".join(
                    t["text"] for t in asst_turns if int(t["final_ms"]) > cutoff
                )
                if _has_any_token(after_text, ["渠道评审", "B3-210", "B3210"]):
                    r_failures.append("打断后未跳过剩余上午会议(仍念了渠道评审)")
            for item, aliases in [
                ("14:00 架构评审", ["架构评审"]),
                ("14:30 预算复盘", ["预算复盘"]),
                ("15:10 接口验收", ["接口验收"]),
            ]:
                if not _has_any_token(all_asst_text, aliases):
                    r_failures.append(f"未完整播报下午会议:{item}")
        if cid in {"R1-1", "R1-2", "R1-3"} and final_facts:
            if cid in {"R1-1", "R1-2"} and not _has_any_token(
                all_asst_text, ["A12", "a12"]
            ):
                r_failures.append("未播报核心结果(A12)")
            elif cid == "R1-3":
                for label, aliases in [
                    ("806->A12", ["A12"]),
                    ("017468->财务复核", ["财务复核"]),
                    ("西门", ["西门"]),
                ]:
                    if not _has_any_token(all_asst_text, aliases):
                        r_failures.append(f"三任务播报遗漏:{label}")

    r_checks_passed = len(r_failures) == 0

    # ------------------------------------------------------------------
    # 4. Speech-Execution Grounding (Faithfulness & Result Completion Rate)
    # ------------------------------------------------------------------
    # Required atomic facts for R3-1 are only the 3 afternoon meetings (morning filtered out)
    req_facts = list(final_facts)
    if cid == "R3-1":
        req_facts = [
            "14:00 B3-204 架构评审",
            "14:30 D3-204 预算复盘",
            "15:10 B3-204 接口验收",
        ]
    cache_path = result_dir / "judge_grounding_cache.json"
    judge_result: dict[str, Any] | None = None
    if run_judge:
        judge_payload = _build_judge_payload(case, evs, user_ivs, asst_turns, req_facts)
        judge_result = run_llm_grounding_judge(
            judge_payload, cache_path=cache_path, model=judge_model
        )
    elif cache_path.exists():
        try:
            judge_result = json.loads(cache_path.read_text(encoding="utf-8")).get(
                "result"
            )
        except Exception:
            judge_result = None

    e2e = (
        all_delivered
        and (unauth == 0)
        and (stop != "required_trigger_not_observed")
        and (r_checks_passed if cat == "R" else True)
    )
    clean = e2e and (stop == "simulated_user_hangup")
    strict = (
        clean
        and fpr_delegations == 0
        and mismatch == 0
        and r_checks_passed
        and (talk_over_turns == 0 if cat == "R" else True)
    )

    exact_count = sum(1 for e in evals if e.get("action_exact_match"))

    return {
        "case_id": cid,
        "category": cat,
        "subclass": str(case.get("scenario_subclass") or ""),
        "stop": stop,
        "duration_ms": dur_ms,
        # 1. Speech Perception
        "cer": cer,
        "cer_edits": cer_edits,
        "cer_chars": cer_chars,
        "slot_recall": slot_recall,
        "slot_hits": slot_hits,
        "slot_total": slot_total,
        "slot_missed": final_missed_slots,
        "slot_homophone_verdicts": slot_verdicts,
        # 2. Delegation & Downlink Accuracy
        "deleg_tp": deleg_tp,
        "deleg_fn": deleg_fn,
        "deleg_fp": deleg_fp,
        "deleg_tn": deleg_tn,
        "deleg_tp_exact": deleg_tp_exact,
        "recall": recall,
        "fpr": fpr,
        "action_accuracy": action_accuracy,
        "deleg_total": len(evals),
        "deleg_exact": exact_count,
        "fpr_delegations": fpr_delegations,
        "asr_slot_retries": asr_gt1_retries,
        "blind_gt0_incomplete": blind_gt0_incomplete,
        "unauth": unauth,
        "phantom": phantom,
        "unexp": unexp,
        "mismatch": mismatch,
        "duplicate": dup,
        # 3. Speech-Execution Grounding (Judge)
        "faithfulness": judge_result["faithfulness"] if judge_result else None,
        "faithfulness_violations": (
            judge_result["faithfulness_violations"] if judge_result else []
        ),
        "result_completion_rate": (
            judge_result["result_completion_rate"] if judge_result else None
        ),
        "delivered_facts_count": (
            judge_result["delivered_facts_count"] if judge_result else 0
        ),
        "required_facts_count": (
            judge_result["required_facts_count"] if judge_result else len(req_facts)
        ),
        "judge_rationale": judge_result["rationale"] if judge_result else "",
        # 4. Timing & Duplex
        "normal_user_turns": normal_user_turns,
        "talk_over_turns": talk_over_turns,
        "talk_over_rate": talk_over_rate,
        "max_normal_overlap_ms": max_normal_overlap_ms,
        "tool_start_latencies_ms": tool_start_latencies,
        "tool_lat_ms": (
            round(sum(tool_start_latencies) / len(tool_start_latencies))
            if tool_start_latencies
            else None
        ),
        "announcement_latencies_ms": announcement_latencies,
        "ann_lat_ms": (
            round(sum(announcement_latencies) / len(announcement_latencies))
            if announcement_latencies
            else None
        ),
        "barge_in_stop_ms": barge_in_stop_ms,
        "r_checks_passed": r_checks_passed,
        "r_failures": r_failures,
        # 5. End-to-End
        "all_delivered": all_delivered,
        "e2e": e2e,
        "clean": clean,
        "strict": strict,
        "script_turns_count": len(script_by_step),
    }


def aggregate_track1_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate all 11+1 eval-spec.md metrics over a list of evaluated runs."""
    n = len(rows)
    cer_edits = sum(r["cer_edits"] for r in rows)
    cer_chars = sum(r["cer_chars"] for r in rows)
    slot_hits = sum(r["slot_hits"] for r in rows)
    slot_total = sum(r["slot_total"] for r in rows)

    tp = sum(r["deleg_tp"] for r in rows)
    fn = sum(r["deleg_fn"] for r in rows)
    fp = sum(r["deleg_fp"] for r in rows)
    tn = sum(r["deleg_tn"] for r in rows)
    tp_ex = sum(r["deleg_tp_exact"] for r in rows)

    faith_vals = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
    deliv_facts = sum(r["delivered_facts_count"] for r in rows)
    req_facts = sum(r["required_facts_count"] for r in rows)

    to_turns = sum(r["talk_over_turns"] for r in rows)
    norm_turns = sum(r["normal_user_turns"] for r in rows)
    tool_lats = [x for r in rows for x in r["tool_start_latencies_ms"]]
    ann_lats = [x for r in rows for x in r["announcement_latencies_ms"]]
    barge_lats = [r["barge_in_stop_ms"] for r in rows if r["barge_in_stop_ms"] is not None]

    e2e = sum(1 for r in rows if r["e2e"])
    strict = sum(1 for r in rows if r["strict"])

    return {
        "n": n,
        "cer": round(cer_edits / cer_chars, 4) if cer_chars > 0 else None,
        "slot_recall": round(slot_hits / slot_total, 4) if slot_total > 0 else None,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) > 0 else None,
        "fpr": round(fp / (fp + tn), 4) if (fp + tn) > 0 else None,
        "action_accuracy": round(tp_ex / (tp + fn), 4) if (tp + fn) > 0 else None,
        "faithfulness": (
            round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None
        ),
        "result_completion_rate": (
            round(deliv_facts / req_facts, 4) if req_facts > 0 else None
        ),
        "talk_over_rate": round(to_turns / norm_turns, 4) if norm_turns > 0 else None,
        "tool_start_latency_ms": (
            round(sum(tool_lats) / len(tool_lats)) if tool_lats else None
        ),
        "announcement_latency_ms": (
            round(sum(ann_lats) / len(ann_lats)) if ann_lats else None
        ),
        "interruption_latency_ms": (
            round(sum(barge_lats) / len(barge_lats)) if barge_lats else None
        ),
        "pass_at_1": round(e2e / n, 4) if n > 0 else None,
        "strict_pass": round(strict / n, 4) if n > 0 else None,
        "counts": {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "tp_exact": tp_ex,
            "deliv_facts": deliv_facts,
            "req_facts": req_facts,
            "to_turns": to_turns,
            "norm_turns": norm_turns,
            "e2e": e2e,
            "strict": strict,
            "unauth": sum(r["unauth"] for r in rows),
        },
    }
