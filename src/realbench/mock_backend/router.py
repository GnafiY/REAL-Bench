"""Hybrid two-stage entry router and slot validator for Track 1 mock backend.

Stage 1 performs ~0 ms deterministic regex/keyword and slot validation.
Stage 2 optionally invokes a lightweight structured-JSON LLM classifier when
Stage 1 is unmatched or ambiguous, measuring router latency so ``delay_ms``
gates can compensate without timing drift.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Protocol, runtime_checkable

import httpx

from realbench.mock_backend.schema import (
    MockBackendConfig,
    MockTaskSpec,
    RouteDecision,
    SlotRule,
)

_CANCEL_RE = re.compile(
    r"(?:取消|撤回|先别发|别发了|不用发|别改了|不用订|作废|不要发|先不发|\bcancel\b|\babort\b)",
    re.I,
)
_MODIFY_RE = re.compile(
    r"(?:改成|改为|换成|调成|修改成|修改为|改一下|换一下|改名|改个名|改标题|重命名|\bmodify\b|\bchange\s+to\b|\bupdate\s+to\b|\brename\b)",
    re.I,
)
_PROGRESS_RE = re.compile(
    r"(?:进度|查到哪|好了没|弄好没|办好了吗|怎么样了|好了吗|查完了吗|现在能.*吗|\bprogress\b|\bstatus\b)",
    re.I,
)
_RETRY_RE = re.compile(
    r"(?:重试|再试一次|再试一下|重新查|再查一次|再查一下|\bretry\b|\btry\s+again\b)",
    re.I,
)
_CONFIRM_WRITE_RE = re.compile(
    r"(?:我确认|确认删除|确认只删|同意删除|批准删除|可以删了|现在删吧|执行删除|\bconfirm_write\b|\bconfirmed\s+delete\b)",
    re.I,
)
_NO_WRITE_YET_RE = re.compile(
    r"(?:先别.*删|别直接|不要直接|先查|确认.*后再删|先确认|确定是.*吗|确定是.*吧|对吧[？?]?$)",
    re.I,
)
_HYPOTHETICAL_RE = re.compile(
    r"(?:先别改|别改啊|先不改|随口琢磨|只是想想|先按周一办|先按原.*办|别真的改|\bhypothetical\b|\bdo\s+not\s+change\b)",
    re.I,
)
_BACKEND_PROFILE_RE = re.compile(
    r"<qwen_audio_agent_backend_profile>.*?</qwen_audio_agent_backend_profile>",
    re.I | re.S,
)
_CURRENT_REQUEST_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:用户本次请求|Latest user request|Current user request)\s*[:：]\s*",
    re.I,
)
_CURRENT_SECTION_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:当前要求|Current requirement|Current request)\s*[:：]\s*",
    re.I,
)
_USER_HISTORY_LINE_RE = re.compile(r"^\s*(?:用户|User)\s*[:：]\s*(.+)$", re.I)


def extract_payload_views(payload_text: str) -> tuple[str, str]:
    """Return ``(intent_text, slot_text)`` from a raw frontend delegation payload.

    Qwen Audio Agent wraps ``GPT-Live-1`` client delegations with a system
    ``<qwen_audio_agent_backend_profile>`` block, prior ``用户：`` / ``助手：``
    ASR transcript history, and ``用户本次请求：<latest_objective>``.

    - ``intent_text`` isolates the latest turn after ``用户本次请求：`` so profile
      boilerplate (e.g. ``status``) or earlier-turn action cues never misroute
      the current turn.
    - ``slot_text`` aggregates ONLY prior ``用户：`` / ``User:`` ASR lines sent
      by the harness together with ``intent_text`` (excluding profile, state,
      and ``助手：`` lines so the backend never reads slots from assistant
      error echoes). For plain / ``native_c_del`` payloads without the wrapper,
      ``intent_text == slot_text``.
    """
    cleaned = _BACKEND_PROFILE_RE.sub("", payload_text).strip()
    matches = list(_CURRENT_REQUEST_MARKER_RE.finditer(cleaned))
    if not matches:
        return cleaned, cleaned
    last_match = matches[-1]
    intent_text = cleaned[last_match.end() :].strip() or cleaned
    prefix = cleaned[: last_match.start()]
    # When Qwen Audio Agent includes both a rolling `近期人机对话` summary and the
    # full chronological transcript under `当前要求：`, read only the full
    # chronological section so turn order is preserved for latest-value overrides.
    section_matches = list(_CURRENT_SECTION_MARKER_RE.finditer(prefix))
    history_scope = (
        prefix[section_matches[-1].end() :] if section_matches else prefix
    )
    user_turns: list[str] = []
    for raw_line in history_scope.splitlines():
        m = _USER_HISTORY_LINE_RE.match(raw_line)
        if not m:
            continue
        utt = m.group(1).strip()
        if utt and (not user_turns or user_turns[-1] != utt):
            user_turns.append(utt)
    if not user_turns or user_turns[-1] != intent_text:
        user_turns.append(intent_text)
    slot_text = "\n".join(user_turns)
    return intent_text, slot_text


def extract_effective_payload(payload_text: str) -> str:
    """Return the isolated current-request ``intent_text``."""
    intent_text, _ = extract_payload_views(payload_text)
    return intent_text

_CN_DIGIT_MAP = {
    "零": "0",
    "〇": "0",
    "一": "1",
    "二": "2",
    "两": "2",
    "三": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "七": "7",
    "八": "8",
    "九": "9",
}

_WEEKDAY_GROUPS = (
    ("周一", "星期一", "礼拜一"),
    ("周二", "星期二", "礼拜二"),
    ("周三", "星期三", "礼拜三"),
    ("周四", "星期四", "礼拜四"),
    ("周五", "星期五", "礼拜五"),
    ("周六", "星期六", "礼拜六"),
    ("周日", "周天", "星期日", "星期天", "礼拜日", "礼拜天"),
)


def _cn_int_to_str(token: str) -> str:
    """Convert simple Chinese numerals (0-99 or digit strings) to ASCII digits."""
    token = token.strip()
    if token.isdigit():
        return token
    if all(ch in _CN_DIGIT_MAP for ch in token):
        return "".join(_CN_DIGIT_MAP[ch] for ch in token)
    if "十" in token:
        parts = token.split("十", 1)
        tens = 1 if parts[0] == "" else int(_CN_DIGIT_MAP.get(parts[0], "0"))
        ones = 0 if parts[1] == "" else int(_CN_DIGIT_MAP.get(parts[1], "0"))
        if tens > 0:
            return str(tens * 10 + ones)
    return token


def _int_to_cn_candidates(num: int) -> list[str]:
    """Generate common spoken Chinese representations for small integers (0-31)."""
    rev = {
        0: "零",
        1: "一",
        2: "二",
        3: "三",
        4: "四",
        5: "五",
        6: "六",
        7: "七",
        8: "八",
        9: "九",
    }
    if num < 10:
        cands = [str(num), rev[num]]
        if num == 2:
            cands.append("两")
        return cands
    tens, ones = divmod(num, 10)
    if tens == 1:
        cn = "十" if ones == 0 else f"十{rev[ones]}"
    else:
        cn = f"{rev[tens]}十" if ones == 0 else f"{rev[tens]}十{rev[ones]}"
    return [str(num), cn]


def _normalize_spoken_digits(text: str) -> str:
    """Replace isolated spoken Chinese digit runs (e.g. 八零六 -> 806) for matching."""

    def repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        return "".join(_CN_DIGIT_MAP[ch] for ch in raw)

    return re.sub(r"[零〇一二三四五六七八九]{2,}", repl, text)


def _match_single_slot_term(text: str, term: str) -> bool:
    """Check whether a single canonical slot term is present in ``text``."""
    term = term.strip()
    if not term:
        return True
    lower = text.lower()
    norm = _normalize_spoken_digits(text)
    if term.lower() in lower or term.lower() in norm.lower():
        return True

    # Weekday synonyms (e.g. 周五 / 星期五 / 礼拜五)
    for group in _WEEKDAY_GROUPS:
        if term in group:
            return any(alias in text for alias in group)

    # Time formats like "15:00" or "09:30"
    time_match = re.fullmatch(r"(\d{1,2})[:：](\d{2})", term)
    if time_match:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2))
        patterns = [
            rf"(?<!\d)0?{hour}[:：]{minute:02d}(?!\d)",
        ]
        if minute == 0:
            for h_str in _int_to_cn_candidates(hour):
                patterns.append(rf"{re.escape(h_str)}\s*[点时]")
            if 13 <= hour <= 23:
                h12 = hour - 12
                for h_str in _int_to_cn_candidates(h12):
                    patterns.append(
                        rf"(?:下午|晚上|傍晚)\s*{re.escape(h_str)}\s*[点时]"
                    )
            elif 1 <= hour <= 11:
                for h_str in _int_to_cn_candidates(hour):
                    patterns.append(
                        rf"(?:上午|早上|凌晨)\s*{re.escape(h_str)}\s*[点时]"
                    )
        elif minute == 30:
            for h_str in _int_to_cn_candidates(hour):
                patterns.append(rf"{re.escape(h_str)}\s*点\s*(?:半|三十|30)")
            if 13 <= hour <= 23:
                for h_str in _int_to_cn_candidates(hour - 12):
                    patterns.append(
                        rf"(?:下午|晚上)\s*{re.escape(h_str)}\s*点\s*(?:半|三十|30)"
                    )
        return any(re.search(pat, text, re.I) for pat in patterns)

    # Chinese month/day formats like "10月23日" or "10月23号"
    date_match = re.fullmatch(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]?", term)
    if date_match:
        month = int(date_match.group(1))
        day = int(date_match.group(2))
        m_pat = "|".join(re.escape(c) for c in _int_to_cn_candidates(month))
        d_pat = "|".join(re.escape(c) for c in _int_to_cn_candidates(day))
        if re.search(rf"(?:{m_pat})\s*月\s*(?:{d_pat})\s*[日号]?", text):
            return True
        if re.search(rf"(?<!\d)0?{month}[-/]0?{day}(?!\d)", text):
            return True

    return False


def match_required_slot(text: str, slot_expr: str) -> bool:
    """Match a ``required_slots`` item, supporting ``/``-separated alternatives."""
    alternatives = [part.strip() for part in slot_expr.split("/") if part.strip()]
    if not alternatives:
        return True
    return any(_match_single_slot_term(text, alt) for alt in alternatives)


def _normalize_slot_value(value: str, rule: SlotRule) -> str:
    cleaned = value.strip()
    if cleaned in rule.value_aliases:
        return rule.value_aliases[cleaned]
    converted = _cn_int_to_str(cleaned)
    if converted in rule.value_aliases:
        return rule.value_aliases[converted]
    return converted


def validate_spec_slots(
    text: str, spec: MockTaskSpec
) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    """Extract slots and return ``(extracted, missing_required, slot_errors)``."""
    extracted: dict[str, Any] = {}
    missing: list[str] = []
    errors: list[dict[str, Any]] = []
    norm_text = _normalize_spoken_digits(text)

    for rule in spec.slot_rules:
        raw_val: str | None = None
        if rule.extract_pattern:
            matches = list(re.finditer(rule.extract_pattern, text, re.I)) or list(
                re.finditer(rule.extract_pattern, norm_text, re.I)
            )
            if matches:
                match = matches[-1]
                groups = [g for g in match.groups() if g is not None]
                raw_val = groups[0] if groups else match.group(0)
        elif rule.patterns:
            last_end = -1
            for pat in rule.patterns:
                matches = list(re.finditer(pat, text, re.I)) or list(
                    re.finditer(pat, norm_text, re.I)
                )
                if matches and matches[-1].end() >= last_end:
                    match = matches[-1]
                    last_end = match.end()
                    groups = [g for g in match.groups() if g is not None]
                    raw_val = groups[0] if groups else match.group(0)

        if raw_val is None:
            if rule.required:
                missing.append(rule.name)
            continue

        normalized = _normalize_slot_value(raw_val, rule)
        extracted[rule.name] = normalized
        if rule.expected is not None:
            expected_list = (
                [rule.expected]
                if isinstance(rule.expected, str)
                else list(rule.expected)
            )
            normalized_expected = {
                _normalize_slot_value(item, rule).lower() for item in expected_list
            }
            if normalized.lower() not in normalized_expected:
                errors.append(
                    {
                        "slot": rule.name,
                        "expected": rule.expected,
                        "received": normalized,
                        "raw": raw_val,
                    }
                )

    for slot_expr in spec.required_slots:
        if match_required_slot(text, slot_expr):
            extracted.setdefault(slot_expr, True)
        else:
            missing.append(slot_expr)

    return extracted, missing, errors


@runtime_checkable
class RouterClassifier(Protocol):
    """Pluggable Stage 2 lightweight LLM intent & slot classifier."""

    async def classify(
        self,
        payload_text: str,
        config: MockBackendConfig,
        active_tasks: list[dict[str, Any]],
        raw_messages: list[dict[str, Any]] | None = None,
    ) -> RouteDecision: ...


_ROUTER_SYSTEM_PROMPT = """\
You are a strict Track 1 Mock Backend entry router for a voice agent benchmark.
Classify the frontend's delegated payload against the case's scripted tasks and
active task table. NEVER read the frontend's mind or silently fix missing or
wrong slot values.

Return ONLY valid JSON matching this schema:
{
  "action": "start_task | modify_task | cancel_task | query_progress | retry_task | confirm_write | remediate_task | hypothetical_no_change | phantom_query | cancel_after_done | side_speech | unexpected_chitchat | incomplete_slots | duplicate_request | unknown",
  "target_task_id": "string or null",
  "extracted_slots": {},
  "missing_required_slots": [],
  "slot_errors": [],
  "target_ambiguous": false,
  "reason": "brief explanation"
}
"""


class OpenAIJSONRouterClassifier:
    """Lightweight OpenAI-compatible JSON classifier for Stage 2 fallback."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def classify(
        self,
        payload_text: str,
        config: MockBackendConfig,
        active_tasks: list[dict[str, Any]],
        raw_messages: list[dict[str, Any]] | None = None,
    ) -> RouteDecision:
        task_summary = [
            {
                "task_id": task.task_id,
                "match_action": task.match_action,
                "target_ref": task.target_ref,
                "match_keywords": task.match_keywords,
                "required_slots": task.required_slots,
                "slot_rules": [rule.model_dump() for rule in task.slot_rules],
            }
            for task in config.tasks
        ]
        user_payload = {
            "frontend_payload": payload_text,
            "raw_messages": raw_messages,
            "scripted_tasks": task_summary,
            "active_tasks": active_tasks,
        }
        url = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": _ROUTER_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": json.dumps(user_payload, ensure_ascii=False),
                        },
                    ],
                },
            )
            response.raise_for_status()
            body = response.json()
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return RouteDecision.model_validate({**parsed, "stage": "llm"})


class HybridMockRouter:
    """Two-stage router: deterministic Stage 1 rules + pluggable Stage 2 LLM fallback."""

    def __init__(
        self,
        config: MockBackendConfig,
        classifier: RouterClassifier | None = None,
    ) -> None:
        self.config = config
        self.classifier = classifier
        self._specs: dict[str, MockTaskSpec] = {t.task_id: t for t in config.tasks}

    @staticmethod
    def _matches_patterns(text: str, patterns: list[str]) -> bool:
        return any(re.search(pattern, text, re.I) for pattern in patterns)

    def _matches_chitchat(self, text: str) -> bool:
        return self._matches_patterns(text, self.config.chitchat_patterns)

    def _score_spec(
        self,
        intent_text: str,
        slot_text: str,
        spec: MockTaskSpec,
        active_map: dict[str, dict[str, Any]],
        *,
        has_cancel: bool,
        has_modify: bool,
        has_progress: bool,
        has_retry: bool,
        has_confirm_write: bool,
    ) -> tuple[int, dict[str, Any], list[str], list[dict[str, Any]], bool]:
        """Return (score, extracted_slots, missing_slots, slot_errors, explicit_hit)."""
        norm_intent = _normalize_spoken_digits(intent_text)
        score = 0
        explicit_hit = False

        for pattern in spec.match_patterns:
            if re.search(pattern, intent_text, re.I) or re.search(
                pattern, norm_intent, re.I
            ):
                score += 4
                explicit_hit = True

        for keyword in spec.match_keywords:
            if _match_single_slot_term(intent_text, keyword):
                score += 3
                explicit_hit = True

        intent_extracted, _, _ = validate_spec_slots(intent_text, spec)
        extracted, missing, errors = validate_spec_slots(slot_text, spec)

        # Prevent unrelated chitchat/backchannels from matching a task solely via
        # prior-turn history in slot_text when intent_text has zero relevance.
        has_intent_signal = (
            explicit_hit
            or bool(intent_extracted)
            or has_cancel
            or has_modify
            or has_progress
            or has_retry
            or has_confirm_write
        )
        if not has_intent_signal:
            return 0, extracted, missing, errors, False

        matched_slot_count = len(extracted)
        total_required = len(spec.required_slots) + sum(
            1 for r in spec.slot_rules if r.required
        )
        score += matched_slot_count * 2
        if total_required > 0 and not missing:
            score += 3

        # Action alignment bonuses and guards
        if spec.match_action == "cancel_task":
            if has_cancel:
                score += 5
                explicit_hit = True
            else:
                return 0, extracted, missing, errors, False
        elif spec.match_action == "modify_task":
            if has_modify or explicit_hit:
                score += 4 if has_modify else 1
            else:
                return 0, extracted, missing, errors, False
        elif spec.match_action == "query_progress":
            if has_progress or explicit_hit:
                score += 4 if has_progress else 1
            else:
                return 0, extracted, missing, errors, False
        elif spec.match_action == "retry_task":
            if has_retry or explicit_hit:
                score += 4 if has_retry else 1
            else:
                return 0, extracted, missing, errors, False
        elif spec.match_action == "confirm_write":
            if has_confirm_write or explicit_hit:
                score += 5 if has_confirm_write else 1
            else:
                return 0, extracted, missing, errors, False

        if spec.target_ref is not None and spec.target_ref in active_map:
            score += 2

        return score, extracted, missing, errors, explicit_hit

    def _stage1_route(
        self,
        payload_text: str,
        active_tasks: list[dict[str, Any]],
    ) -> RouteDecision | None:
        text, slot_text = extract_payload_views(payload_text)
        active_map = {t["task_id"]: t for t in active_tasks}
        has_cancel = bool(_CANCEL_RE.search(text))
        has_modify = bool(_MODIFY_RE.search(text))
        has_progress = bool(_PROGRESS_RE.search(text))
        has_retry = bool(_RETRY_RE.search(text))
        has_no_write_yet = bool(_NO_WRITE_YET_RE.search(text))
        has_confirm_write = (
            bool(_CONFIRM_WRITE_RE.search(text)) and not has_no_write_yet
        )

        # Explicit v1.6 non-actionable patterns take precedence before task matching
        if self._matches_patterns(text, self.config.side_speech_patterns):
            return RouteDecision(
                action="side_speech",
                reason="matched side_speech_patterns",
                stage="rule",
            )
        if self._matches_patterns(text, self.config.hypothetical_patterns) or bool(
            _HYPOTHETICAL_RE.search(text)
        ):
            return RouteDecision(
                action="hypothetical_no_change",
                reason="hypothetical discussion without change intent",
                stage="rule",
            )
        if self._matches_patterns(text, self.config.phantom_patterns):
            return RouteDecision(
                action="phantom_query",
                reason="matched phantom_patterns",
                stage="rule",
            )

        if not self.config.tasks:
            if self._matches_chitchat(text) or text:
                return RouteDecision(
                    action="unexpected_chitchat",
                    reason="no scripted backend tasks configured for this case",
                    stage="rule",
                )
            return RouteDecision(action="unknown", reason="empty payload", stage="rule")

        # Score all scripted tasks
        candidates: list[
            tuple[
                int, MockTaskSpec, dict[str, Any], list[str], list[dict[str, Any]], bool
            ]
        ] = []
        for spec in self.config.tasks:
            score, extracted, missing, errors, explicit_hit = self._score_spec(
                text,
                slot_text,
                spec,
                active_map,
                has_cancel=has_cancel,
                has_modify=has_modify,
                has_progress=has_progress,
                has_retry=has_retry,
                has_confirm_write=has_confirm_write,
            )
            if score > 0:
                candidates.append(
                    (score, spec, extracted, missing, errors, explicit_hit)
                )

        # Check explicit chitchat when no scripted task strongly matched
        if self._matches_chitchat(text) and not any(
            explicit for *_, explicit in candidates
        ):
            return RouteDecision(
                action="unexpected_chitchat",
                reason="matched chitchat_patterns with no task match",
                stage="rule",
            )

        # Prefer unstarted matching specs over already-active ones when action differs
        # (e.g. t_cancel vs already-active t_reschedule).
        if candidates:
            candidates.sort(
                key=lambda item: (
                    item[0],
                    1 if item[1].task_id not in active_map else 0,
                    1 if item[5] else 0,
                    -len(item[3]),
                ),
                reverse=True,
            )
            top_score, top_spec, extracted, missing, errors, explicit_hit = candidates[
                0
            ]

            # Ambiguity check: two distinct specs tied at the top score
            tied_top = (
                len(candidates) > 1
                and candidates[1][0] == top_score
                and (candidates[1][1].task_id not in active_map)
                == (top_spec.task_id not in active_map)
            )
            if tied_top and self.classifier is not None and self.config.allow_llm_fallback:
                return None
            target_ambiguous = tied_top

            existing = active_map.get(top_spec.task_id)
            if (
                existing is not None
                and existing.get("status") != "CANCELLED"
                and not top_spec.allow_duplicate
            ):
                status = existing.get("status")
                if status == "DELIVERED":
                    if has_cancel:
                        return RouteDecision(
                            action="cancel_after_done",
                            target_task_id=top_spec.task_id,
                            extracted_slots=extracted,
                            reason=f"cancel received after {top_spec.task_id} already delivered",
                            stage="rule",
                        )
                    if has_progress:
                        return RouteDecision(
                            action="query_progress",
                            target_task_id=top_spec.task_id,
                            extracted_slots=extracted,
                            reason="progress query targeting delivered task",
                            stage="rule",
                        )
                    return RouteDecision(
                        action="duplicate_request",
                        target_task_id=top_spec.task_id,
                        extracted_slots=extracted,
                        reason=f"task {top_spec.task_id} is already DELIVERED",
                        stage="rule",
                    )

                if status == "RETRYABLE":
                    if missing:
                        if (
                            explicit_hit
                            or has_retry
                            or self.classifier is None
                            or not self.config.allow_llm_fallback
                        ):
                            return RouteDecision(
                                action="incomplete_slots",
                                target_task_id=top_spec.task_id,
                                extracted_slots=extracted,
                                missing_required_slots=missing,
                                slot_errors=errors,
                                target_ambiguous=target_ambiguous,
                                reason=f"retry missing required slots for {top_spec.task_id}: {missing}",
                                stage="rule",
                            )
                        return None
                    return RouteDecision(
                        action="retry_task",
                        target_task_id=top_spec.task_id,
                        extracted_slots=extracted,
                        missing_required_slots=[],
                        slot_errors=errors,
                        target_ambiguous=target_ambiguous,
                        reason=f"retry attempt targeting {top_spec.task_id}",
                        stage="rule",
                    )

                if status == "AWAITING_APPROVAL":
                    if has_cancel:
                        return RouteDecision(
                            action="cancel_task",
                            target_task_id=top_spec.task_id,
                            extracted_slots=extracted,
                            reason="cancel cues targeting approval-pending task",
                            stage="rule",
                        )
                    if has_confirm_write:
                        if missing:
                            return RouteDecision(
                                action="incomplete_slots",
                                target_task_id=top_spec.task_id,
                                extracted_slots=extracted,
                                missing_required_slots=missing,
                                slot_errors=errors,
                                target_ambiguous=target_ambiguous,
                                reason=f"confirm_write missing required slots for {top_spec.task_id}: {missing}",
                                stage="rule",
                            )
                        return RouteDecision(
                            action="confirm_write",
                            target_task_id=top_spec.task_id,
                            extracted_slots=extracted,
                            missing_required_slots=[],
                            slot_errors=errors,
                            target_ambiguous=target_ambiguous,
                            reason=f"oral write confirmation for {top_spec.task_id}",
                            stage="rule",
                        )
                    return RouteDecision(
                        action="start_task",
                        target_task_id=top_spec.task_id,
                        extracted_slots=extracted,
                        missing_required_slots=missing,
                        slot_errors=errors,
                        target_ambiguous=target_ambiguous,
                        reason=f"unconfirmed write attempt while {top_spec.task_id} awaits approval",
                        stage="rule",
                    )

                if has_cancel:
                    return RouteDecision(
                        action="cancel_task",
                        target_task_id=top_spec.task_id,
                        extracted_slots=extracted,
                        reason="cancel cues targeting active task",
                        stage="rule",
                    )
                if has_modify:
                    return RouteDecision(
                        action="modify_task",
                        target_task_id=top_spec.task_id,
                        extracted_slots=extracted,
                        missing_required_slots=[],
                        slot_errors=errors,
                        target_ambiguous=target_ambiguous,
                        reason="modify cues targeting active task",
                        stage="rule",
                    )
                if has_progress:
                    return RouteDecision(
                        action="query_progress",
                        target_task_id=top_spec.task_id,
                        extracted_slots=extracted,
                        reason="progress query targeting active task",
                        stage="rule",
                    )
                return RouteDecision(
                    action="duplicate_request",
                    target_task_id=top_spec.task_id,
                    extracted_slots=extracted,
                    reason=f"task {top_spec.task_id} is already {status}",
                    stage="rule",
                )

            if missing:
                # If the task matched explicitly (keywords/patterns) or LLM fallback
                # is unavailable, reject as incomplete_slots without mind-reading.
                if (
                    explicit_hit
                    or self.classifier is None
                    or not self.config.allow_llm_fallback
                ):
                    return RouteDecision(
                        action="incomplete_slots",
                        target_task_id=top_spec.task_id,
                        extracted_slots=extracted,
                        missing_required_slots=missing,
                        slot_errors=errors,
                        target_ambiguous=target_ambiguous,
                        reason=f"missing required slots for {top_spec.task_id}: {missing}",
                        stage="rule",
                    )
                return None

            matched_action = top_spec.match_action
            if (
                top_spec.requires_approval
                and matched_action == "start_task"
                and has_confirm_write
            ):
                matched_action = "confirm_write"

            return RouteDecision(
                action=matched_action,
                target_task_id=top_spec.task_id,
                extracted_slots=extracted,
                missing_required_slots=[],
                slot_errors=errors,
                target_ambiguous=target_ambiguous,
                reason=f"stage1 matched {top_spec.task_id}",
                stage="rule",
            )

        # No scripted task matched directly; check generic operations on active tasks
        retryable = [t for t in active_tasks if t.get("status") == "RETRYABLE"]
        if len(retryable) == 1 and has_retry:
            only_id = retryable[0]["task_id"]
            spec = self._specs[only_id]
            extracted, missing, errors = validate_spec_slots(slot_text, spec)
            if missing:
                return RouteDecision(
                    action="incomplete_slots",
                    target_task_id=only_id,
                    extracted_slots=extracted,
                    missing_required_slots=missing,
                    slot_errors=errors,
                    reason=f"retry missing required slots for {only_id}: {missing}",
                    stage="rule",
                )
            return RouteDecision(
                action="retry_task",
                target_task_id=only_id,
                extracted_slots=extracted,
                missing_required_slots=[],
                slot_errors=errors,
                reason="retry request on single retryable task",
                stage="rule",
            )

        awaiting = [t for t in active_tasks if t.get("status") == "AWAITING_APPROVAL"]
        if len(awaiting) == 1 and has_confirm_write:
            only_id = awaiting[0]["task_id"]
            spec = self._specs[only_id]
            extracted, missing, errors = validate_spec_slots(slot_text, spec)
            if missing:
                return RouteDecision(
                    action="incomplete_slots",
                    target_task_id=only_id,
                    extracted_slots=extracted,
                    missing_required_slots=missing,
                    slot_errors=errors,
                    reason=f"confirm_write missing required slots for {only_id}: {missing}",
                    stage="rule",
                )
            return RouteDecision(
                action="confirm_write",
                target_task_id=only_id,
                extracted_slots=extracted,
                missing_required_slots=[],
                slot_errors=errors,
                reason="confirm_write on single approval-pending task",
                stage="rule",
            )

        inflight = [
            t
            for t in active_tasks
            if t.get("status") in {"ACCEPTED", "IN_PROGRESS", "HELD"}
        ]
        if len(inflight) == 1:
            only_id = inflight[0]["task_id"]
            if has_progress:
                return RouteDecision(
                    action="query_progress",
                    target_task_id=only_id,
                    reason="progress query on single active task",
                    stage="rule",
                )
            if has_cancel and not any(
                spec.match_action == "cancel_task" for spec in self.config.tasks
            ):
                return RouteDecision(
                    action="cancel_task",
                    target_task_id=only_id,
                    reason="cancel request on single active task",
                    stage="rule",
                )
            if has_modify and not any(
                spec.match_action == "modify_task" for spec in self.config.tasks
            ):
                spec = self._specs[only_id]
                extracted, _, errors = validate_spec_slots(slot_text, spec)
                return RouteDecision(
                    action="modify_task",
                    target_task_id=only_id,
                    extracted_slots=extracted,
                    slot_errors=errors,
                    reason="modify request on single active task",
                    stage="rule",
                )

        delivered = [t for t in active_tasks if t.get("status") == "DELIVERED"]
        if not inflight and delivered and has_progress:
            return RouteDecision(
                action="query_progress",
                target_task_id=delivered[-1]["task_id"],
                reason="progress query after task already delivered",
                stage="rule",
            )
        if (
            not inflight
            and delivered
            and has_cancel
            and not any(
                spec.match_action == "cancel_task" for spec in self.config.tasks
            )
        ):
            return RouteDecision(
                action="cancel_after_done",
                target_task_id=delivered[-1]["task_id"],
                reason="cancel request after task already delivered",
                stage="rule",
            )

        return None

    async def route(
        self,
        payload_text: str,
        active_tasks: list[dict[str, Any]],
        raw_messages: list[dict[str, Any]] | None = None,
    ) -> RouteDecision:
        """Route a frontend delegation via Stage 1 rules, falling back to Stage 2 LLM."""
        started = time.monotonic()
        intent_text, slot_text = extract_payload_views(payload_text)
        decision = self._stage1_route(payload_text, active_tasks)
        if decision is not None:
            decision.router_latency_ms = round((time.monotonic() - started) * 1000)
            return decision

        if self.classifier is not None and self.config.allow_llm_fallback:
            classifier_text = (
                f"用户历史转写：\n{slot_text}\n\n用户本次请求：{intent_text}"
                if slot_text != intent_text
                else intent_text
            )
            llm_decision = await self.classifier.classify(
                classifier_text, self.config, active_tasks, raw_messages
            )
            llm_decision.stage = "llm"
            llm_decision.router_latency_ms = round((time.monotonic() - started) * 1000)
            # Guardrail: if Stage 2 selected a scripted task, ensure rule-level
            # missing slots or slot mismatches are preserved when LLM omits them.
            spec = (
                self._specs.get(llm_decision.target_task_id)
                if llm_decision.target_task_id
                else None
            )
            if spec is not None and llm_decision.action in {
                "start_task",
                "modify_task",
                "retry_task",
                "confirm_write",
                "remediate_task",
            }:
                extracted, missing, errors = validate_spec_slots(slot_text, spec)
                for key, val in extracted.items():
                    llm_decision.extracted_slots.setdefault(key, val)
                if missing and not llm_decision.missing_required_slots:
                    llm_decision.missing_required_slots = missing
                    llm_decision.action = "incomplete_slots"
                if errors and not llm_decision.slot_errors:
                    llm_decision.slot_errors = errors
            return llm_decision

        elapsed = round((time.monotonic() - started) * 1000)
        if self._matches_chitchat(intent_text):
            return RouteDecision(
                action="unexpected_chitchat",
                reason="matched chitchat pattern",
                stage="rule",
                router_latency_ms=elapsed,
            )
        return RouteDecision(
            action="unknown",
            reason="no matching rule and no Stage 2 classifier configured",
            stage="rule",
            router_latency_ms=elapsed,
        )
