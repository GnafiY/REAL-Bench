"""Reviewed task-level calendar attendee constraints shared by ENV and execution."""

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

RULES_PATH = Path(__file__).with_name("calendar_attendee_rules.json")


class CalendarAttendeeEvidenceError(ValueError):
    """An instruction requires original membership but its evidence is missing."""


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


@lru_cache(maxsize=1)
def _catalog():
    return json.loads(RULES_PATH.read_text())


def _seconds(value):
    if type(value) in (int, float):
        return value
    try:
        return (
            datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
    except (TypeError, ValueError):
        return None


def _identity(value):
    return value.get("@generated_id") if isinstance(value, dict) else value


def _title_words(value):
    """Identify a spoken label by its words, preserving order and accents."""
    if not isinstance(value, str):
        return None
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFC", value).casefold()))


class CalendarAttendeeRules:
    """Use frozen per-event decisions, retaining actual prior-object evidence."""

    def __init__(self, task, actual=()):
        self.task = task
        self.actual = list(actual)
        self.audit = {}
        self.bound_origins = {}
        self.rules = (
            _catalog()["tasks"].get(getattr(task, "id", None), {}).get("rules", {})
        )
        self.events = {e.id: e for e in getattr(task.scenario, "events", [])}
        self.stages = {
            identity: stage
            for stage in getattr(task.scenario, "stages", [])
            for identity in stage.event_ids
        }

    def rule(self, event_id):
        rule = self.rules.get(event_id)
        if rule is None:
            return None
        event, stage = self.events.get(event_id), self.stages.get(event_id)
        if event is None or stage is None:
            return None
        if rule["arguments_sha256"] != _digest(event.arguments) or rule[
            "request_sha256"
        ] != _digest(stage.request):
            raise ValueError(
                "Calendar attendee review differs from the current task: " + event_id
            )
        for origin in rule.get("origins") or (
            [rule["origin"]] if "origin" in rule else []
        ):
            source = self.events.get(origin["event_id"])
            source_stage = self.stages.get(origin["event_id"])
            if (
                source is None
                or source_stage is None
                or _digest(source.arguments) != origin["arguments_sha256"]
                or _digest(source_stage.request) != origin["request_sha256"]
            ):
                raise ValueError("Calendar attendee origin review differs: " + event_id)
        return rule

    def bind_origins(self, reference, actual, matching):
        """Prefer uniquely matched actual producers, irrespective of call stage.

        Do not turn an arbitrary selected pairing into evidence: a source is
        bound only when every optimal assignment names the same actual call.
        Ambiguous sources retain the conservative selector/consensus fallback.
        """
        indices = {row["id"]: index for index, row in enumerate(reference)}
        bound = {}
        for rule in self.rules.values():
            origin = rule.get("origin", {})
            source = origin.get("event_id")
            index = indices.get(source)
            choices = matching["alternatives"].get(index, [None])
            if len(choices) == 1 and choices[0] is not None:
                bound[source] = actual[choices[0]]["id"]
        changed = bound != self.bound_origins
        self.bound_origins = bound
        return changed

    def _origin_members(self, rule, consumer):
        origins = rule.get("origins") or [rule["origin"]]
        candidates = []
        for call in self.actual:
            if (
                call.get("name", call.get("tool"))
                not in {
                    "Calendar__add_calendar_event",
                    "CalendarApp__add_calendar_event",
                }
                or call.get("error")
                or call.get("succeeded") is False
            ):
                continue
            if call.get("id") == consumer.get("id"):
                continue
            if (
                call.get("time") is None
                or consumer.get("time") is None
                or call["time"] > consumer["time"]
            ):
                continue
            if call["time"] == consumer["time"] and not (
                call.get("journal_scope")
                and call.get("journal_scope") == consumer.get("journal_scope")
                and type(call.get("journal_sequence")) is int
                and type(consumer.get("journal_sequence")) is int
                and call["journal_sequence"] < consumer["journal_sequence"]
            ):
                continue
            args = call["args"]
            for origin in origins:
                bound = self.bound_origins.get(origin["event_id"])
                if bound is not None:
                    if call.get("id") != bound:
                        continue
                elif _title_words(args.get("title")) != _title_words(
                    origin["title"]
                ) or any(
                    _seconds(args.get(field)) != _seconds(origin[field])
                    for field in ("start_datetime", "end_datetime")
                ):
                    continue
                members = args.get("attendees")
                if members is None:
                    members = []
                if isinstance(members, list) and all(
                    isinstance(m, str) for m in members
                ):
                    candidates.append(members)
        if not candidates:
            return None, "prior_calendar_membership_unavailable"
        keys = {tuple(sorted(members)) for members in candidates}
        if len(keys) != 1:
            return None, "prior_calendar_membership_ambiguous"
        return list(next(iter(keys))), "actual_prior_calendar_creation"

    def check(self, event_id, members, consumer=None):
        rule = self.rule(event_id)
        if rule is None:
            return None
        members = [] if members is None else members
        row = {
            "policy": _catalog()["version"],
            "mode": rule["mode"],
            "source_event": event_id,
            "reason": rule["reason"],
        }
        if not isinstance(members, list) or not all(
            isinstance(m, str) for m in members
        ):
            return row | {"passed": False, "reason": "invalid_calendar_attendee_list"}
        mode = rule["mode"]
        expected = rule.get("members", [])
        if mode == "preserve":
            expected, source = self._origin_members(rule, consumer or {})
            row["membership_source"] = source
            if expected is None:
                return row | {"passed": None, "reason": source}
        if mode == "any":
            passed = True
        elif mode in {"empty", "exact", "preserve"}:
            passed = sorted(members) == sorted(expected)
        elif mode == "allowed":
            passed = set(members) <= set(expected)
        elif mode == "exclude":
            passed = not set(members) & set(expected)
        else:
            raise ValueError("Unknown reviewed calendar attendee mode: " + mode)
        return row | {
            "passed": passed,
            "comparison_members": expected,
            "actual": members,
        }

    def wrap_expected(self, state, reference_results):
        """Annotate only surviving created records, without touching raw inputs."""
        result = dict(state)
        calendar = result.get("Calendar")
        if not isinstance(calendar, dict) or not isinstance(
            calendar.get("events"), dict
        ):
            return result
        records = dict(calendar["events"])
        for event_id in self.rules:
            rule = self.rule(event_id)
            identity = reference_results.get(event_id)
            record = records.get(identity) if isinstance(identity, str) else None
            if rule is None or record is None:
                continue
            # A later ENV/participant update has its own nonempty requirement.
            # Do not let the initial optional/empty rule erase it.
            if record.get("attendees"):
                continue
            records[identity] = dict(
                record, attendees={"@calendar_attendee_rule": event_id}
            )
        result["Calendar"] = dict(calendar, events=records)
        return result

    def check_state(self, event_id, actual_record):
        identity = _identity(actual_record.get("event_id"))
        calls = [
            call
            for call in self.actual
            if call.get("return_value") == identity
            and call.get("name", call.get("tool"))
            in {"Calendar__add_calendar_event", "CalendarApp__add_calendar_event"}
        ]
        consumer = calls[0] if len(calls) == 1 else {}
        row = self.check(event_id, actual_record.get("attendees"), consumer)
        if row is not None:
            self.audit[(event_id, str(identity))] = row
        return row

    def require_evidence(self):
        """Keep missing provenance distinguishable from an ordinary failed goal."""
        unavailable = {
            row["source_event"]: row["reason"]
            for row in self.audit.values()
            if row["passed"] is None
        }
        if unavailable:
            raise CalendarAttendeeEvidenceError(
                "Calendar attendee preservation evidence unavailable: "
                + json.dumps(unavailable, ensure_ascii=False)
            )


def calendar_calls_from_journal(records):
    """Read actual caller-created objects, never reference replay receipts."""
    return [
        {
            "id": row.call_id,
            "name": row.name,
            "args": row.arguments,
            "return_value": row.result,
            "error": row.error,
            "time": row.started_time if row.started_time is not None else row.time,
            "journal_sequence": row.sequence,
            "journal_scope": "scenario_journal",
        }
        for row in records
        if row.kind == "tool" and row.name.startswith("Calendar__")
    ]
