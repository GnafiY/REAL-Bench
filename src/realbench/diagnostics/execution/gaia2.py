"""Gaia2 business operations and state effects adapted to REAL-Bench's native journals."""

import copy
import hashlib
import os
import re
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from realbench.diagnostics.execution import VERSION
from realbench.diagnostics.execution.bindings import ReferenceBindings
from realbench.diagnostics.execution.checks import canonical_tool, compare_args
from realbench.diagnostics.execution.effects import EffectEvaluator
from realbench.diagnostics.execution.matching import match_operations
from realbench.diagnostics.execution.order import journal_scope
from realbench.diagnostics.execution.parameter_f1 import parameter_f1_score
from realbench.diagnostics.execution.provenance import (
    STAGE_POLICY_VERSION,
    observed_environment_bindings,
    operation_stage,
)
from realbench.diagnostics.execution.scoring import (
    aggregate,
    call_em_score,
    dependency_edges,
    dimension,
    order_score,
    parameter_score,
    tool_score,
)
from realbench.domains.gaia2.calendar_attendees import CalendarAttendeeRules
from realbench.utils.errors import error_detail

METADATA_CACHE_VERSION = "realbench-execution-metadata/2"


def _extract_metadata(tools):
    """Extract only static operation descriptions from an initialized toolkit."""
    return {
        name: {
            "write": tool.write_operation,
            "app": tool.class_instance.name,
            "defaults": {a.name: a.default for a in tool.args if a.has_default},
            "parameters": [a.name for a in tool.args],
        }
        for name, tool in tools._operations.items()
    }


def _metadata_cache_path(root, snapshot, manifest):
    """Return a content-addressed cache path for one snapshot's tool catalog."""
    import json

    identity = {
        "version": METADATA_CACHE_VERSION,
        "snapshot": snapshot,
        "runtime_sha256": manifest.get("runtime_sha256"),
        "assets": str(manifest.get("assets", "")),
    }
    key = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return Path(root) / ".execution_metadata_cache" / f"{key}.json"


def _read_metadata_cache(path):
    """Read a cache entry, treating corruption or old versions as a miss."""
    import json

    try:
        payload = json.loads(path.read_text())
        if payload.get("version") != METADATA_CACHE_VERSION:
            return None
        metadata = payload.get("metadata")
        return metadata if isinstance(metadata, dict) else None
    except (OSError, TypeError, ValueError):
        return None


def _write_metadata_cache(path, snapshot, manifest, metadata):
    """Atomically write a reusable snapshot catalog; cache failures are harmless."""
    import json

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": METADATA_CACHE_VERSION,
            "snapshot": snapshot,
            "runtime_sha256": manifest.get("runtime_sha256"),
            "metadata": metadata,
        }
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True)
            temporary = Path(stream.name)
        os.replace(temporary, path)
    except (OSError, TypeError, ValueError):
        try:
            temporary.unlink(missing_ok=True)
        except (UnboundLocalError, OSError):
            pass


def _metadata_for_snapshot(snapshot, root, manifest, *, use_cache=True):
    """Build metadata for one snapshot, reusing a persistent catalog when possible."""
    root = Path(root)
    cache = _metadata_cache_path(root, snapshot, manifest)
    if use_cache:
        cached = _read_metadata_cache(cache) if cache.is_file() else None
        if cached is not None:
            return cached

    from realbench.domains.gaia2.tools import Gaia2Tools
    from realbench.domains.gaia2.utils import read_snapshot, resolve_assets

    tools = Gaia2Tools(
        read_snapshot(snapshot, root), assets=resolve_assets(root, manifest)
    )
    try:
        result = _extract_metadata(tools)
    finally:
        tools.close()
    if use_cache:
        _write_metadata_cache(cache, snapshot, manifest, result)
    return result


def metadata_for_task(task, root, required_tools=None):
    """Read only the operation catalog needed by the current task.

    The old ``metadata`` function remains available for full-dataset tools such
    as coverage and verification. Execution scoring uses this task-scoped path
    so one task does not initialize every Gaia2 snapshot first.
    """
    import json

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    scenario = getattr(task, "scenario", None)
    snapshot = getattr(scenario, "snapshot", None)
    if not snapshot:
        return metadata(root)
    result = _metadata_for_snapshot(snapshot, root, manifest)
    required = set(required_tools or ())
    required.update(
        event.tool
        for event in getattr(scenario, "events", [])
        if getattr(event, "kind", None) == "reference"
        and getattr(event, "tool", None)
        and not event.tool.startswith("AgentUserInterface__")
        and not event.tool.startswith("System__")
    )
    # System reads are runtime helpers rather than Gaia2 application
    # operations. They are retained in evidence but never enter the WRITE
    # execution score and therefore need no application metadata.
    required = {name for name in required if not name.startswith("System__")}
    if required - result.keys():
        # A changed or malformed snapshot must not silently alter the scoring
        # semantics. Preserve the historical all-snapshot path as a slow but
        # safe fallback for missing operation definitions.
        return metadata(root)
    return result


@lru_cache(maxsize=4)
def metadata(root):
    """Read operation metadata for the full dataset when explicitly required."""
    import json

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    tasks = json.loads((root / "tasks.json").read_text())
    result = {}
    for snapshot in sorted({t["scenario"]["snapshot"] for t in tasks}):
        result.update(_metadata_for_snapshot(snapshot, root, manifest))
    return result


def canonical_name(name):
    app, function = name.split("__", 1)
    # makedirs and mkdir call the same native filesystem operation.
    if app == "Files" and function == "makedirs":
        function = "mkdir"
    if app == "InternalContacts":
        app = "Contacts"
    return canonical_tool(app, function)


def reference_operations(task, tools):
    refs = []
    stages = {key: st.stage for st in task.scenario.stages for key in st.event_ids}
    for event in task.scenario.events:
        if (
            event.kind != "reference"
            or event.channel == "agent"
            or event.tool.startswith("AgentUserInterface__")
        ):
            continue
        meta = tools.get(event.tool)
        if meta is None:
            raise ValueError("Missing Gaia2 tool metadata: " + event.tool)
        if not meta["write"]:
            continue
        refs.append(
            {
                "id": event.id,
                "tool": canonical_name(event.tool),
                "app": meta["app"],
                "args": {
                    **copy.deepcopy(meta.get("defaults", {})),
                    **copy.deepcopy(event.arguments),
                },
                "time": None,
                "stage": stages.get(event.id, 0),
            }
        )
    return refs


def frame(value, key):
    """Translate native snapshots into the published effect-validator format."""
    if value is None:
        return None
    result = {
        "stable": True,
        "apps": copy.deepcopy(value),
        "index": key,
        "file_evidence": {},
    }
    for app, state in value.items():
        if app != "Files" or "directories" not in state:
            continue
        nodes = {"": {"name": "", "type": "directory", "children": []}}
        entries = [(p, "directory") for p in state["directories"]] + [
            (p, "file") for p in state["files"]
        ]
        for path, kind in sorted(entries, key=lambda x: (x[0].count("/"), x[0])):
            parts = path.strip("/").split("/")
            for i in range(len(parts)):
                p = "/".join(parts[: i + 1])
                if p not in nodes:
                    node = {
                        "name": parts[i],
                        "type": kind if i == len(parts) - 1 else "directory",
                        "children": [],
                    }
                    nodes[p] = node
                    nodes["/".join(parts[:i])]["children"].append(node)
        result["apps"][app] = {"files": nodes[""]}
        result["file_evidence"][app] = {
            p.lstrip("/"): {"sha256": sha} for p, sha in state["files"].items()
        }
    return result


class Gaia2ExecutionAdapter:
    """Same scoring core for every Agent using the Gaia2 environment."""

    def __init__(self, tools):
        self.tools = tools

    def evaluate(self, task, evidence, judge):
        refs = reference_operations(task, self.tools)
        stage_rows = evidence.stages.get("stages", [])
        staged = bool(evidence.stages) or len(task.scenario.stages) > 1
        scope = journal_scope(evidence)
        sequences = Counter(
            getattr(op, "journal_sequence", None) for op in evidence.operations
        )
        actual = [
            {
                "id": op.call_id,
                "tool": canonical_name(op.name),
                "app": op.app,
                "args": {
                    **copy.deepcopy(self.tools.get(op.name, {}).get("defaults", {})),
                    **op.arguments,
                },
                "raw_args": op.raw_arguments,
                "time": op.started,
                "journal_sequence": getattr(op, "journal_sequence", None),
                "journal_scope": scope
                if sequences[getattr(op, "journal_sequence", None)] == 1
                else None,
                "succeeded": not op.error,
                "return_value": op.result,
                "evidence": op,
                "stage": operation_stage(op, stage_rows)[0] if staged else None,
                "stage_source": operation_stage(op, stage_rows)[1]
                if staged
                else "legacy_unstaged",
            }
            for op in evidence.operations
            if op.kind == "WRITE" and op.requestor == "assistant"
        ]
        unknown_stages = [
            call["id"]
            for call in actual
            if staged
            and call["stage"] is None
            and call["stage_source"] != "stage_not_released"
        ]
        # READ results are actual observations, never oracle answer substitutions.
        self.calendar_attendees = CalendarAttendeeRules(task, actual)
        # Bind a reference READ only when its supplied arguments match and all
        # eligible observed returns agree. This resolves participant/user lookup
        # references without adding READs to the four-part score.
        read_results = {}
        pending_reads = [
            event
            for event in task.scenario.events
            if event.kind == "reference"
            and event.channel != "agent"
            and event.tool in self.tools
            and not self.tools[event.tool]["write"]
        ]
        token = re.compile(r"\{\{([^{}]+)\}\}")

        def resolve_reads(value):
            if isinstance(value, dict):
                return {k: resolve_reads(v) for k, v in value.items()}
            if isinstance(value, list):
                return [resolve_reads(v) for v in value]
            if isinstance(value, str):
                full = token.fullmatch(value)
                if full and full[1] in read_results:
                    return copy.deepcopy(read_results[full[1]])
                return token.sub(
                    lambda m: str(read_results[m[1]]) if m[1] in read_results else m[0],
                    value,
                )
            return value

        from realbench.diagnostics.intent.io import canonical

        for _ in range(len(pending_reads) + 1):
            changed = False
            for event in pending_reads:
                if event.id in read_results:
                    continue
                args = resolve_reads(event.arguments)
                if "{{" in canonical(args):
                    continue
                consumers = [
                    ref
                    for ref in refs
                    if "{{" + event.id + "}}" in canonical(ref["args"])
                ]
                consumer_starts = [
                    call["time"]
                    for ref in consumers
                    for call in actual
                    if call["tool"] == ref["tool"] and call["app"] == ref["app"]
                ]
                cutoff = min(consumer_starts) if consumer_starts else float("inf")
                candidates = [
                    op.result
                    for op in evidence.operations
                    if op.name == event.tool
                    and not op.error
                    and op.ended < cutoff
                    and all(op.arguments.get(k) == v for k, v in args.items())
                ]
                if candidates and len({canonical(v) for v in candidates}) == 1:
                    read_results[event.id] = candidates[0]
                    changed = True
            if not changed:
                break
        refs = [dict(ref, args=resolve_reads(ref["args"])) for ref in refs]
        user = self.user(evidence)
        self.user_name = " ".join(
            str(user.get(k) or "") for k in ("first_name", "last_name")
        ).strip()
        cache = {}
        self.observed_bindings = observed_environment_bindings(task, evidence)

        def calendar_checks(ref, call, rows):
            for row in rows:
                if (
                    row["parameter"] == "attendees"
                    and ref["tool"] == "CalendarApp__add_calendar_event"
                ):
                    reviewed = self.calendar_attendees.check(
                        ref["id"], call["args"].get("attendees"), call
                    )
                    if reviewed is not None:
                        row.update(
                            passed=reviewed["passed"],
                            reason="task_calendar_attendee_policy",
                            task_policy=reviewed,
                        )
            return rows

        def compare(ref, call, name=""):
            key = (ref["id"], call["id"])
            if key in cache:
                return calendar_checks(ref, call, copy.deepcopy(cache[key]))
            current_user_id = None
            before_key = call["evidence"].before_frame
            if (
                ref["tool"] == "MessagingAppV2__create_group_conversation"
                and ref["app"] == call["app"]
                and call["app"] in {"Messages", "Chats"}
            ):
                before = evidence.frames.get(before_key)
                state = before.get(call["app"]) if isinstance(before, dict) else None
                identity = (
                    state.get("current_user_id") if isinstance(state, dict) else None
                )
                if isinstance(identity, str) and identity:
                    current_user_id = identity
            rows = compare_args(
                ref["tool"],
                call["args"],
                ref["args"],
                self.user_name,
                current_user_id=current_user_id,
            )
            for row in rows:
                if row.get("equivalence_rule") == "automatic_group_member":
                    row["identity_evidence"] = {
                        "source": "operation_before_frame",
                        "frame": before_key,
                        "app": call["app"],
                    }
                row["matching_weight"] = (
                    1
                    if row["parameter"] == "$semantic_group"
                    else max(len(refs), len(actual)) + 1
                )
                if row["parameter"] == "$semantic_group" and any(
                    field not in call["args"] or call["args"][field] is None
                    for field in row["fields"]
                ):
                    row.update(passed=False, reason="required_text_parameter_missing")
                if (
                    row["parameter"] == "$semantic_group"
                    and row["passed"] is None
                    and not any("{{" in str(v) for v in row["expected"].values())
                ):
                    try:
                        row["passed"] = self.semantic(task, ref, row, judge, user)
                        row["reason"] = "native_are_semantic_group"
                    except Exception as exc:
                        row.update(
                            passed=None,
                            reason="semantic_unavailable:" + type(exc).__name__,
                            error_detail=error_detail(exc, include_message=True),
                        )
            cache[key] = copy.deepcopy(rows)
            return calendar_checks(ref, call, rows)

        # Call-start stage is descriptive only: late work can satisfy an earlier
        # request. Keep the existing application/cardinality/parameter objective.
        # Reuse all non-calendar comparison results while resolving the actual
        # old calendar object used by preservation checks.
        def match(constraints=None):
            return match_operations(
                refs,
                actual,
                self.user_name,
                compare,
                eligibility=lambda ref, call: ref["app"] == call["app"],
                observed_bindings=self.observed_bindings,
                constraints=constraints,
            )

        seen_origins = {()}
        converged = False
        for _ in range(len(refs) + 1):
            matching = match()
            if not self.calendar_attendees.bind_origins(refs, actual, matching):
                converged = True
                break
            signature = tuple(sorted(self.calendar_attendees.bound_origins.items()))
            if signature in seen_origins:
                break
            seen_origins.add(signature)
        if not converged:
            # Never keep a selected producer whose own correspondence changes
            # because of the membership conclusion it was used to support.
            self.calendar_attendees.bound_origins = {}
            matching = match()
            matching["warnings"].append("calendar_origin_binding_did_not_converge")

        from realbench.diagnostics.execution.llm_correspondence import (
            review_correspondence,
        )

        program_origins = copy.deepcopy(self.calendar_attendees.bound_origins)

        def rematch(constraints):
            self.calendar_attendees.bound_origins = copy.deepcopy(program_origins)
            seen = set()
            for _ in range(len(refs) + 1):
                reviewed = match(constraints)
                if not self.calendar_attendees.bind_origins(refs, actual, reviewed):
                    return reviewed
                signature = tuple(sorted(self.calendar_attendees.bound_origins.items()))
                if signature in seen:
                    break
                seen.add(signature)
            raise ValueError("reviewed calendar origin binding did not converge")

        matching, correspondence_review = review_correspondence(
            task, evidence, refs, actual, matching, judge, rematch
        )
        if correspondence_review["status"] != "applied":
            self.calendar_attendees.bound_origins = program_origins
        events = [
            {"event_id": e.id, "dependencies": e.dependencies}
            for e in task.scenario.events
        ]
        edges = dependency_edges(events, {r["id"] for r in refs})
        self.scenario = {"events": events}
        self.actual = actual
        self.evidence = evidence
        self.dynamic_membership = any(
            e.kind == "environment" and "participant" in e.tool
            for e in task.scenario.events
        )
        initial = evidence.frames.get(evidence.source.get("initial_frame"), {})
        final = evidence.frames.get(evidence.source.get("final_frame"), {})
        self.runtime = SimpleNamespace(
            state_recorder=SimpleNamespace(
                initial=frame(initial, "initial"), final=frame(final, "final")
            )
        )

        def review_bound_checks(index, checks):
            for check in checks:
                if (
                    check.get("reason") == "bound_semantic_parameter_requires_review"
                    and check.get("passed") is None
                ):
                    try:
                        check["passed"] = self.semantic(
                            task, refs[index], check, judge, user
                        )
                        check["reason"] = "native_bound_semantic_group"
                    except Exception as exc:
                        check["reason"] = "semantic_unavailable:" + type(exc).__name__
                        check["error_detail"] = error_detail(exc, include_message=True)
            return checks

        for index, checks in matching["checks"].items():
            review_bound_checks(index, checks)

        bindings = ReferenceBindings(refs, actual, matching, self.observed_bindings)
        # Retain only evidence that existing matching/effect checks compute.
        # Parameter metrics must not trigger additional candidate judgments.
        parameter_evidence = {}

        def candidate_checks(index, choice):
            if matching["alternatives"].get(index) == [choice]:
                rows = matching["checks"].get(index, [])
            else:
                rows = bindings.checks(
                    refs[index],
                    actual[choice],
                    compare(refs[index], actual[choice]),
                    self.user_name,
                )
                rows = review_bound_checks(index, rows)
            parameter_evidence[index, choice] = copy.deepcopy(rows)
            return rows

        effects = (
            EffectEvaluator(self, refs, actual, matching, candidate_checks).evaluate()
            if refs
            else self.query(task, evidence, judge)
        )
        for index, choices in matching["alternatives"].items():
            for choice in choices:
                if choice is None or (index, choice) in parameter_evidence:
                    continue
                if choices == [choice]:
                    parameter_evidence[index, choice] = copy.deepcopy(
                        matching["checks"].get(index, [])
                    )
                    continue
                ref, call = refs[index], actual[choice]
                cached = cache.get((ref["id"], call["id"]))
                if cached is not None:
                    parameter_evidence[index, choice] = bindings.checks(
                        ref,
                        call,
                        calendar_checks(ref, call, copy.deepcopy(cached)),
                        self.user_name,
                    )
        dimensions = {
            "tools": tool_score(refs, actual, matching)
            if refs
            else dimension([], "query_uses_binary_business_result"),
            "parameters": parameter_score(
                refs,
                actual,
                matching,
                self.user_name,
                candidate_checks=parameter_evidence,
            ),
            "order": order_score(refs, actual, edges, matching),
            "effects": effects,
        }
        total = aggregate(dimensions)
        parameter_f1 = parameter_f1_score(
            refs,
            actual,
            matching,
            candidate_checks=parameter_evidence,
            reference_arguments={
                e.id: e.arguments for e in task.scenario.events if e.kind == "reference"
            },
            tool_metadata={
                (canonical_name(name), meta["app"]): meta
                for name, meta in self.tools.items()
            },
        )
        reason = evidence.source.get("termination_reason")
        diagnostic_only = reason in {
            "infrastructure_error",
            "user_error",
            "unexpected_error",
        }
        if diagnostic_only:
            total.update(
                score=None,
                lower=None,
                upper=None,
                reason="invalid_trial_diagnostic_only",
            )
        return {
            "version": VERSION,
            "status": "measured"
            if total["score"] is not None
            else "evidence_incomplete",
            "dimensions": dimensions,
            "call_em": call_em_score(refs, actual, matching),
            "parameter_f1": parameter_f1,
            "total": total,
            "matching": matching,
            "llm_correspondence": correspondence_review,
            "diagnostic_only": diagnostic_only,
            "weights": {"tools": 25, "parameters": 35, "order": 10, "effects": 30},
            "reference_count": len(refs),
            "actual_count": len(actual),
            "stages": evidence.stages,
            "stage_matching_policy": STAGE_POLICY_VERSION,
            "unknown_stage_calls": unknown_stages,
            "operation_stages": [
                {
                    "actual_id": call["id"],
                    "stage": call["stage"],
                    "source": call["stage_source"],
                }
                for call in actual
            ],
            "requirement_assignments": [
                {
                    "reference_id": ref["id"],
                    "requirement_stage": ref["stage"],
                    "actual_candidates": [
                        {
                            "actual_id": actual[index]["id"],
                            "execution_stage": actual[index]["stage"],
                        }
                        if index is not None
                        else None
                        for index in matching["alternatives"].get(i, [None])
                    ],
                }
                for i, ref in enumerate(refs)
            ],
        }

    @staticmethod
    def user(evidence):
        for states in evidence.frames.values():
            for name in ("Contacts", "InternalContacts"):
                for contact in states.get(name, {}).get("contacts", {}).values():
                    if contact.get("is_user"):
                        return contact
        return {}

    def app_name(self, operation):
        return operation["app"]

    def phase_frames(self, index):
        op = self.actual[index]["evidence"]
        return frame(self.evidence.frames.get(op.before_frame), op.before_frame), frame(
            self.evidence.frames.get(op.after_frame), op.after_frame
        )

    @staticmethod
    def semantic(task, reference, row, judge, user):
        from realbench.diagnostics.execution.semantic import native_compare

        return native_compare(task, reference, row, judge, user)

    @staticmethod
    def query(task, evidence, judge):
        units = []
        for stage in task.scenario.stages:
            expected = stage.criteria.get("communicate_info") or []
            if not expected:
                continue
            stage_replies = [
                r
                for r in evidence.user_inputs
                if r.role == "assistant_context" and r.stage == stage.stage
            ]
            missing_transcript = any(r.unavailable_reason for r in stage_replies)
            messages = [
                r.text
                for r in stage_replies
                if r.complete and not r.unavailable_reason and r.text
            ]
            for fact in expected:
                failure = None
                if not messages:
                    passed, reason = (
                        (None, "delivered_answer_transcript_unavailable")
                        if missing_transcript
                        else (False, "required_answer_not_delivered")
                    )
                else:
                    try:
                        row = {
                            "parameter": "$semantic_group",
                            "fields": ["content"],
                            "actual": {"content": "\n".join(messages)},
                            "expected": {"content": fact},
                        }
                        passed = Gaia2ExecutionAdapter.semantic(
                            task,
                            {
                                "tool": "AgentUserInterface__send_message_to_user",
                                "stage": stage.stage,
                            },
                            row,
                            judge,
                            Gaia2ExecutionAdapter.user(evidence),
                        )
                        reason = "native_are_answer_checker"
                        if passed is False and missing_transcript:
                            passed, reason = (
                                None,
                                "delivered_answer_transcript_unavailable",
                            )
                    except Exception as exc:
                        passed, reason = None, type(exc).__name__
                        failure = error_detail(exc, include_message=True)
                units.append(
                    {
                        "stage": stage.stage,
                        "passed": passed,
                        "reason": reason,
                        **({"error_detail": failure} if failure else {}),
                    }
                )
        if not units:
            return dimension([], "no_required_query_answer")
        values = [row["passed"] for row in units]
        passed = False if False in values else None if None in values else True
        return dimension(
            [{"passed": passed, "reason": "whole_task_query_answer", "checks": units}]
        )
