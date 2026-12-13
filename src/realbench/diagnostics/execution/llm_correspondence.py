"""Optional, fail-open correspondence review of an existing optimal matching.

The reviewer supplies evidence-backed constraints, never scores or arguments.
Unresolved whole-chain alternatives are audit evidence, not independent edges.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from realbench.diagnostics.execution.bindings import ID_FIELDS, TOKEN, receipt_identity
from realbench.diagnostics.intent.io import canonical, write_json
from realbench.diagnostics.model import DiagnosticJsonModel, _is_timeout_error
from realbench.utils.errors import (
    ProviderRequestError,
    error_detail,
    safe_error_text,
)
from realbench.utils.errors import (
    _retry_after as parse_retry_after,
)

logger = logging.getLogger(__name__)
POLICY = "execution-llm-correspondence/1"


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PurposeLink(Record):
    source_id: str
    quote: str = Field(min_length=1)
    link: str = Field(min_length=1)


class RepeatPreference(Record):
    other_actual_ids: list[str] = Field(min_length=1)
    required_criterion: str = Field(min_length=1)
    observed_improvement: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)


class ConfirmedMatch(Record):
    reference_id: str
    actual_id: str
    evidence_ids: list[str] = Field(min_length=1)
    reason: str
    purpose_link: PurposeLink
    repeat_preference: RepeatPreference | None = None


class Unresolved(Record):
    reference_id: str
    reason_code: Literal[
        "candidate_gap",
        "insufficient_evidence",
        "equally_supported",
        "representation_gap",
        "constraint_conflict",
    ]
    evidence_ids: list[str]
    reason: str


class JointAlternatives(Record):
    reference_ids: list[str] = Field(min_length=2)
    options: list[dict[str, str]] = Field(min_length=2)
    evidence_ids: list[str]
    reason: str


class CorrespondenceReply(Record):
    confirmed_matches: list[ConfirmedMatch]
    unresolved: list[Unresolved]
    joint_alternatives: list[JointAlternatives]
    notes: list[str]


def build_case(task, evidence, references, actual, matching):
    """Project original requests and delivered history, without score leakage."""
    events = {e.id: e for e in task.scenario.events}
    refs = []
    for i, ref in enumerate(references):
        refs.append(
            {
                "id": f"R{i}",
                "source_event_id": ref["id"],
                "tool": ref["app"] + "__" + ref["tool"].split("__", 1)[1],
                "requirement_stage": ref.get("stage"),
                "arguments": ref["args"],
                "dependencies": events[ref["id"]].dependencies,
                "program_candidates": [
                    f"A{j}" if j is not None else None
                    for j in matching["alternatives"].get(i, [None])
                ],
            }
        )
    operations = []
    snapshots, groups, mutations = [], [], []
    for i, call in enumerate(actual):
        op = call["evidence"]
        operations.append(
            {
                "id": f"A{i}",
                "call_id": op.call_id,
                "tool": op.name,
                "execution_stage": call.get("stage"),
                "time": op.started,
                "ended": op.ended,
                "journal_sequence": op.journal_sequence,
                "arguments": op.arguments,
                "result": op.result,
                "error": op.error,
            }
        )
        if op.name in {"Shopping__add_to_cart", "Shopping__remove_from_cart"}:
            mutations.append(f"A{i}")
        if op.name == "Shopping__checkout":
            before = evidence.frames.get(op.before_frame, {}).get("Shopping", {})
            after = evidence.frames.get(op.after_frame, {}).get("Shopping", {})
            snapshots.append(
                {
                    "id": f"E{i}",
                    "actual_id": f"A{i}",
                    "before_cart": before.get("cart"),
                    "created_order": after.get("orders", {}).get(op.result)
                    if isinstance(op.result, str)
                    else None,
                }
            )
            groups.append(
                {
                    "id": f"T{i}",
                    "cart_mutations_since_previous_checkout": list(mutations),
                    "checkout": f"A{i}",
                    "order_id": op.result,
                }
            )
            # A failed checkout need not clear its cart. The attached factual
            # cart snapshots remain authoritative in either case.
            if not op.error:
                mutations = []
    initial = evidence.frames.get(evidence.source.get("initial_frame"), {})
    contacts = initial.get("Contacts", {}).get("contacts", {})
    identities = [
        {
            "contact_id": c.get("contact_id"),
            "name": " ".join(str(c.get(k) or "") for k in ("first_name", "last_name")),
            "email": c.get("email"),
        }
        for c in contacts.values()
        if c.get("is_user")
        or (
            c.get("contact_id")
            and any(
                c.get("contact_id") == op["arguments"].get("user_id")
                for op in operations
            )
        )
    ]
    return {
        "case_id": evidence.task_id,
        "source_trial": evidence.simulation_id,
        "stages": [
            {"id": f"S{s.stage}", "stage": s.stage, "request": s.request}
            for s in task.scenario.stages
        ],
        "references": refs,
        "target_reference_ids": [
            r["id"] for r in refs if len(r["program_candidates"]) > 1
        ],
        "fixed_anchors": {
            r["id"]: r["program_candidates"][0]
            for r in refs
            if len(r["program_candidates"]) == 1
        },
        "actual_operations": operations,
        "dialogue": [
            {
                "id": f"U{i}",
                "role": row.role,
                "execution_stage": row.stage,
                "time": row.started,
                "ended": row.ended,
                "text": row.text,
                "complete": row.complete,
            }
            for i, row in enumerate(evidence.user_inputs)
        ],
        "delegations": [
            {
                "id": f"D{i}",
                "time": row.time,
                "task_id": row.task_id,
                "instruction": row.content["instruction"],
            }
            for i, row in enumerate(evidence.backend_inputs)
            if isinstance(row.content, dict)
            and isinstance(row.content.get("instruction"), str)
            and row.content["instruction"]
        ],
        "literal_identity_context": [
            dict(c, id=f"I{i}") for i, c in enumerate(identities)
        ],
        "operation_context": snapshots,
        "transaction_groups": groups,
        "time_basis": {
            "actual_operations": "absolute scenario Unix seconds",
            "dialogue_and_delegations": "elapsed seconds from scenario start",
            "scenario_start_time": task.scenario.start_time,
        },
    }


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


def _distinct_transaction_contents(case, first, second):
    """Equal call arguments do not imply equal shopping actions.

    The complete recorded cart distinguishes an add/checkout in separate orders.
    Generated order IDs, timestamps or a later cancellation never break a tie.
    Missing cart evidence leaves the conservative repeat check in force.
    """
    contexts = {r["actual_id"]: r for r in case["operation_context"]}

    def carts(aid):
        values = []
        for group in case["transaction_groups"]:
            if (
                aid == group["checkout"]
                or aid in group["cart_mutations_since_previous_checkout"]
            ):
                cart = contexts.get(group["checkout"], {}).get("before_cart")
                if cart is None:
                    return None
                values.append(canonical(cart))
        return values or None

    left, right = carts(first), carts(second)
    return left is not None and right is not None and left != right


def validate_reply(case, raw):
    """Reject fabricated IDs, unsupported certainty and inconsistent chains."""
    reply = (
        CorrespondenceReply.model_validate_json(raw)
        if isinstance(raw, str)
        else CorrespondenceReply.model_validate(raw)
    )
    refs = {r["id"]: r for r in case["references"]}
    calls = {r["id"]: r for r in case["actual_operations"]}
    targets = set(case["target_reference_ids"])
    source_keys = (
        "dialogue",
        "delegations",
        "stages",
        "actual_operations",
        "literal_identity_context",
        "operation_context",
        "transaction_groups",
    )
    sources = {r["id"]: r for k in source_keys for r in case[k]}
    known_ids = set(sources) | set(refs)
    handled, used = set(), {v for v in case["fixed_anchors"].values() if v is not None}

    def require(ok, reason):
        if not ok:
            raise ValueError(reason)

    def cite(record):
        require(set(record.evidence_ids) <= known_ids, "unknown evidence ID")

    def pair(rid, aid, occupied):
        require(rid in targets, "reference is not a review target")
        require(
            aid in refs[rid]["program_candidates"] and aid in calls,
            "outside program candidates",
        )
        require(aid not in occupied, "actual call reused")
        require(refs[rid]["tool"] == calls[aid]["tool"], "different tool/application")
        occupied.add(aid)

    for row in reply.confirmed_matches:
        require(row.reference_id not in handled, "duplicate reviewed reference")
        handled.add(row.reference_id)
        pair(row.reference_id, row.actual_id, used)
        cite(row)
        link = row.purpose_link
        source = sources.get(link.source_id)
        require(
            source is not None
            and any(link.quote in s for s in [*_strings(source), canonical(source)]),
            "purpose quote absent from source",
        )
        selected = calls[row.actual_id]
        equivalent = [
            aid
            for aid in refs[row.reference_id]["program_candidates"]
            if aid is not None
            and aid != row.actual_id
            and calls[aid]["arguments"] == selected["arguments"]
            and calls[aid]["error"] == selected["error"]
            and not _distinct_transaction_contents(case, aid, row.actual_id)
        ]
        # Different generated object IDs or later cancellation are not an
        # improvement when arguments and immediate success are identical.
        require(not equivalent, "indistinguishable repeat must remain unresolved")
        same_arguments = [
            aid
            for aid in refs[row.reference_id]["program_candidates"]
            if aid is not None
            and aid != row.actual_id
            and calls[aid]["arguments"] == selected["arguments"]
            and not _distinct_transaction_contents(case, aid, row.actual_id)
        ]
        require(
            not same_arguments or row.repeat_preference is not None,
            "repeat preference evidence is required",
        )
        if row.repeat_preference:
            cite(row.repeat_preference)
            for aid in row.repeat_preference.other_actual_ids:
                require(
                    aid != row.actual_id
                    and aid in refs[row.reference_id]["program_candidates"],
                    "invalid repeat comparison",
                )
    for row in reply.unresolved:
        require(
            row.reference_id in targets and row.reference_id not in handled,
            "invalid unresolved reference",
        )
        handled.add(row.reference_id)
        cite(row)
    for row in reply.joint_alternatives:
        cite(row)
        require(
            len(set(row.reference_ids)) == len(row.reference_ids),
            "duplicate joint reference",
        )
        require(
            set(row.reference_ids) <= targets - handled, "overlapping joint references"
        )
        handled.update(row.reference_ids)
        for option in row.options:
            require(set(option) == set(row.reference_ids), "incomplete joint option")
            occupied = set(used)
            for rid, aid in option.items():
                pair(rid, aid, occupied)
            assignments = {
                **case["fixed_anchors"],
                **{m.reference_id: m.actual_id for m in reply.confirmed_matches},
                **option,
            }
            by_event = {r["source_event_id"]: r["id"] for r in refs.values()}
            for rid, aid in assignments.items():
                if aid is None:
                    continue
                for field, value in refs[rid]["arguments"].items():
                    token = TOKEN.fullmatch(value) if isinstance(value, str) else None
                    if field not in ID_FIELDS or not token or token[1] not in by_event:
                        continue
                    producer = assignments.get(by_event[token[1]])
                    if producer is None:
                        continue
                    identity = receipt_identity(calls[producer]["result"], field)
                    require(
                        identity is not None
                        and calls[aid]["arguments"].get(field) == identity,
                        "joint option mixes producer/consumer identities",
                    )
            _validate_transactions(case, assignments, refs, calls, require)
    _require_feasible(case, reply, require)
    return reply


def _require_feasible(case, reply, require):
    """Every partial confirmation must admit a complete original assignment."""
    fixed = {m.reference_id: m.actual_id for m in reply.confirmed_matches}
    refs = {r["id"]: r for r in case["references"]}
    for joint in [None, *reply.joint_alternatives]:
        for option in joint.options if joint else [{}]:
            chosen = fixed | option
            candidates = {
                rid: [chosen[rid]] if rid in chosen else r["program_candidates"]
                for rid, r in refs.items()
            }
            assigned = {}

            def augment(rid, seen):
                for aid in candidates[rid]:
                    if aid is None or aid in seen:
                        continue
                    seen.add(aid)
                    if aid not in assigned or augment(assigned[aid], seen):
                        assigned[aid] = rid
                        return True
                return False

            require(
                all(
                    augment(rid, set())
                    for rid, values in candidates.items()
                    if None not in values
                ),
                "partial confirmations make matching infeasible",
            )


def _validate_transactions(case, assignments, refs, calls, require):
    by_event = {r["source_event_id"]: r for r in refs.values()}
    groups = {
        t["checkout"]: set(t["cart_mutations_since_previous_checkout"])
        for t in case["transaction_groups"]
    }

    def ancestors(rid, visited=None):
        visited = set() if visited is None else visited
        for event in refs[rid].get("dependencies", []):
            if event not in visited:
                visited.add(event)
                if event in by_event:
                    ancestors(by_event[event]["id"], visited)
        return visited

    for rid, aid in assignments.items():
        if aid not in groups or refs[rid]["tool"] != "Shopping__checkout":
            continue
        parents = ancestors(rid)
        for other, attempt in assignments.items():
            if (
                refs[other]["tool"] == "Shopping__add_to_cart"
                and refs[other]["source_event_id"] in parents
                and attempt is not None
            ):
                require(
                    attempt in groups[aid],
                    "joint option mixes distinct checkout transactions",
                )


def constrain_matching(original, reply, rematch):
    """Apply confirmed pairs atomically, preserving the original feasible set."""
    constraints = {i: set(v) for i, v in original["alternatives"].items()}
    for row in reply.confirmed_matches:
        constraints[int(row.reference_id[1:])] = {int(row.actual_id[1:])}
    if not reply.confirmed_matches:
        return original
    updated = rematch(constraints)
    for i, choices in updated["alternatives"].items():
        if not choices or not set(choices) <= constraints[i]:
            raise ValueError(
                "confirmed constraints conflict with original optimal matching"
            )
    if len(updated["pairs"]) != len(original["pairs"]):
        raise ValueError("matching cardinality changed")
    return updated


def _exception_chain(error):
    """Walk wrapped provider failures once, including implicit context."""
    seen = set()
    current = error
    for _ in range(8):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _retryable(error):
    """Retry explicit transient provider errors, never explicit permanent ones."""
    chain = list(_exception_chain(error))
    if any(getattr(item, "transport_still_running", False) for item in chain):
        return False
    transient_client_statuses = {408, 409, 425, 429}
    for item in chain:
        status = getattr(item, "status_code", None)
        if getattr(item, "retryable", None) is False:
            return False
        if (
            type(status) is int
            and 400 <= status < 500
            and status not in transient_client_statuses
        ):
            return False
        name = type(item).__name__.lower()
        if any(
            word in name
            for word in (
                "authentication",
                "permissiondenied",
                "badrequest",
                "invalidrequest",
                "unsupportedprotocol",
                "localprotocol",
            )
        ):
            return False
    for item in chain:
        status = getattr(item, "status_code", None)
        if type(status) is int and (
            status in transient_client_statuses or 500 <= status < 600
        ):
            return True
        if getattr(item, "retryable", None) is True:
            return True
        if isinstance(item, ProviderRequestError):
            if item.status_code is not None:
                continue
            if item.category in {"timeout", "connection", "rate_limit", "server"}:
                return True
        if _is_timeout_error(item) or isinstance(item, ConnectionError):
            return True
        if isinstance(item, (ValueError, ValidationError)):
            return True
        name = type(item).__name__.lower()
        if any(
            token in name
            for token in (
                "connection",
                "connecterror",
                "readerror",
                "writeerror",
                "remoteprotocolerror",
                "ratelimit",
                "serviceunavailable",
                "internalserver",
            )
        ):
            return True
        if any(
            token in name
            for token in (
                "authentication",
                "unauthorized",
                "permissiondenied",
                "badrequest",
                "invalidrequest",
            )
        ):
            return False
    return False


def _retry_after(error):
    delays = [0.0]
    for item in _exception_chain(error):
        delay = getattr(item, "retry_after_seconds", None)
        if type(delay) in (int, float) and math.isfinite(delay) and delay >= 0:
            delays.append(delay)
        response = getattr(item, "response", None)
        headers = getattr(response, "headers", None)
        if headers is not None:
            delay = parse_retry_after(headers.get("retry-after"))
            if delay is not None:
                delays.append(delay)
    return max(delays)


def _error_details(error, config):
    """Expose a bounded, sanitized exception chain in the correspondence audit."""
    secrets = ()
    try:
        key = config.profile("execution").arguments().get("api_key") if config else None
        secrets = (key,) if key else ()
    except Exception:
        pass

    def sanitize(value):
        if isinstance(value, str):
            return safe_error_text(value, secrets=secrets)
        if isinstance(value, dict):
            return {key: sanitize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        return value

    details = []
    for item in _exception_chain(error):
        row = sanitize(error_detail(item, include_message=True, secrets=secrets))
        if isinstance(item, ProviderRequestError):
            row["retryable"] = item.retryable
            if item.status_code is not None:
                row["status_code"] = item.status_code
            if item.retry_after_seconds is not None:
                row["retry_after_seconds"] = item.retry_after_seconds
        if delay := _retry_after(item):
            row["retry_after_seconds"] = delay
        if getattr(item, "transport_still_running", False):
            row["transport_still_running"] = True
        details.append(row)
    return {"primary": details[0], "causes": details[1:]}


def review_correspondence(task, evidence, refs, actual, matching, judge, rematch):
    """Review once per trial; all failure paths return untouched program output."""
    config = getattr(getattr(judge, "config", None), "execution_correspondence", None)
    if config is None or not config.enabled:
        return matching, {"policy": POLICY, "status": "disabled"}
    started = time.monotonic()
    audit = {
        "policy": POLICY,
        "status": "fallback",
        "attempts": [],
        "confirmed_count": 0,
    }
    directory = Path(judge.directory) / "execution_correspondence"
    original = copy.deepcopy(matching)
    try:
        case = build_case(task, evidence, refs, actual, original)
        audit["target_count"] = len(case["target_reference_ids"])
        if not case["target_reference_ids"]:
            audit.update(status="not_needed", reason="no_ambiguous_program_candidates")
            return original, audit
        prompt = (
            Path(__file__).with_name("correspondence_prompt.txt").read_text()
            + "\nJoint correspondence evidence (JSON):\n"
            + canonical(case)
        )
        schema = CorrespondenceReply.model_json_schema()
        limit = min(config.max_characters, judge.config.max_characters)
        if len(prompt) + len(canonical(schema)) > limit:
            audit["reason"] = "input_too_long_full_history_retained"
            return original, audit
        write_json(directory / "input.json", case)
        model = DiagnosticJsonModel(
            judge.config, "execution", directory / "requests", judge.budget
        )
        deadline = started + config.total_timeout_seconds
        for attempt in range(config.max_retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                audit["reason"] = "total_deadline_exceeded"
                break
            row = {"attempt": attempt + 1}
            audit["attempts"].append(row)
            try:
                raw = model.complete_bounded_sync(
                    prompt,
                    schema,
                    timeout_seconds=min(config.timeout_seconds, remaining),
                    max_output_tokens=config.max_output_tokens,
                    validate=lambda raw: validate_reply(case, raw),
                )
                reply = validate_reply(case, raw)
                updated = constrain_matching(original, reply, rematch)
                audit.update(
                    status="applied" if reply.confirmed_matches else "abstained",
                    confirmed_count=len(reply.confirmed_matches),
                    response=reply.model_dump(mode="json"),
                )
                audit.pop("reason", None)
                row["status"] = "accepted"
                return updated, audit
            except Exception as exc:
                can_retry = _retryable(exc)
                detail = _error_details(exc, judge.config)
                row.update(
                    status="failed",
                    error_type=type(exc).__name__,
                    error_detail=detail,
                    retryable=can_retry,
                    retry_decision="retry"
                    if can_retry and attempt < config.max_retries
                    else "fallback",
                )
                if isinstance(exc, ValueError):
                    row["validation_error"] = detail["primary"].get("message")
                audit["reason"] = type(exc).__name__
                audit["last_error"] = detail
                if attempt >= config.max_retries or not can_retry:
                    break
                if isinstance(exc, ValueError):
                    prompt = prompt.split("\nPrevious response rejected:", 1)[0]
                    prompt += (
                        "\nPrevious response rejected: "
                        + (row["validation_error"] or type(exc).__name__)
                        + "\nReconsider the evidence and return valid JSON; abstain on unsupported assignments."
                    )
                    if len(prompt) + len(canonical(schema)) > limit:
                        audit["reason"] = "repair_prompt_too_long"
                        row["retry_decision"] = "fallback_repair_prompt_too_long"
                        break
                remaining = max(0, deadline - time.monotonic())
                delay = max(config.retry_delay_seconds, _retry_after(exc))
                if delay >= remaining:
                    row["retry_decision"] = (
                        "fallback_total_budget_insufficient_for_retry_after"
                    )
                    audit["reason"] = "retry_after_exceeds_remaining_budget"
                    break
                if delay:
                    time.sleep(delay)
        return original, audit
    except Exception as exc:
        audit.update(
            reason="review_unavailable",
            error_type=type(exc).__name__,
            last_error=_error_details(exc, getattr(judge, "config", None)),
        )
        return original, audit
    finally:
        audit["elapsed_seconds"] = round(time.monotonic() - started, 3)
        try:
            write_json(directory / "audit.json", audit)
        except OSError:
            logger.warning("Could not persist execution correspondence audit")
        logger.info(
            "Execution correspondence: %s, confirmed=%d, elapsed=%.2fs",
            audit["status"],
            audit["confirmed_count"],
            audit["elapsed_seconds"],
        )
