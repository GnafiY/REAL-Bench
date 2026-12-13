"""Call-aligned parameter-pair F1 using existing evidence, without model calls.

The count definition follows T1's parameter-pair micro metrics. Correspondence,
field applicability and equivalence remain REAL-Bench policies. Bounds retain
unknown verdicts and ambiguous one-to-one assignments instead of picking a pair.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .checks import POLICY, compare_args, normalize_str, unresolved
from .matching import assignment

POLICY_VERSION = "realbench-parameter-pair-f1/2"


def _provided(call):
    raw = call.get("raw_args")
    return raw if isinstance(raw, dict) else call["args"]


def _spec(call, metadata):
    return (metadata or {}).get((call["tool"], call.get("app")), {})


def _fields(ref, original, metadata):
    """Respect existing applicability and retain unsupported explicit GT fields."""
    source = original.get(ref["id"], ref["args"])
    rows = compare_args(ref["tool"], {}, source)
    fields = set()
    for row in rows:
        for name in row.get("fields", [row["parameter"]]):
            if name in source:
                fields.add(name)
    # A field without a checker is unknown, not silently omitted.
    configured = POLICY["tool_args"].get(ref["tool"], {})
    fields.update(name for name in source if name not in configured)
    spec = _spec(ref, metadata)
    fields.update(set(spec.get("parameters", [])) - set(spec.get("defaults", {})))
    return sorted(fields)


def parameter_field_verdict(field, rows, *, candidate_specific):
    """Read one field's existing evidence without inferring from a joint verdict."""
    direct = next((r for r in rows if r["parameter"] == field), None)
    if direct is not None:
        return direct.get("passed"), direct.get("reason", "existing_parameter_check")
    group = next((r for r in rows if field in r.get("fields", [])), None)
    if group is None:
        return None, "parameter_evidence_unavailable"
    # The existing execution semantic request now emits field-specific
    # judgments alongside its unchanged joint verdict. Reuse only the
    # candidate-specific result: an overall group pass/failure is not evidence
    # about every field, and ambiguous correspondence is not evidence about a
    # particular actual call. Bound values are accepted only after their own
    # candidate-specific native semantic review.
    field_judgment = group.get("field_judgments", {}).get(field)
    if (
        candidate_specific
        and group.get("reason")
        in {"native_are_semantic_group", "native_bound_semantic_group"}
        and isinstance(field_judgment, dict)
        and type(field_judgment.get("correct")) is bool
    ):
        return field_judgment["correct"], "execution_independent_field_judgment"
    if len(group["fields"]) == 1:
        return group.get("passed"), "existing_semantic_check"
    # Native email checkers can focus on the body even when handed subject and
    # content together. Neither joint success nor failure proves each field.
    # Exact normalized per-field equality is independently established evidence.
    expected, actual = group.get("expected", {}), group.get("actual", {})
    if (
        candidate_specific
        and group.get("reason")
        not in {"ambiguous_optimal_matching", "reference_binding_did_not_converge"}
        and field in expected
        and field in actual
        and not unresolved(expected[field])
        and isinstance(expected[field], str)
        and isinstance(actual[field], str)
        and normalize_str(actual[field]) == normalize_str(expected[field])
    ):
        return True, "existing_soft_equality_per_field"
    return None, "joint_semantic_check_not_attributable"


def _pair(call, fields, rows, metadata, *, candidate_specific):
    units = []
    effective = call["args"]
    spec = _spec(call, metadata)
    for field in fields:
        verdict, reason = parameter_field_verdict(
            field, rows, candidate_specific=candidate_specific
        )
        present = field in effective
        # An omitted default that passed the existing tool checker represents
        # the same effective argument, even in older, unhydrated saved records.
        present |= verdict is True
        if not present:
            verdict, reason = False, "required_parameter_not_provided"
        if (
            any(field in row.get("fields", []) for row in rows)
            and effective.get(field) is None
        ):
            verdict, reason = False, "required_text_parameter_missing"
        units.append(
            dict(parameter=field, predicted=present, passed=verdict, reason=reason)
        )
    ignored = []
    valid = set(spec.get("parameters", [])) if "parameters" in spec else None
    for field in sorted(set(_provided(call)) - set(fields)):
        if valid is not None and field not in valid:
            units.append(
                dict(
                    parameter=field,
                    predicted=True,
                    passed=False,
                    reason="parameter_outside_tool_schema",
                    extra=True,
                )
            )
        else:
            # GT absence cannot establish that a legal optional value is wrong.
            ignored.append(field)
    tp = sum(u["passed"] is True for u in units)
    unknown = sum(u["passed"] is None for u in units)
    predicted = sum(u["predicted"] for u in units)
    return dict(
        actual_id=call["id"],
        tp_lower=tp,
        tp_upper=tp + unknown,
        predicted_count=predicted,
        unknown_count=unknown,
        known_reference_count=len(fields) - unknown,
        ignored_parameters=ignored,
        units=units,
    )


def _unmatched_count(call):
    """Count supplied fields once; injected optional defaults add no attempts."""
    return len(_provided(call))


def metrics_from_counts(
    reference_count, predicted_lower, predicted_upper, tp_lower, tp_upper
):
    """Conservative metric bounds from additive count bounds (also for micro)."""

    def metric(lower, upper):
        exact = abs(lower - upper) < 1e-12
        return dict(value=lower if exact else None, lower=lower, upper=upper)

    if reference_count == predicted_upper == 0:
        return {
            name: dict(value=None, lower=None, upper=None)
            for name in ("precision", "recall", "f1")
        }
    p_low = tp_lower / predicted_upper if predicted_upper else 0.0
    p_high = (
        min(1.0, tp_upper / predicted_lower) if predicted_lower else float(tp_upper > 0)
    )
    r_low = tp_lower / reference_count if reference_count else 0.0
    r_high = tp_upper / reference_count if reference_count else 0.0
    f_low = 2 * tp_lower / (reference_count + predicted_upper)
    f_high = (
        min(1.0, 2 * tp_upper / (reference_count + predicted_lower))
        if reference_count + predicted_lower
        else 0.0
    )
    return dict(
        precision=metric(p_low, p_high),
        recall=metric(r_low, r_high),
        f1=metric(f_low, f_high),
    )


def parameter_f1_score(
    reference: list,
    actual: list,
    matching: dict,
    *,
    candidate_checks: dict | None = None,
    reference_arguments: dict | None = None,
    tool_metadata: dict | None = None,
) -> dict[str, Any]:
    """Score top-level parameter pairs; never rematch or request new judgments.

    ``candidate_checks`` must contain already computed, candidate-specific
    verdicts, including reference bindings. Without them only the matcher's
    unanimous checks are reused. The assignment solver only bounds counts over
    the existing candidate graph; it does not change execution correspondence.
    """
    candidate_checks = candidate_checks or {}
    original = reference_arguments or {}
    fields = [_fields(ref, original, tool_metadata) for ref in reference]
    candidates = []
    unpaired = [_unmatched_count(call) for call in actual]
    for i, ref in enumerate(reference):
        branches = {}
        for j in matching["alternatives"].get(i, [matching["pairs"].get(i)]):
            if j is None:
                branch = dict(
                    actual_id=None,
                    tp_lower=0,
                    tp_upper=0,
                    predicted_count=0,
                    unknown_count=0,
                    known_reference_count=len(fields[i]),
                    units=[],
                    ignored_parameters=[],
                )
            else:
                rows = candidate_checks.get((i, j), matching["checks"].get(i, []))
                specific = (i, j) in candidate_checks or matching["alternatives"].get(
                    i
                ) == [j]
                branch = _pair(
                    actual[j],
                    fields[i],
                    rows,
                    tool_metadata,
                    candidate_specific=specific,
                )
            branches[j] = branch
        candidates.append(branches)

    # Include unpaired actual parameters exactly once. A selected real edge
    # replaces that call's baseline with the paired, task-constrained scope.
    n, m = len(reference), len(actual)
    size = n + m

    def bound(key, maximize):
        baseline = sum(unpaired) if key == "predicted_count" else 0
        values = {
            (i, j): row[key]
            - (unpaired[j] if key == "predicted_count" and j is not None else 0)
            for i, branches in enumerate(candidates)
            for j, row in branches.items()
        }
        if all(len(branches) == 1 for branches in candidates):
            return baseline + sum(values.values())
        cardinality_weight = 1 + 2 * sum(abs(v) for v in values.values())
        penalty = cardinality_weight * (size + 1)
        weights = [[0] * size for _ in range(size)]
        for i in range(n):
            for col in range(size):
                choice = col if col < m else None
                value = values.get((i, choice))
                weights[i][col] = (
                    -penalty
                    if value is None
                    else (
                        (cardinality_weight if choice is not None else 0)
                        + (value if maximize else -value)
                    )
                )
        _, pairs = assignment(weights)
        total = baseline
        for i, col in pairs:
            if i < n:
                choice = col if col < m else None
                if (i, choice) not in values:
                    raise ValueError("No feasible one-to-one parameter correspondence")
                total += values[i, choice]
        return total

    reference_count = sum(map(len, fields))
    tp_lower, tp_upper = bound("tp_lower", False), bound("tp_upper", True)
    predicted_lower = bound("predicted_count", False)
    predicted_upper = bound("predicted_count", True)
    known_reference_count = bound("known_reference_count", False)
    metrics = metrics_from_counts(
        reference_count, predicted_lower, predicted_upper, tp_lower, tp_upper
    )
    applicable = reference_count + predicted_upper > 0
    coverage = (
        known_reference_count / reference_count
        if reference_count
        else (1.0 if applicable else None)
    )
    return dict(
        policy=POLICY_VERSION,
        status="not_applicable"
        if not applicable
        else "measured"
        if all(row["value"] is not None for row in metrics.values())
        else "evidence_incomplete",
        scope="task_constrained_top_level_write_parameters",
        bound_policy="conservative_existing_candidate_graph_maximum_cardinality",
        aggregation="micro_counts",
        matching_objective=matching["objective"],
        precision=metrics["precision"]["value"],
        recall=metrics["recall"]["value"],
        f1=metrics["f1"]["value"],
        bounds=metrics,
        coverage=coverage,
        reference_count=reference_count,
        known_reference_count=known_reference_count,
        predicted_count=predicted_lower if predicted_lower == predicted_upper else None,
        tp=tp_lower if tp_lower == tp_upper else None,
        fp=predicted_lower - tp_lower
        if predicted_lower == predicted_upper and tp_lower == tp_upper
        else None,
        fn=reference_count - tp_lower if tp_lower == tp_upper else None,
        count_bounds=dict(
            tp_lower=tp_lower,
            tp_upper=tp_upper,
            predicted_lower=predicted_lower,
            predicted_upper=predicted_upper,
        ),
        additional_llm_requests=0,
        units=[
            dict(
                reference_id=ref["id"],
                tool=ref["tool"],
                fields=fields[i],
                candidates=deepcopy(list(candidates[i].values())),
            )
            for i, ref in enumerate(reference)
        ],
        actual_parameter_counts=[
            dict(actual_id=call["id"], supplied_count=unpaired[j])
            for j, call in enumerate(actual)
        ],
    )


def aggregate_parameter_f1(results: list[dict]) -> dict:
    """Pool recorded trial counts; never infer missing historical measurements."""
    groups = {}
    for result in results:
        if result.get("diagnostic_only") or not result.get("parameter_f1"):
            continue
        metric = result["parameter_f1"]
        groups.setdefault(metric["policy"], []).append(metric)
    summaries = {}
    for policy, rows in groups.items():
        reference_count = sum(row["reference_count"] for row in rows)
        known_reference_count = sum(row["known_reference_count"] for row in rows)
        counts = {
            key: sum(row["count_bounds"][key] for row in rows)
            for key in ("predicted_lower", "predicted_upper", "tp_lower", "tp_upper")
        }
        bounds = metrics_from_counts(reference_count, **counts)
        summaries[policy] = dict(
            policy=policy,
            aggregation="micro_over_recorded_trials",
            recorded_trials=len(rows),
            reference_count=reference_count,
            known_reference_count=known_reference_count,
            count_bounds=counts,
            precision=bounds["precision"]["value"],
            recall=bounds["recall"]["value"],
            f1=bounds["f1"]["value"],
            bounds=bounds,
            coverage=known_reference_count / reference_count
            if reference_count
            else None,
        )
    if len(summaries) == 1:
        return next(iter(summaries.values()))
    return {"groups": summaries} if summaries else {}
