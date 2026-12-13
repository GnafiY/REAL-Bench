"""Resolve equal-quality pairings using explicit object identities, never stages."""

from collections import Counter

from .bindings import ID_FIELDS, TOKEN, receipt_identity


def _receipt(call, field):
    # Only a successful, recorded return proves creation of an object. Failure
    # itself is never a reason to prefer one candidate for scoring.
    if call.get("succeeded") is not True:
        return None
    return receipt_identity(call.get("return_value"), field)


def refine_object_correspondence(reference, actual, assign):
    """Narrow tied optimal assignments when a uniquely matched endpoint anchors IDs.

    A consumer's literal object ID may identify its producer, or a producer's
    returned ID may identify its consumer. Stage, timestamps, dependency order
    and before/after outcome scores are deliberately absent from this decision.
    Missing or conflicting evidence retains the original candidate set.
    ``assign`` must reject constraints that change its original objective.
    """
    result = assign()
    constraints, records = {}, []
    index = {row["id"]: i for i, row in enumerate(reference)}
    links = []
    for consumer, row in enumerate(reference):
        for field, value in row["args"].items():
            if field not in ID_FIELDS or not isinstance(value, str):
                continue
            token = TOKEN.fullmatch(value)
            if token and token[1] in index and index[token[1]] != consumer:
                links.append((index[token[1]], consumer, field))

    for _ in range(len(reference) + 1):
        proposed = {}
        evidence = []
        for producer, consumer, field in links:
            left = result["alternatives"].get(producer, [None])
            right = result["alternatives"].get(consumer, [None])
            receipts = [_receipt(call, field) for call in actual]
            counts = Counter(value for value in receipts if value is not None)

            def restrict(target, choices, matching, unknown, direction, identity):
                if not matching:
                    # No identity agreement is not permission to discard a
                    # wrong-argument call or change the matching objective.
                    return
                retained = set(matching) | set(unknown)
                if retained == set(choices):
                    return
                proposed.setdefault(target, set(choices)).intersection_update(retained)
                evidence.append(
                    {
                        "producer_reference": reference[producer]["id"],
                        "consumer_reference": reference[consumer]["id"],
                        "field": field,
                        "object_id": identity,
                        "direction": direction,
                        "target_reference": reference[target]["id"],
                        "previous_candidates": [
                            actual[i]["id"] if i is not None else None for i in choices
                        ],
                        "retained_candidates": [
                            actual[i]["id"] if i is not None else None
                            for i in choices
                            if i in retained
                        ],
                    }
                )

            if len(right) == 1 and right[0] is not None:
                identity = actual[right[0]]["args"].get(field)
                if isinstance(identity, str) and counts[identity] == 1:
                    matching = [
                        i for i in left if i is not None and receipts[i] == identity
                    ]
                    unknown = [i for i in left if i is not None and receipts[i] is None]
                    outside = [
                        i
                        for i, call in enumerate(actual)
                        if receipts[i] == identity
                        and call["tool"] == reference[producer]["tool"]
                        and call.get("app") == reference[producer].get("app")
                        and i not in left
                    ]
                    if outside:
                        records.append(
                            {
                                "producer_reference": reference[producer]["id"],
                                "consumer_reference": reference[consumer]["id"],
                                "field": field,
                                "object_id": identity,
                                "actual_id": actual[outside[0]]["id"],
                                "applied": False,
                                "reason": "object_evidence_outside_original_optimum",
                            }
                        )
                    restrict(
                        producer,
                        left,
                        matching,
                        unknown,
                        "consumer_to_producer",
                        identity,
                    )
            if len(left) == 1 and left[0] is not None:
                identity = receipts[left[0]]
                if identity is not None and counts[identity] == 1:
                    matching = [
                        i
                        for i in right
                        if i is not None and actual[i]["args"].get(field) == identity
                    ]
                    unknown = [
                        i
                        for i in right
                        if i is not None
                        and not isinstance(actual[i]["args"].get(field), str)
                    ]
                    restrict(
                        consumer,
                        right,
                        matching,
                        unknown,
                        "producer_to_consumer",
                        identity,
                    )

        if not proposed:
            break
        combined = dict(constraints)
        for target, choices in proposed.items():
            combined[target] = combined.get(target, choices) & choices
        updated = assign(combined)
        conflicts = updated.get("_constraint_conflicts", [])
        if conflicts:
            # Apply each pass atomically. A conflict in one group cannot leave
            # another group narrowed using a rejected chain of assumptions.
            records.extend(dict(row, applied=False) for row in evidence)
            records.extend(dict(row, applied=False) for row in conflicts)
            break
        records.extend(dict(row, applied=True) for row in evidence)
        constraints = combined
        if updated == result:
            break
        result = updated
    return result, records
