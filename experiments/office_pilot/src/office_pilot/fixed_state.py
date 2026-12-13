"""Compare a fixed office terminal state, separating semantic text fields."""

import copy

flex = {
    "M07": ("docs", ("summary",)),
    "M08": ("drafts", ("subject", "body")),
    "M11": ("notes", ()),
    "M14": ("drafts", ("body",)),
    "M16": ("notes", ()),
    "M24": ("notes", ()),
    "M32": ("docs", ("summary",)),
    "M35": ("drafts", ("subject", "body")),
    "M36": ("notes", ()),
    "M37": ("docs", ("summary",)),
    "M38": ("drafts", ("body",)),
    "M41": ("notes", ()),
    "M43": ("drafts", ("body",)),
    "M44": ("notes", ()),
}


def check_state(cid, expected, actual, initial):
    want = copy.deepcopy(expected)
    got = copy.deepcopy(actual)
    pairs = []
    if cid == "M12":
        for db in (want, got):
            old = {v["id"] for v in initial["docs"]}
            for r in db["docs"]:
                if r["id"] not in old:
                    r["id"] = "new"
            db["docs"].sort(key=lambda v: (v["id"], v["title"]))
    if cid in flex:
        table, fields = flex[cid]
        if table == "notes":
            for i, v in enumerate(want[table]):
                if i < len(got[table]) and (
                    i >= len(initial[table]) or v != initial[table][i]
                ):
                    pairs.append(dict(field="note", reference=v, actual=got[table][i]))
                    got[table][i] = v
        else:
            lookup = {v["id"]: v for v in got[table]}
            original = {v["id"]: v for v in initial[table]}
            for r in want[table]:
                if r["id"] not in lookup:
                    continue
                a = lookup[r["id"]]
                for k in fields:
                    if r["id"] not in original or original[r["id"]][k] != r[k]:
                        pairs.append(dict(field=k, reference=r[k], actual=a.get(k)))
                        a[k] = r[k]
    for db in (want, got):
        for rows in (db["drafts"], db["events"]):
            for r in rows:
                for key in ("attendees", "to_ids"):
                    if key in r:
                        r[key] = sorted(r[key])
    return want == got, pairs, [k for k in want if want[k] != got.get(k)]
