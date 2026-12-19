"""Enumerate every connected sub-join of each workload query.

A cost-based optimizer asks for the cardinality of every connected subset of
tables, not just the full query. For each subset we emit the sub-query (tables,
joins and predicates restricted to the subset), a COUNT(*) SQL string for true
cardinalities, and the table positions in the original query, which index the
per-table sample bitmaps already stored in workloads/<name>.bitmaps.

    uv run python -m lca.endtoend.subplans job-light
writes endtoend/out/subplans_job-light.json
"""
import json
import sys
from itertools import combinations
from pathlib import Path

from lca.data import _read_csv

OUT = Path("endtoend/out")


def _alias(table_spec):
    return table_spec.split()[1]


def _connected(subset, edges):
    subset = set(subset)
    seen, stack = set(), [next(iter(subset))]
    while stack:
        a = stack.pop()
        if a in seen:
            continue
        seen.add(a)
        stack += [b for x, y in edges for a_, b in ((x, y), (y, x)) if a_ == a and b in subset]
    return seen == subset


def subplans(tables, joins, predicates, qid):
    aliases = [_alias(t) for t in tables]
    edges = []
    for j in joins:
        if not j:
            continue
        l, r = j.split("=")
        edges.append((l.split(".")[0], r.split(".")[0]))
    out = []
    for k in range(1, len(aliases) + 1):
        for combo in combinations(range(len(aliases)), k):
            sub = [aliases[i] for i in combo]
            if k > 1 and not _connected(sub, edges):
                continue
            sj = [j for j, (a, b) in zip([j for j in joins if j], edges) if a in sub and b in sub]
            sp = [p for p in predicates if p and p[0].split(".")[0] in sub]
            where = sj + [f"{c}{op}{v}" for c, op, v in sp]
            sql = "SELECT COUNT(*) FROM " + ",".join(tables[i] for i in combo)
            if where:
                sql += " WHERE " + " AND ".join(where)
            # Empty joins/predicates are encoded as [""] / [[""]] in the training data
            # (see data._read_csv), so we mirror that here for the model input.
            out.append({"qid": qid, "aliases": sub, "table_idx": list(combo),
                        "n_joins": len(sj), "joins": sj or [""], "preds": sp or [[""]],
                        "sql": sql + ";"})
    return out


def main(name):
    tables, joins, predicates, labels = _read_csv(f"workloads/{name}")
    result = []
    for q, (t, j, p, y) in enumerate(zip(tables, joins, predicates, labels)):
        for s in subplans(t, j, p, q):
            s["is_full"] = len(s["aliases"]) == len(t)
            if s["is_full"]:
                s["label"] = int(y)
            result.append(s)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"subplans_{name}.json"
    path.write_text(json.dumps(result))
    print(f"{name}: {len(tables)} queries -> {len(result)} sub-plans ({path})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "job-light")
