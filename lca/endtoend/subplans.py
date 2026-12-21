"""Enumerate every connected sub-join of each workload query.

An optimizer needs the cardinality of every connected subset of tables, not only of the full
query. For each subset this writes the sub-query, which keeps only the joins and predicates
inside the subset, an SQL statement that counts its true cardinality, and the positions of its
tables in the original query. Those positions select the matching rows of the workload bitmap file.

Usage: uv run python -m lca.endtoend.subplans job-light

Output goes to the subplans file of the workload under endtoend/out.
"""
import json
import sys
from itertools import combinations

from lca.config import ROOT
from lca.data import _read_csv

OUT = ROOT / "endtoend" / "out"


def alias_of(table):
    return table.split()[1]


def parse_joins(joins):
    """Split join conditions into the condition text and the two aliases it connects. Empty entries are dropped."""
    parsed = []
    for cond in joins:
        if cond:
            left, right = cond.split("=")
            parsed.append((cond, left.split(".")[0], right.split(".")[0]))
    return parsed


def is_connected(subset, joins):
    """Return True if the tables in subset form one connected group under the given joins."""
    subset = set(subset)
    seen, stack = set(), [next(iter(subset))]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        for _, left, right in joins:
            if left == node and right in subset:
                stack.append(right)
            elif right == node and left in subset:
                stack.append(left)
    return seen == subset


def subplans(tables, joins, predicates, qid):
    """Return one record for every connected subset of tables of a query.

    Each record keeps only the joins and predicates that lie inside the subset. When a subset has no
    joins or no predicates, the training data convention is followed: the list holds a single empty
    entry, so the model input has the same form as during training.
    """
    aliases = [alias_of(t) for t in tables]
    all_joins = parse_joins(joins)
    result = []
    for size in range(1, len(aliases) + 1):
        for positions in combinations(range(len(aliases)), size):
            subset = [aliases[i] for i in positions]
            if size > 1 and not is_connected(subset, all_joins):
                continue
            sub_joins = [cond for cond, left, right in all_joins if left in subset and right in subset]
            sub_preds = [p for p in predicates if p and p[0].split(".")[0] in subset]
            conditions = sub_joins + [f"{col}{op}{val}" for col, op, val in sub_preds]
            sql = "SELECT COUNT(*) FROM " + ",".join(tables[i] for i in positions)
            if conditions:
                sql += " WHERE " + " AND ".join(conditions)
            result.append({
                "qid": qid, "aliases": subset, "table_idx": list(positions), "n_joins": len(sub_joins),
                "joins": sub_joins or [""], "preds": sub_preds or [[""]],
                "sql": sql + ";",
            })
    return result


def main(name):
    tables, joins, predicates, labels = _read_csv(ROOT / "workloads" / name)
    result = []
    for qid, (t, j, p, label) in enumerate(zip(tables, joins, predicates, labels)):
        for sub in subplans(t, j, p, qid):
            sub["is_full"] = len(sub["aliases"]) == len(t)
            if sub["is_full"]:
                sub["label"] = int(label)
            result.append(sub)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"subplans_{name}.json"
    path.write_text(json.dumps(result))
    print(f"{name}: {len(tables)} queries, {len(result)} sub-plans -> {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "job-light")
