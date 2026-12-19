"""Run a workload on PostgreSQL with injected cardinalities and record runtime and plan.

Usage: python -m lca.endtoend.run_pg job-light --systems native oracle e2e-mscn-stable --reps 3 --timeout 120

Each line of the output file under endtoend/out holds one query and one system. The run is resumable.

Systems are native, which uses no hints, oracle, which uses true cardinalities, or the name of an
experiment whose cards file was written by predict.

The Rows hint of pg_hint_plan needs at least two tables, so only join level estimates are injected.
Estimates for single tables stay with PostgreSQL in every system.
"""
import argparse
import json

from lca.config import ROOT
from lca.endtoend.pg import psql

OUT = ROOT / "endtoend" / "out"


def hints_for(system, subs, qid, cards):
    """Build the hint comment for one query and system, or an empty string for native.

    Sub-plans with a single table are skipped because the hint does not support them, and so are
    sub-plans that have no estimate.
    """
    if system == "native":
        return ""
    parts = []
    for i, s in enumerate(subs):
        if s["qid"] == qid and len(s["aliases"]) >= 2 and cards[i] is not None:
            parts.append(f"Rows({' '.join(s['aliases'])} #{max(int(cards[i]), 1)})")
    return "/*+ " + " ".join(parts) + " */ "


def run_once(sql, timeout_s):
    """Run one query under EXPLAIN ANALYZE and return its execution time in seconds and its plan.

    Both values are None when the query failed or hit the timeout.
    """
    script = (f"SET statement_timeout={timeout_s * 1000};\nSET jit=off;\n"
              f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}")
    out = psql(script, stop_on_error=False)
    start = out.find("[")
    if start < 0:
        return None, None                        # timeout / error
    plan = json.loads(out[start:])[0]
    return plan["Execution Time"] / 1000.0, plan["Plan"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", nargs="?", default="job-light")
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--queries", type=int, nargs="*")
    a = ap.parse_args()

    subs = json.loads((OUT / f"subplans_{a.workload}.json").read_text())
    sqls = [l.strip().rstrip(";") for l in open(ROOT / "workloads" / f"{a.workload}.sql") if l.strip()]
    cards = {"native": None}
    tc = json.loads((OUT / f"truecards_{a.workload}.json").read_text()) if (OUT / f"truecards_{a.workload}.json").exists() else {}
    cards["oracle"] = [tc.get(str(i)) for i in range(len(subs))]
    for s in a.systems:
        if s not in cards:
            cards[s] = json.loads((OUT / f"cards_{s}_{a.workload}.json").read_text())["cards"]

    path = OUT / f"runs_{a.workload}.jsonl"
    done = set()
    if path.exists():
        done = {(r["qid"], r["system"]) for r in map(json.loads, path.read_text().splitlines())}
    for q in a.queries if a.queries else range(len(sqls)):
        for system in a.systems:                 # systems interleaved per query: same cache state
            if (q, system) in done:
                continue
            sql = hints_for(system, subs, q, cards[system]) + sqls[q]
            times, plan = [], None
            for _ in range(a.reps):
                t, p = run_once(sql, a.timeout)
                times.append(t)
                plan = plan or p
                if t is None:
                    break
            rec = {"qid": q, "system": system, "times": times, "plan": plan, "timeout_s": a.timeout}
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            ok = [t for t in times if t is not None]
            print(f"q{q:02d} {system:24s} " + (f"{sorted(ok)[len(ok)//2]:8.2f}s" if len(ok) == len(times) else "  timeout"), flush=True)


if __name__ == "__main__":
    main()
