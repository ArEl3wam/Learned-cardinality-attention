"""Summarize the timing runs of the end-to-end test.

Reports total time, faster and slower counts, plan changes and bootstrap intervals.

Usage: python -m lca.endtoend.report job-light

Reads the runs file of the workload from endtoend/out and writes a summary file next to it.
"""
import collections
import json
import random
import statistics as st
import sys

from lca.config import ROOT

OUT = ROOT / "endtoend" / "out"
ORDER = ["native", "oracle", "e2e-mscn-stable", "e2e-attn-stable", "e2e-mscn-nobitmaps", "e2e-attn-nobitmaps"]


def plan_sig(p):
    """Describe a plan by its join order and operator types, ignoring row estimates."""
    if "Plans" not in p:
        return p["Node Type"][:3] + ":" + (p.get("Alias") or "")
    return p["Node Type"][:4] + "(" + ",".join(sorted(plan_sig(c) for c in p["Plans"])) + ")"


def main(workload="job-light", boot_n=5000, seed=0):
    """Print and save the runtime comparison for one workload.

    Queries where any system hit the timeout are excluded, because a timeout is only a ceiling and not
    a real runtime. The time of a query is the median of its repetitions. A system counts as faster or
    slower than native when it differs by more than 25 percent and more than 0.1 seconds. Plans are
    compared by join order and operator types. Intervals come from resampling queries with replacement,
    so they reflect which queries happened to be in the workload.
    """
    runs = [json.loads(l) for l in (OUT / f"runs_{workload}.jsonl").read_text().splitlines()]
    by = collections.defaultdict(dict)
    for r in runs:
        by[r["qid"]][r["system"]] = r
    systems = [s for s in ORDER if all(s in v for v in by.values())]
    queries = sorted(q for q in by if all(s in by[q] for s in systems))
    timed_out = lambda q, s: any(t is None for t in by[q][s]["times"])
    skipped = [q for q in queries if any(timed_out(q, s) for s in systems)]
    qs = [q for q in queries if q not in skipped]
    t = lambda q, s: st.median([x for x in by[q][s]["times"] if x is not None])
    subs = json.loads((OUT / f"subplans_{workload}.json").read_text())
    n_joins = {s["qid"]: s["n_joins"] for s in subs if s["is_full"]}

    T = {s: [t(q, s) for q in qs] for s in systems}
    base = sum(T["native"])
    rng = random.Random(seed)
    boots = [[rng.randrange(len(qs)) for _ in range(len(qs))] for _ in range(boot_n)]

    def ci(f):
        v = sorted(f(b) for b in boots)
        return v[int(.025 * boot_n)], v[int(.975 * boot_n)]

    ratio = lambda s: (lambda b: sum(T[s][i] for i in b) / sum(T["native"][i] for i in b))
    res = {"queries": len(qs), "excluded_timeouts": skipped, "systems": {}}
    print(f"{len(qs)} queries; excluded (timeout in some system): {skipped}\n")
    print("| System | Total (s) | vs native | 95% CI | Faster | Slower | Plans changed |\n|---|---:|---:|---|---:|---:|---:|")
    for s in systems:
        fast = slow = changed = 0
        for q in qs:
            a, b = t(q, "native"), t(q, s)
            changed += plan_sig(by[q]["native"]["plan"]) != plan_sig(by[q][s]["plan"])
            fast += b < a * .75 and a - b > .1
            slow += b > a * 1.25 and b - a > .1
        lo, hi = ci(ratio(s))
        res["systems"][s] = {"total_s": sum(T[s]), "ratio": sum(T[s]) / base, "ci": [lo, hi],
                             "faster": int(fast), "slower": int(slow), "plans_changed": int(changed),
                             "by_joins": {}}
        print(f"| {s} | {sum(T[s]):.0f} | {sum(T[s]) / base:.3f}x | {lo:.3f}-{hi:.3f} | {fast} | {slow} | {changed} |")
    print("\n| Joins | n | native (s) | " + " | ".join(systems[1:]) + " |\n|---|---:|---:|" + "---:|" * (len(systems) - 1))
    for k in sorted(set(n_joins.values())):
        sub = [q for q in qs if n_joins[q] == k]
        nat = sum(t(q, "native") for q in sub)
        row = []
        for s in systems[1:]:
            r_ = sum(t(q, s) for q in sub) / nat
            res["systems"][s]["by_joins"][k] = r_
            row.append(f"{r_:.2f}")
        print(f"| {k} | {len(sub)} | {nat:.0f} | " + " | ".join(row) + " |")
    print("\nAttention minus MSCN (difference in total-time ratio; negative = attention faster):")
    for a, m in (("e2e-attn-stable", "e2e-mscn-stable"), ("e2e-attn-nobitmaps", "e2e-mscn-nobitmaps")):
        if a in systems and m in systems:
            d = lambda b, a=a, m=m: ratio(a)(b) - ratio(m)(b)
            lo, hi = ci(d)
            point = sum(T[a]) / base - sum(T[m]) / base
            res[f"{a}_minus_{m}"] = {"diff": point, "ci": [lo, hi]}
            print(f"  {a} - {m}: {point:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    (OUT / f"summary_{workload}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "job-light")
