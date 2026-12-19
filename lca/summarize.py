"""Collect results/<experiment>/seed*.json into results/SUMMARY.md and results/summary.csv."""
import json

import numpy as np

from lca.config import RESULTS

WORKLOADS = ("validation", "synthetic", "scale", "job-light")
METRICS = ("median", "p90", "p95", "p99", "max", "mean")
TRAIN_MAX = 460_456_073   # largest training cardinality; the sigmoid head cannot predict above it


def load_results():
    runs = {}
    for d in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        if d.name.startswith(("_", "trial-", "e2e-")):   # e2e-*: end-to-end checkpoints, not experiments
            continue
        rs = [json.loads(p.read_text()) for p in sorted(d.glob("seed*.json"))]
        if rs:
            runs[d.name] = rs
    return runs


def mean_std(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), (float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)


def num(x):
    return f"{x:.2f}" if abs(x) < 100 else f"{x:,.0f}"


def fmt_ms(mean, std, n):
    return f"{num(mean)} ± {num(std)}" if n > 1 else num(mean)


def fmt(vals):
    return fmt_ms(*mean_std(vals), len(vals))


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "|---" * len(headers) + "|",
        *("| " + " | ".join(r) + " |" for r in rows),
    ]


def _p95(rs, workload, joins=None):
    if joins is None:
        return np.mean([r["workloads"][workload]["overall"]["p95"] for r in rs])
    return np.mean([
        np.percentile(np.array(r["workloads"][workload]["qerror"])[np.isin(r["workloads"][workload]["num_joins"], joins)], 95)
        for r in rs
    ])


def main():
    runs = load_results()
    md = ["# Results summary", "", "Mean ± std over seeds. q-error: lower is better (1 is perfect).", ""]
    csv_rows = ["experiment,seeds,workload,metric,mean,std"]

    md += ["## Runs", ""] + _table(
        ["experiment", "seeds", "model", "params", "train min", "device"],
        [[name, ",".join(str(r["seed"]) for r in rs), rs[0]["config"]["model"], f"{rs[0]['params']:,}",
          f"{np.mean([r['train_seconds'] for r in rs]) / 60:.1f}", rs[0].get("gpu") or rs[0]["device"]]
         for name, rs in runs.items()],
    )

    for w in WORKLOADS:
        rows = []
        for name, rs in runs.items():
            cells = []
            for m in METRICS:
                mean, std = mean_std([r["workloads"][w]["overall"][m] for r in rs])
                cells.append(fmt_ms(mean, std, len(rs)))
                csv_rows.append(f"{name},{len(rs)},{w},{m},{mean:.5f},{std:.5f}")
            rows.append([name, *cells])
        md += ["", f"## {w}", ""] + _table(["experiment", *METRICS], rows)

    for w in ("scale", "job-light"):
        first = next(iter(runs.values()))[0]["workloads"][w]["by_joins"]
        keys = sorted(first, key=int)
        md += [
            "", f"## {w}: 95th percentile by joins", "",
            "Queries per join count: " + ", ".join(f"{k} joins: {first[k]['n']}" for k in keys), "",
        ] + _table(
            ["experiment", *(f"{k} joins" for k in keys)],
            [[name, *(fmt([r["workloads"][w]["by_joins"][k]["p95"] for r in rs]) for k in keys)]
             for name, rs in runs.items()],
        )

    rows = []
    for name, rs in runs.items():
        cells = []
        for w in ("scale", "job-light"):
            for above in (False, True):
                vals = []
                for r in rs:
                    q = np.array(r["workloads"][w]["qerror"])
                    sel = np.array(r["workloads"][w]["true"]) > TRAIN_MAX
                    vals.append(np.percentile(q[sel if above else ~sel], 95))
                cells.append(fmt(vals))
        rows.append([name, *cells])
    counts = {w: int((np.array(next(iter(runs.values()))[0]["workloads"][w]["true"]) > TRAIN_MAX).sum()) for w in ("scale", "job-light")}
    md += [
        "", "## 95th percentile inside and above the training range", "",
        f"Queries with true cardinality above the training maximum ({TRAIN_MAX:,}): "
        f"scale {counts['scale']}, job-light {counts['job-light']}. A sigmoid head cannot predict above it.", "",
    ] + _table(
        ["experiment", "scale in range", "scale above", "job-light in range", "job-light above"], rows,
    )

    pairs = [(n, n.replace("attn", "mscn", 1)) for n in runs if n.startswith("attn") and n.replace("attn", "mscn", 1) in runs]
    pairs += [(a, b) for a, b in (("attn-stable", "mscn-matched"), ("attn-stable", "mscn")) if a in runs and b in runs]
    if pairs:
        pair_rows = []
        for an, mn in pairs:
            cells = []
            for w, ks in (("synthetic", None), ("scale", None), ("scale", [3, 4]), ("job-light", None)):
                av, mv = _p95(runs[an], w, ks), _p95(runs[mn], w, ks)
                cells.append(f"{num(av)} vs {num(mv)} (×{av / mv:.2f})")
            pair_rows.append([f"{an} vs {mn}", *cells])
        md += ["", "## Head to head: attention vs MSCN (p95, ratio < 1 favors attention)", ""] + _table(
            ["pair", "synthetic", "scale", "scale 3-4 joins", "job-light"], pair_rows,
        )

    mc = [n for n in runs if "uncertainty" in runs[n][0]["workloads"]["scale"]]
    if mc:
        mc_rows = [
            [n, w, fmt([r["workloads"][w]["uncertainty"]["spearman_std_vs_log_qerror"] for r in runs[n]]),
             *(fmt([r["workloads"][w]["uncertainty"]["keep_most_certain"][f]["p95"] for r in runs[n]])
               for f in ("1.0", "0.95", "0.9", "0.8"))]
            for n in mc for w in ("scale", "job-light")
        ]
        md += ["", "## Uncertainty (MC dropout)", ""] + _table(
            ["experiment", "workload", "Spearman", "keep 100%", "keep 95%", "keep 90%", "keep 80%"], mc_rows,
        )

    text = "\n".join(md) + "\n"
    (RESULTS / "SUMMARY.md").write_text(text, encoding="utf-8")
    (RESULTS / "summary.csv").write_text("\n".join(csv_rows) + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
