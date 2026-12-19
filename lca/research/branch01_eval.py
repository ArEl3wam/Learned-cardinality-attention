"""Branch 01 evaluation: semantic overlap audit + original vs leakage-filtered benchmark reports."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lca.db import DEFAULT_SAMPLES_DIR, PGConfig, add_pg_args, connect_pg, pg_config_from_args
from lca.db.predict import DEFAULT_ATTN_CKPT, DEFAULT_MSCN_CKPT
from lca.db.samples import SampleStore
from lca.research import MANIFESTS_DIR, RESEARCH_RESULTS_DIR, RESEARCH_RUNS_DIR
from lca.research.canonicalize import audit_all_standard_workloads, load_train_val_signatures
from lca.research.runner import (
    evaluate_workload_suite,
    make_neural_estimator,
    make_postgres_estimator,
    paired_compare_from_records,
    write_experiment_manifest,
)
from lca.research.workloads import verify_frozen_workloads

BRANCH_ID = "01-benchmark-corrections"


def _plot_leakage_effect(reports: dict, out_dir: Path) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "--", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    colors = {"postgres": "#2c7fb8", "mscn_s1": "#6c757d", "attn_s1": "#e67e22"}
    labels = {"postgres": "PostgreSQL", "mscn_s1": "MSCN (seed 1)", "attn_s1": "AttentionMSCN (seed 1)"}

    # Panel (a): scale 0-2 joins median Q-error: original vs leakage-filtered
    ax = axes[0]
    scale_rep = reports["scale"]
    joins = ["0", "1", "2"]
    x = np.arange(len(joins))
    w = 0.26
    for i, est in enumerate(("postgres", "mscn_s1", "attn_s1")):
        orig = [scale_rep["original"]["by_joins"][j][est]["p95"] for j in joins]
        filt = [scale_rep["leakage_filtered"]["by_joins"][j][est]["p95"] for j in joins]
        ax.bar(x + (i - 1) * w - w * 0.22, orig, w * 0.44, color=colors[est], alpha=0.45,
               label=f"{labels[est]} (orig)" if i == 0 else None)
        ax.bar(x + (i - 1) * w + w * 0.22, filt, w * 0.44, color=colors[est], alpha=0.95,
               label=labels[est])
    ax.set_xticks(x, [f"{j} joins\n(leaked={scale_rep['original']['by_joins'][j]['postgres']['n'] - scale_rep['leakage_filtered']['by_joins'][j]['postgres']['n']})" for j in joins])
    ax.set_yscale("log")
    ax.set(ylabel="P95 Q-error (log scale)", title="(a) scale (0-2 joins): original (faded) vs leakage-filtered")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    # Panel (b): independent_dev P95 Q-error by join count (0..4)
    ax = axes[1]
    dev_rep = reports["independent_dev"]["original"]["by_joins"]
    ks = sorted(dev_rep.keys(), key=int)
    xs = [int(k) for k in ks]
    for est, mk, ls in (("postgres", "o", "--"), ("mscn_s1", "s", "-."), ("attn_s1", "^", "-")):
        ys = [dev_rep[k][est]["p95"] for k in ks]
        ax.plot(xs, ys, marker=mk, linestyle=ls, linewidth=2.0, color=colors[est], label=labels[est])
    ax.axvline(2.5, color="#444", linestyle=":", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xticks(xs, [f"{k}\n(n={dev_rep[k]['postgres']['n']})" for k in ks])
    ax.set(xlabel="Number of joins", ylabel="P95 Q-error (log scale)", title="(b) independent_dev: P95 Q-error by join count")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig_01_leakage_and_independent_dev.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def run_branch01_eval(cfg: PGConfig, *, device: str = "cpu") -> dict:
    # 1. Audit semantic overlaps across standard workloads & legacy unseen
    audit = audit_all_standard_workloads(MANIFESTS_DIR / "overlap_audit.json")
    print("=== Semantic Overlap Audit ===", flush=True)
    for w, meta in audit["workloads"].items():
        print(
            f"  {w:24s}: total={meta['total_queries']:5d} | "
            f"train90={meta['overlap_train_90k']:4d} | val10={meta['overlap_val_10k']:3d} | "
            f"redundant={meta['redundant_predicate_queries']:3d} | unique={meta['unique_canonical_queries']:5d}",
            flush=True,
        )

    # 2. Verify frozen workloads
    wl_manifest = verify_frozen_workloads()
    print("\nVerified frozen independent workloads:", flush=True)
    for w, meta in wl_manifest["workloads"].items():
        print(
            f"  {w:24s}: n={meta['count']:4d} | empty_bm={meta['queries_with_empty_bitmap_seed42']:3d} | "
            f">train_max={meta['queries_exceeding_train_max']:3d} | fp={meta['fingerprint'][:16]}...",
            flush=True,
        )

    # 3. Evaluate existing seed1 models + PostgreSQL with full JSONL persistence
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    dev = torch.device(device)
    train_sigs, val_sigs = load_train_val_signatures()

    run_dir = RESEARCH_RUNS_DIR / BRANCH_ID
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)

    workloads = (
        "synthetic",
        "scale",
        "job-light",
        "legacy_unseen",
        "independent_dev",
        "independent_dev_zero",
        "independent_test",
        "independent_test_zero",
    )

    mscn_est = make_neural_estimator("mscn_s1", DEFAULT_MSCN_CKPT, store, dev)
    attn_est = make_neural_estimator("attn_s1", DEFAULT_ATTN_CKPT, store, dev)

    reports = {}
    paired = {}
    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        for w in workloads:
            pg_est = make_postgres_estimator(conn, name="postgres", cache_path=pg_cache_dir / f"{w}.json")
            ests = [pg_est, mscn_est, attn_est]
            rep, recs = evaluate_workload_suite(
                w,
                ests,
                store,
                jsonl_path=run_dir / f"{w}.jsonl",
                train_sigs=train_sigs,
                val_sigs=val_sigs,
            )
            reports[w] = rep
            if rep["original"]["positive_queries"] > 0:
                paired[w] = {
                    "attn_vs_mscn_orig": paired_compare_from_records(recs, "attn_s1", "mscn_s1", leakage_filtered=False),
                    "attn_vs_mscn_clean": paired_compare_from_records(recs, "attn_s1", "mscn_s1", leakage_filtered=True),
                    "attn_vs_pg_clean": paired_compare_from_records(recs, "attn_s1", "postgres", leakage_filtered=True),
                }
            o_orig = rep["original"]["overall"]
            o_clean = rep["leakage_filtered"]["overall"]
            print(
                f"\n[{w}] total={rep['total_queries']} leaked={rep['overlap_train_or_val']} clean={rep['leakage_free_queries']}",
                flush=True,
            )
            for est_name in ("postgres", "mscn_s1", "attn_s1"):
                a = o_orig[est_name]
                b = o_clean[est_name]
                if a["n"] > 0:
                    print(
                        f"  {est_name:10s} | orig(n={a['n']:4d}): med={a['median']:6.2f} gmean={a['geo_mean']:6.2f} p95={a['p95']:9.2f} | "
                        f"clean(n={b['n']:4d}): med={b['median']:6.2f} gmean={b['geo_mean']:6.2f} p95={b['p95']:9.2f}",
                        flush=True,
                    )

        # Save experiment manifest
        write_experiment_manifest(
            res_dir / "manifest.json",
            branch_id=BRANCH_ID,
            description="Semantic overlap audit, original vs leakage-filtered evaluation, and frozen independent workloads verification.",
            sample_store=store,
            estimators=[make_postgres_estimator(conn), mscn_est, attn_est],
            workloads=workloads,
        )

    summary_payload = {
        "branch_id": BRANCH_ID,
        "overlap_audit": audit,
        "workloads": reports,
        "paired_comparisons": paired,
    }
    (res_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Compact CSV summary (both original and leakage_filtered)
    rows = [["workload", "split_mode", "estimator", "n", "median", "geo_mean", "mean", "p90", "p95", "p99", "max", "under_rate", "over_rate"]]
    for w, rep in reports.items():
        for mode in ("original", "leakage_filtered"):
            ov = rep[mode]["overall"]
            for est_name in ("postgres", "mscn_s1", "attn_s1"):
                m = ov[est_name]
                if m["n"] == 0:
                    continue
                rows.append([
                    w, mode, est_name, m["n"], m["median"], m["geo_mean"], m["mean"],
                    m["p90"], m["p95"], m["p99"], m["max"], m["under_rate"], m["over_rate"],
                ])
    with open(res_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    _plot_leakage_effect(reports, res_dir / "figures")
    print(f"\nSaved Branch 01 results to {res_dir}", flush=True)
    return summary_payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    add_pg_args(ap)
    args = ap.parse_args(argv)
    run_branch01_eval(pg_config_from_args(args), device=args.device)


if __name__ == "__main__":
    main()
