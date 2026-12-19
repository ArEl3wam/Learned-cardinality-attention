"""Branch 02: Controlled 3-seed baseline training, loss/ceiling ablations, and evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lca.db import DEFAULT_SAMPLES_DIR, PGConfig, add_pg_args, connect_pg, pg_config_from_args
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed, unnormalize_cardinality
from lca.db.dataset import load_checkpoint_model
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.research import (
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    TRAIN_MAX_CARDINALITY,
)
from lca.research.canonicalize import canonicalize_parsed, load_train_val_signatures
from lca.research.metrics import (
    aggregate_seed_dicts,
    compute_qerror,
    error_direction,
    paired_bootstrap_comparison,
    signed_log_error,
    summarize_per_query_records,
)
from lca.research.runner import (
    EstimatorSpec,
    make_postgres_estimator,
    predict_tensors,
    train_and_save_experiment,
    write_experiment_manifest,
)
from lca.research.workloads import load_workload_queries, verify_frozen_workloads

BRANCH_ID = "02-controlled-baselines"

BASELINE_EXPERIMENTS: tuple[str, ...] = (
    "mscn-stable",
    "mscn-matched",
    "attn-stable",
    "attn-logmse",
    "attn-unbounded",
    "attn-qerror-unbounded",
    "mscn-matched-logmse",
    "mscn-matched-unbounded",
)

EVAL_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "independent_dev",
    "independent_dev_zero",
)


def evaluate_models_batched(
    workload_name: str,
    model_ckpts: dict[str, Path],
    sample_store: SampleStore,
    pg_est: EstimatorSpec,
    device: torch.device,
    *,
    jsonl_path: Path | None = None,
    train_sigs: dict[tuple, list[int]] | None = None,
    val_sigs: dict[tuple, list[int]] | None = None,
    batch_size: int = 512,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Evaluate PostgreSQL + any number of checkpoints on a workload using exact batched forward passes."""
    if train_sigs is None or val_sigs is None:
        train_sigs, val_sigs = load_train_val_signatures()
    queries = load_workload_queries(workload_name)
    parsed_list = [parse_sql(q["raw_sql"]) for q in queries]
    canon_list = [canonicalize_parsed(pq) for pq in parsed_list]
    bitmaps_list = [generate_bitmaps_for_parsed(pq, sample_store) for pq in parsed_list]

    # PostgreSQL predictions (cached from Branch 01 or fresh)
    pg_preds: list[float] = []
    for q, pq, bm in zip(queries, parsed_list, bitmaps_list):
        est_val, _ = pg_est.predict_single(pq, bm, {"query_id": q["query_id"]})
        pg_preds.append(max(float(est_val), 1.0))
    if pg_est.metadata and callable(pg_est.metadata.get("flush_cache")):
        pg_est.metadata["flush_cache"]()

    all_preds: dict[str, np.ndarray] = {"postgres": np.asarray(pg_preds, dtype=np.float64)}
    model_info: dict[str, dict[str, Any]] = {"postgres": {"params": 0, "seed": None}}

    # Load and run each neural checkpoint
    cached_encoded: dict[tuple, tuple[torch.Tensor, ...]] = {}
    for est_name, ckpt_path in model_ckpts.items():
        model, schema, meta = load_checkpoint_model(ckpt_path, sample_store, device)
        key = (schema.feats, schema.min_val, schema.max_val)
        if key not in cached_encoded:
            cached_encoded[key] = encode_parsed_queries(parsed_list, bitmaps_list, schema)
        tensors = cached_encoded[key]
        pred_norm = predict_tensors(model, tensors, batch_size, device)
        pred_cards = unnormalize_cardinality(pred_norm, schema.min_val, schema.max_val)
        all_preds[est_name] = pred_cards
        model_info[est_name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "seed": meta.get("seed"),
            "best_epoch": meta.get("best_epoch"),
            "train_seconds": meta.get("train_seconds"),
            "config": meta.get("config"),
            "max_pred": float(pred_cards.max()),
            "num_preds_above_train_max": int(np.sum(pred_cards > TRAIN_MAX_CARDINALITY)),
        }

    est_names = list(all_preds.keys())
    seed_map = {k: v["seed"] for k, v in model_info.items()}
    records: list[dict[str, Any]] = []
    for i, (q, pq, cq, bm) in enumerate(zip(queries, parsed_list, canon_list, bitmaps_list)):
        actual = int(q["actual"])
        in_tr = cq.signature in train_sigs
        in_va = cq.signature in val_sigs
        matching = {tbl: int(bm[t_idx].sum()) for t_idx, tbl in enumerate(pq.tables)}
        empty_tbls = [tbl for tbl, cnt in matching.items() if cnt == 0]
        preds_i, qerrs_i, sqerrs_i, sles_i, dirs_i = {}, {}, {}, {}, {}
        for en in est_names:
            pv = float(all_preds[en][i])
            preds_i[en] = round(pv, 4)
            qe, sqe = compute_qerror(pv, actual)
            qerrs_i[en] = round(float(qe), 4) if qe is not None else None
            sqerrs_i[en] = round(float(sqe), 4)
            sles_i[en] = round(signed_log_error(pv, actual), 6)
            dirs_i[en] = error_direction(pv, actual)

        records.append(
            {
                "query_id": q["query_id"],
                "raw_sql": q["raw_sql"],
                "canonical_query": cq.canonical_sql,
                "canonical_hash": cq.query_hash,
                "workload": workload_name,
                "train_seed": seed_map,
                "sample_seed": sample_store.seed,
                "actual": actual,
                "predictions": preds_i,
                "qerrors": qerrs_i,
                "shifted_qerrors": sqerrs_i,
                "signed_log_errors": sles_i,
                "error_directions": dirs_i,
                "num_joins": pq.num_joins,
                "num_tables": len(pq.tables),
                "num_predicates": pq.num_predicates,
                "matching_samples": matching,
                "empty_bitmap_tables": empty_tbls,
                "any_empty_bitmap": len(empty_tbls) > 0,
                "timings_ms": {},
                "ground_truth_method": q.get("ground_truth_method", "benchmark_csv"),
                "timed_out": bool(q.get("direct_timed_out", False)),
                "in_train_90k": in_tr,
                "in_val_10k": in_va,
                "in_train_or_val": in_tr or in_va,
            }
        )

    if jsonl_path is not None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    clean_records = [r for r in records if not r["in_train_or_val"]]
    report = {
        "workload": workload_name,
        "total_queries": len(records),
        "overlap_train_or_val": len(records) - len(clean_records),
        "original": summarize_per_query_records(records, est_names),
        "leakage_filtered": summarize_per_query_records(clean_records, est_names),
    }
    return report, records, model_info


def _plot_branch02(agg_summary: dict[str, Any], out_dir: Path) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "--", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    models_plot = [
        ("postgres", "PG 16", "#2c7fb8"),
        ("mscn-stable", "MSCN-stable\n(658k)", "#6c757d"),
        ("mscn-matched", "MSCN-matched\n(1.19M)", "#495057"),
        ("attn-stable", "Attn-stable\n(1.19M)", "#e67e22"),
        ("attn-logmse", "Attn-logmse\n(sig)", "#d95f02"),
        ("attn-unbounded", "Attn-unb\n(logmse)", "#1b9e77"),
        ("attn-qerror-unbounded", "Attn-unb\n(qerror)", "#7570b3"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))

    # Panel (a): Leakage-filtered P95 across scale, job-light, independent_dev
    ax = axes[0]
    ws = ["scale", "job-light", "independent_dev"]
    x = np.arange(len(ws))
    w_bar = 0.11
    for idx, (m, lbl, col) in enumerate(models_plot):
        means = [agg_summary["workloads"][w]["leakage_filtered"]["overall"][m]["p95"]["mean"] for w in ws]
        stds = [agg_summary["workloads"][w]["leakage_filtered"]["overall"][m]["p95"]["std"] or 0.0 for w in ws]
        offset = (idx - (len(models_plot) - 1) / 2.0) * w_bar
        ax.bar(x + offset, means, w_bar, yerr=stds, capsize=2, label=lbl, color=col, alpha=0.92)
    ax.set_yscale("log")
    ax.set_xticks(x, ["scale (clean, n=319)", "job-light (clean, n=60)", "independent_dev (n=250)"])
    ax.set(ylabel="P95 Q-error (log scale, mean ± std)", title="(a) Controlled baselines: leakage-filtered P95 Q-error")
    ax.legend(loc="upper left", fontsize=7.5, ncol=2, framealpha=0.92)

    # Panel (b): Within vs Beyond train_max (460.5M) on scale & independent_dev
    ax = axes[1]
    groups = [
        ("scale", "within_train_max", "scale\n<=460.5M"),
        ("scale", "beyond_train_max", "scale\n>460.5M"),
        ("independent_dev", "within_train_max", "ind_dev\n<=460.5M"),
        ("independent_dev", "beyond_train_max", "ind_dev\n>460.5M"),
    ]
    x2 = np.arange(len(groups))
    for idx, (m, lbl, col) in enumerate(models_plot):
        means = [agg_summary["workloads"][w]["leakage_filtered"]["by_train_range"][rng_k][m]["p95"]["mean"] for w, rng_k, _ in groups]
        stds = [agg_summary["workloads"][w]["leakage_filtered"]["by_train_range"][rng_k][m]["p95"]["std"] or 0.0 for w, rng_k, _ in groups]
        offset = (idx - (len(models_plot) - 1) / 2.0) * w_bar
        ax.bar(x2 + offset, means, w_bar, yerr=stds, capsize=2, label=lbl, color=col, alpha=0.92)
    ax.set_yscale("log")
    ax.set_xticks(x2, [g[2] for g in groups])
    ax.set(ylabel="P95 Q-error (log scale, mean ± std)", title="(b) Training ceiling split: within vs beyond 460.5M")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig_02_controlled_baselines.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def run_branch02(
    cfg: PGConfig,
    *,
    seeds: list[int] = [1, 2, 3],
    smoke: bool = False,
    force_train: bool = False,
) -> dict[str, Any]:
    verify_frozen_workloads()
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if smoke:
        print("=== Running Branch 02 Smoke Test (queries=3000, epochs=2, seed=1) ===", flush=True)
        for exp in BASELINE_EXPERIMENTS:
            train_and_save_experiment(
                exp,
                seeds=[1],
                overrides=["queries=3000", "epochs=2"],
                save_as=f"_smoke_{exp}",
                force=True,
            )
        print("All 8 baseline configs passed smoke test cleanly!", flush=True)
        return {"smoke": True}

    # 1. Train all 8 baseline configurations across seeds 1, 2, 3
    t_all = time.time()
    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    ckpt_grid: dict[str, dict[int, Path]] = {}
    for exp in BASELINE_EXPERIMENTS:
        paths = train_and_save_experiment(
            exp,
            seeds=seeds,
            models_dir=models_root,
            force=force_train,
        )
        ckpt_grid[exp] = {s: p for s, p in zip(seeds, paths)}
    print(f"\nCompleted all baseline trainings in {(time.time() - t_all) / 60:.1f} min.", flush=True)

    # 2. Evaluate all models across seeds 1, 2, 3 on all non-test evaluation workloads
    train_sigs, val_sigs = load_train_val_signatures()
    run_dir = RESEARCH_RUNS_DIR / BRANCH_ID
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)

    per_seed_reports: dict[int, dict[str, Any]] = {}
    per_seed_records: dict[int, dict[str, list[dict[str, Any]]]] = {}
    model_metadata: dict[str, dict[str, Any]] = {}
    extrapolation_stats: dict[str, dict[str, Any]] = {}

    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        for seed in seeds:
            per_seed_reports[seed] = {}
            per_seed_records[seed] = {}
            ckpts_for_seed = {exp: ckpt_grid[exp][seed] for exp in BASELINE_EXPERIMENTS}
            for w in EVAL_WORKLOADS:
                pg_est = make_postgres_estimator(conn, name="postgres", cache_path=pg_cache_dir / f"{w}.json")
                rep, recs, info = evaluate_models_batched(
                    w,
                    ckpts_for_seed,
                    store,
                    pg_est,
                    dev,
                    jsonl_path=run_dir / f"seed{seed}" / f"{w}.jsonl",
                    train_sigs=train_sigs,
                    val_sigs=val_sigs,
                )
                per_seed_reports[seed][w] = rep
                per_seed_records[seed][w] = recs
                for en, mi in info.items():
                    model_metadata.setdefault(en, {"params": mi["params"], "train_seconds_by_seed": {}, "best_epoch_by_seed": {}})
                    if en != "postgres":
                        model_metadata[en]["train_seconds_by_seed"][str(seed)] = mi["train_seconds"]
                        model_metadata[en]["best_epoch_by_seed"][str(seed)] = mi["best_epoch"]
                        extrapolation_stats.setdefault(w, {}).setdefault(en, {})[str(seed)] = {
                            "max_pred": mi["max_pred"],
                            "num_preds_above_train_max": mi["num_preds_above_train_max"],
                        }

    # 3. Aggregate mean ± std across seeds for every workload, mode, and grouping
    all_estimators = ("postgres", *BASELINE_EXPERIMENTS)
    agg_workloads: dict[str, Any] = {}
    for w in EVAL_WORKLOADS:
        w_out: dict[str, Any] = {
            "total_queries": per_seed_reports[seeds[0]][w]["total_queries"],
            "overlap_train_or_val": per_seed_reports[seeds[0]][w]["overlap_train_or_val"],
        }
        for mode in ("original", "leakage_filtered"):
            m_out: dict[str, Any] = {}
            # overall
            m_out["overall"] = {
                en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["overall"][en] for s in seeds])
                for en in all_estimators
            }
            # by_joins
            join_keys = list(per_seed_reports[seeds[0]][w][mode]["by_joins"].keys())
            m_out["by_joins"] = {
                jk: {
                    en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_joins"][jk][en] for s in seeds])
                    for en in all_estimators
                }
                for jk in join_keys
            }
            # by_train_range
            m_out["by_train_range"] = {
                rk: {
                    en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_train_range"][rk][en] for s in seeds])
                    for en in all_estimators
                }
                for rk in ("within_train_max", "beyond_train_max")
            }
            # by_bitmap
            m_out["by_bitmap"] = {
                bk: {
                    en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_bitmap"][bk][en] for s in seeds])
                    for en in all_estimators
                }
                for bk in ("empty_bitmap", "non_empty_bitmap")
            }
            # zero_cardinality
            z0 = per_seed_reports[seeds[0]][w][mode]["zero_cardinality"]
            if z0["n"] > 0:
                m_out["zero_cardinality"] = {
                    "n": z0["n"],
                    "shifted_qerror": {
                        en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["zero_cardinality"]["shifted_qerror"][en] for s in seeds])
                        for en in all_estimators
                    },
                }
            w_out[mode] = m_out
        agg_workloads[w] = w_out

    # 4. Paired bootstrap comparisons (using seed-averaged log predictions -> per-query ensemble OR seed1/mean q-error per query)
    # Using per-query geometric-mean Q-error across seeds (equivalently mean log Q-error per query) for clean paired tests
    paired_comparisons: dict[str, Any] = {}
    compare_pairs = [
        ("attn-stable", "mscn-matched"),
        ("attn-stable", "mscn-stable"),
        ("mscn-matched", "mscn-stable"),
        ("attn-logmse", "attn-stable"),
        ("attn-unbounded", "attn-logmse"),
        ("attn-qerror-unbounded", "attn-stable"),
        ("mscn-matched-unbounded", "mscn-matched-logmse"),
        ("attn-unbounded", "mscn-matched-unbounded"),
        ("attn-stable", "postgres"),
    ]
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        paired_comparisons[w] = {}
        for m_a, m_b in compare_pairs:
            # Pair on clean positive queries using geometric mean of Q-error across the 3 seeds per query
            clean_idx = [
                i for i, r in enumerate(per_seed_records[seeds[0]][w])
                if r["actual"] >= 1 and not r["in_train_or_val"]
            ]
            qa = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][m_a]) for s in seeds]))) for i in clean_idx]
            qb = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][m_b]) for s in seeds]))) for i in clean_idx]
            paired_comparisons[w][f"{m_a}__vs__{m_b}"] = paired_bootstrap_comparison(qa, qb, n_bootstrap=2000, seed=42)

    # Parameter counts & mean training times
    for en, mi in model_metadata.items():
        if mi["train_seconds_by_seed"]:
            vals = list(mi["train_seconds_by_seed"].values())
            mi["mean_train_seconds"] = round(float(np.mean(vals)), 2)

    summary = {
        "branch_id": BRANCH_ID,
        "seeds": seeds,
        "sample_seed": store.seed,
        "sample_fingerprint": store.fingerprint,
        "models": model_metadata,
        "extrapolation_above_train_max": extrapolation_stats,
        "workloads": agg_workloads,
        "paired_comparisons_clean": paired_comparisons,
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact CSV
    csv_rows = [
        ["workload", "mode", "estimator", "params", "med_mean", "med_std", "geo_mean", "geo_std", "p95_mean", "p95_std", "p99_mean", "p99_std", "mean_mean", "under_rate"]
    ]
    for w in EVAL_WORKLOADS:
        if w.endswith("_zero"):
            continue
        for mode in ("original", "leakage_filtered"):
            for en in all_estimators:
                o = agg_workloads[w][mode]["overall"][en]
                csv_rows.append([
                    w, mode, en, model_metadata[en]["params"],
                    o["median"]["mean"], o["median"]["std"],
                    o["geo_mean"]["mean"], o["geo_mean"]["std"],
                    o["p95"]["mean"], o["p95"]["std"],
                    o["p99"]["mean"], o["p99"]["std"],
                    o["mean"]["mean"], o["under_rate"]["mean"],
                ])
    with open(res_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)

    _plot_branch02(summary, res_dir / "figures")

    # Print concise summary table
    print("\n=== Branch 02 Controlled Baselines (mean ± std across seeds 1,2,3 | leakage-filtered P95) ===", flush=True)
    print(f"{'Model':24s} {'Params':>9s} {'Train(s)':>9s} {'synth p95':>14s} {'scale(c) p95':>16s} {'jl(c) p95':>16s} {'ind_dev p95':>16s}", flush=True)
    for en in all_estimators:
        p = model_metadata[en]["params"]
        ts = model_metadata[en].get("mean_train_seconds", 0.0)
        def _f(w):
            d = agg_workloads[w]["leakage_filtered"]["overall"][en]["p95"]
            return f"{d['mean']:.2f}±{d['std']:.2f}"
        print(f"{en:24s} {p:9,d} {ts:9.1f} {_f('synthetic'):>14s} {_f('scale'):>16s} {_f('job-light'):>16s} {_f('independent_dev'):>16s}", flush=True)

    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-train", action="store_true")
    add_pg_args(ap)
    args = ap.parse_args(argv)
    run_branch02(pg_config_from_args(args), seeds=args.seeds, smoke=args.smoke, force_train=args.force_train)


if __name__ == "__main__":
    main()
