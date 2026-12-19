"""Branch 03 evaluation: independence, pairwise fanout, and hybrid statistical estimators."""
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
from lca.db.predict import DEFAULT_ATTN_CKPT
from lca.db.samples import SampleStore
from lca.research import (
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    TRAIN_MAX_CARDINALITY,
)
from lca.research.canonicalize import canonicalize_parsed, load_train_val_signatures
from lca.research.fanout import (
    StatisticalFanoutEstimator,
    extract_join_statistics_from_training,
    hybrid_combine,
)
from lca.research.metrics import (
    aggregate_seed_dicts,
    compute_qerror,
    error_direction,
    paired_bootstrap_comparison,
    qerror_metrics,
    signed_log_error,
    summarize_per_query_records,
)
from lca.research.runner import make_postgres_estimator, predict_tensors
from lca.research.workloads import load_workload_queries, verify_frozen_workloads

BRANCH_ID = "03-statistical-fanout"

EVAL_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "independent_dev",
    "independent_dev_zero",
)


def reproduce_preliminary_targets(sample_store: SampleStore, stats) -> dict[str, Any]:
    """Independently reproduce exploratory targets using existing seed42 samples & legacy seed1 attn checkpoint."""
    pairwise = StatisticalFanoutEstimator(stats, mode="pairwise", empty_alpha=0.5)
    dev = torch.device("cpu")
    model, schema, _ = load_checkpoint_model(DEFAULT_ATTN_CKPT, sample_store, dev)

    out: dict[str, Any] = {}
    for w in ("scale", "job-light"):
        queries = load_workload_queries(w)
        parsed = [parse_sql(q["raw_sql"]) for q in queries]
        bms = [generate_bitmaps_for_parsed(pq, sample_store) for pq in parsed]
        tensors = encode_parsed_queries(parsed, bms, schema)
        pred_norm = predict_tensors(model, tensors, 512, dev)
        attn_cards = unnormalize_cardinality(pred_norm, schema.min_val, schema.max_val)

        stat_batch = pairwise.estimate_batch([pq.tables for pq in parsed], bms)
        n_joins = np.array([pq.num_joins for pq in parsed])
        hybrid_cards, used_stat = hybrid_combine(
            stat_batch["cardinality"], attn_cards, n_joins, stat_batch["used_empty_fallback"]
        )
        actuals = np.array([int(q["actual"]) for q in queries], dtype=np.float64)

        w_res = {}
        for j in (3, 4):
            mask = n_joins == j
            q_attn = np.maximum(attn_cards[mask] / actuals[mask], actuals[mask] / attn_cards[mask])
            q_pair = np.maximum(stat_batch["cardinality"][mask] / actuals[mask], actuals[mask] / stat_batch["cardinality"][mask])
            q_hyb = np.maximum(hybrid_cards[mask] / actuals[mask], actuals[mask] / hybrid_cards[mask])
            w_res[f"{j}_joins"] = {
                "n": int(mask.sum()),
                "hybrid_stat_used_count": int(used_stat[mask].sum()),
                "attn_s1_legacy_p95": round(float(np.percentile(q_attn, 95)), 2),
                "stat_pairwise_p95": round(float(np.percentile(q_pair, 95)), 2),
                "stat_hybrid_p95": round(float(np.percentile(q_hyb, 95)), 2),
            }
        out[w] = w_res
    return out


def _plot_branch03(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "--", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    series = [
        ("postgres", "PostgreSQL 16", "#2c7fb8", "o", "--"),
        ("attn-stable", "AttentionMSCN", "#e67e22", "^", "-."),
        ("stat_indep", "Stat-Independence", "#7570b3", "v", ":"),
        ("stat_pairwise", "Stat-Pairwise", "#1b9e77", "s", "--"),
        ("stat_hybrid", "Hybrid (Pairwise+Attn)", "#d95f02", "D", "-"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    for ax, w, title in zip(
        axes,
        ("scale", "independent_dev"),
        ("(a) scale (leakage-filtered): P95 by join count", "(b) independent_dev: P95 by join count"),
    ):
        bj = summary["workloads"][w]["leakage_filtered"]["by_joins"]
        ks = sorted(bj.keys(), key=int)
        xs = [int(k) for k in ks]
        for key, lbl, col, mk, ls in series:
            ys = [bj[k][key]["p95"]["mean"] for k in ks]
            ax.plot(xs, ys, marker=mk, linestyle=ls, linewidth=2.0, markersize=6, color=col, label=lbl)
        ax.axvline(2.5, color="#444", linestyle=":", linewidth=1.2)
        ax.set_yscale("log")
        ax.set_xticks(xs, [f"{k}" for k in ks])
        ax.set(xlabel="Number of joins", ylabel="P95 Q-error (log scale)", title=title)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig_03_statistical_fanout.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def run_branch03(cfg: PGConfig, *, seeds: list[int] = [1, 2, 3], empty_alpha: float = 0.5) -> dict[str, Any]:
    verify_frozen_workloads()
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    stats = extract_join_statistics_from_training()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Independently reproduce preliminary targets using existing seed42 samples + legacy seed1 attn
    repro = reproduce_preliminary_targets(store, stats)
    print("=== Preliminary Reproduction Targets (seed42 samples + legacy seed1 AttentionMSCN) ===", flush=True)
    for w, d in repro.items():
        for jk, vals in d.items():
            print(
                f"  {w:10s} {jk:8s} (n={vals['n']:2d}, stat_used={vals['hybrid_stat_used_count']:2d}) | "
                f"Attn={vals['attn_s1_legacy_p95']:8.2f} | Pairwise={vals['stat_pairwise_p95']:8.2f} | Hybrid={vals['stat_hybrid_p95']:8.2f}",
                flush=True,
            )

    # 2. Sensitivity check for empty_alpha on independent_dev ONLY (strictly dev!)
    alpha_ablation = {}
    dev_queries = load_workload_queries("independent_dev")
    dev_parsed = [parse_sql(q["raw_sql"]) for q in dev_queries]
    dev_bms = [generate_bitmaps_for_parsed(pq, store) for pq in dev_parsed]
    dev_actuals = np.array([int(q["actual"]) for q in dev_queries], dtype=np.float64)
    for alpha in (0.1, 0.25, 0.5, 1.0):
        est = StatisticalFanoutEstimator(stats, mode="pairwise", empty_alpha=alpha)
        b = est.estimate_batch([pq.tables for pq in dev_parsed], dev_bms)
        q_all = np.maximum(b["cardinality"] / dev_actuals, dev_actuals / b["cardinality"])
        empty_m = b["used_empty_fallback"]
        alpha_ablation[str(alpha)] = {
            "overall": qerror_metrics(q_all),
            "empty_only": qerror_metrics(q_all[empty_m]),
            "non_empty_only": qerror_metrics(q_all[~empty_m]),
        }

    # 3. Full controlled evaluation across seeds 1, 2, 3 using Branch 02 trained checkpoints
    indep_est = StatisticalFanoutEstimator(stats, mode="independence", empty_alpha=empty_alpha)
    pair_est = StatisticalFanoutEstimator(stats, mode="pairwise", empty_alpha=empty_alpha)

    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    train_sigs, val_sigs = load_train_val_signatures()
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    run_dir = RESEARCH_RUNS_DIR / BRANCH_ID
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)

    estimators = ("postgres", "mscn-matched", "attn-stable", "stat_indep", "stat_pairwise", "stat_hybrid")
    per_seed_reports: dict[int, dict[str, Any]] = {s: {} for s in seeds}
    per_seed_records: dict[int, dict[str, list[dict[str, Any]]]] = {s: {} for s in seeds}
    coverage_report: dict[str, dict[str, Any]] = {}
    jl59_analysis: dict[str, Any] = {}

    # Preload Branch 02 models across all seeds
    loaded_models = {}
    for s in seeds:
        loaded_models[s] = {
            "mscn-matched": load_checkpoint_model(models_root / "mscn-matched" / f"seed{s}.pt", store, dev),
            "attn-stable": load_checkpoint_model(models_root / "attn-stable" / f"seed{s}.pt", store, dev),
        }

    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        for w in EVAL_WORKLOADS:
            queries = load_workload_queries(w)
            parsed = [parse_sql(q["raw_sql"]) for q in queries]
            canons = [canonicalize_parsed(pq) for pq in parsed]
            bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]
            tables_list = [pq.tables for pq in parsed]
            n_joins = np.array([pq.num_joins for pq in parsed])

            # PG predictions
            pg_est = make_postgres_estimator(conn, name="postgres", cache_path=pg_cache_dir / f"{w}.json")
            pg_preds = np.array(
                [max(float(pg_est.predict_single(pq, bm, {"query_id": q["query_id"]})[0]), 1.0)
                 for q, pq, bm in zip(queries, parsed, bms)],
                dtype=np.float64,
            )
            if pg_est.metadata and callable(pg_est.metadata.get("flush_cache")):
                pg_est.metadata["flush_cache"]()

            # Statistical estimators (deterministic, seed-independent)
            t0 = time.perf_counter()
            indep_batch = indep_est.estimate_batch(tables_list, bms)
            indep_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(queries))
            t0 = time.perf_counter()
            pair_batch = pair_est.estimate_batch(tables_list, bms)
            pair_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(queries))

            has_empty = pair_batch["used_empty_fallback"]
            coverage_report[w] = {
                "total": len(queries),
                "non_empty_count": int((~has_empty).sum()),
                "empty_fallback_count": int(has_empty.sum()),
                "non_empty_coverage": round(float((~has_empty).mean()), 4),
                "hybrid_stat_routed_count": int(((n_joins >= 3) & (~has_empty)).sum()),
                "hybrid_stat_routed_3plus_coverage": round(
                    float(((n_joins >= 3) & (~has_empty)).sum() / max(1, (n_joins >= 3).sum())), 4
                ),
                "stat_indep_mean_ms": round(indep_ms, 5),
                "stat_pairwise_mean_ms": round(pair_ms, 5),
            }

            # Encode once for Branch 02 neural checkpoints
            schema0 = loaded_models[seeds[0]]["attn-stable"][1]
            tensors = encode_parsed_queries(parsed, bms, schema0)

            for s in seeds:
                preds_map = {
                    "postgres": pg_preds,
                    "stat_indep": indep_batch["cardinality"],
                    "stat_pairwise": pair_batch["cardinality"],
                }
                for nm in ("mscn-matched", "attn-stable"):
                    m, sc, _ = loaded_models[s][nm]
                    pn = predict_tensors(m, tensors, 512, dev)
                    preds_map[nm] = unnormalize_cardinality(pn, sc.min_val, sc.max_val)

                hyb_cards, used_stat = hybrid_combine(
                    pair_batch["cardinality"], preds_map["attn-stable"], n_joins, has_empty
                )
                preds_map["stat_hybrid"] = hyb_cards

                recs = []
                for i, (q, pq, cq, bm) in enumerate(zip(queries, parsed, canons, bms)):
                    actual = int(q["actual"])
                    in_tr = cq.signature in train_sigs
                    in_va = cq.signature in val_sigs
                    matching = {tbl: int(bm[t_idx].sum()) for t_idx, tbl in enumerate(pq.tables)}
                    empty_tbls = [tbl for tbl, cnt in matching.items() if cnt == 0]
                    preds_i, qerrs_i, sqerrs_i, sles_i, dirs_i = {}, {}, {}, {}, {}
                    for en in estimators:
                        pv = float(preds_map[en][i])
                        preds_i[en] = round(pv, 4)
                        qe, sqe = compute_qerror(pv, actual)
                        qerrs_i[en] = round(float(qe), 4) if qe is not None else None
                        sqerrs_i[en] = round(float(sqe), 4)
                        sles_i[en] = round(signed_log_error(pv, actual), 6)
                        dirs_i[en] = error_direction(pv, actual)

                    recs.append(
                        {
                            "query_id": q["query_id"],
                            "raw_sql": q["raw_sql"],
                            "canonical_query": cq.canonical_sql,
                            "canonical_hash": cq.query_hash,
                            "workload": w,
                            "train_seed": {en: (s if en in ("mscn-matched", "attn-stable", "stat_hybrid") else None) for en in estimators},
                            "sample_seed": store.seed,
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
                            "hybrid_used_stat": bool(used_stat[i]),
                            "log_unfiltered_pairwise": round(float(pair_batch["log_unfiltered_join"][i]), 5),
                            "log_unfiltered_indep": round(float(indep_batch["log_unfiltered_join"][i]), 5),
                            "timings_ms": {},
                            "ground_truth_method": q.get("ground_truth_method", "benchmark_csv"),
                            "timed_out": bool(q.get("direct_timed_out", False)),
                            "in_train_90k": in_tr,
                            "in_val_10k": in_va,
                            "in_train_or_val": in_tr or in_va,
                        }
                    )

                jsonl_path = run_dir / f"seed{s}" / f"{w}.jsonl"
                jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with open(jsonl_path, "w", encoding="utf-8") as f:
                    for rec in recs:
                        f.write(json.dumps(rec) + "\n")

                clean_recs = [r for r in recs if not r["in_train_or_val"]]
                per_seed_reports[s][w] = {
                    "original": summarize_per_query_records(recs, estimators),
                    "leakage_filtered": summarize_per_query_records(clean_recs, estimators),
                }
                per_seed_records[s][w] = recs

                if w == "job-light" and s == seeds[0]:
                    # 1-based query #59 is index 58
                    jl59_analysis = recs[58]

    # Aggregate across seeds
    agg_workloads: dict[str, Any] = {}
    for w in EVAL_WORKLOADS:
        w_out = {}
        for mode in ("original", "leakage_filtered"):
            m_out: dict[str, Any] = {}
            m_out["overall"] = {
                en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["overall"][en] for s in seeds])
                for en in estimators
            }
            jkeys = list(per_seed_reports[seeds[0]][w][mode]["by_joins"].keys())
            m_out["by_joins"] = {
                jk: {
                    en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_joins"][jk][en] for s in seeds])
                    for en in estimators
                }
                for jk in jkeys
            }
            m_out["by_train_range"] = {
                rk: {
                    en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_train_range"][rk][en] for s in seeds])
                    for en in estimators
                }
                for rk in ("within_train_max", "beyond_train_max")
            }
            m_out["by_bitmap"] = {
                bk: {
                    en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_bitmap"][bk][en] for s in seeds])
                    for en in estimators
                }
                for bk in ("empty_bitmap", "non_empty_bitmap")
            }
            z0 = per_seed_reports[seeds[0]][w][mode]["zero_cardinality"]
            if z0["n"] > 0:
                m_out["zero_cardinality"] = {
                    "n": z0["n"],
                    "shifted_qerror": {
                        en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["zero_cardinality"]["shifted_qerror"][en] for s in seeds])
                        for en in estimators
                    },
                }
            w_out[mode] = m_out
        agg_workloads[w] = w_out

    # Paired bootstrap comparisons on clean positive queries
    paired = {}
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        paired[w] = {}
        clean_idx = [
            i for i, r in enumerate(per_seed_records[seeds[0]][w])
            if r["actual"] >= 1 and not r["in_train_or_val"]
        ]
        for a, b in (
            ("stat_pairwise", "stat_indep"),
            ("stat_pairwise", "attn-stable"),
            ("stat_hybrid", "attn-stable"),
            ("stat_hybrid", "mscn-matched"),
            ("stat_hybrid", "postgres"),
        ):
            qa = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][a]) for s in seeds]))) for i in clean_idx]
            qb = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][b]) for s in seeds]))) for i in clean_idx]
            paired[w][f"{a}__vs__{b}"] = paired_bootstrap_comparison(qa, qb, n_bootstrap=2000, seed=42)

    summary = {
        "branch_id": BRANCH_ID,
        "seeds": seeds,
        "empty_alpha": empty_alpha,
        "join_statistics": stats.to_dict(),
        "preliminary_reproduction": repro,
        "empty_alpha_dev_ablation": alpha_ablation,
        "coverage": coverage_report,
        "job_light_q59_seed1": jl59_analysis,
        "workloads": agg_workloads,
        "paired_comparisons_clean": paired,
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact CSV
    rows = [["workload", "mode", "estimator", "med_mean", "geo_mean", "p95_mean", "p95_std", "p99_mean", "under_rate"]]
    for w in EVAL_WORKLOADS:
        if w.endswith("_zero"):
            continue
        for mode in ("original", "leakage_filtered"):
            for en in estimators:
                o = agg_workloads[w][mode]["overall"][en]
                rows.append([
                    w, mode, en, o["median"]["mean"], o["geo_mean"]["mean"],
                    o["p95"]["mean"], o["p95"]["std"], o["p99"]["mean"], o["under_rate"]["mean"],
                ])
    with open(res_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    _plot_branch03(summary, res_dir / "figures")

    print("\n=== Branch 03 Statistical Fanout Summary (leakage-filtered P95, mean ± std) ===", flush=True)
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        print(f"\n[{w}] (non-empty coverage={coverage_report[w]['non_empty_coverage']*100:.1f}%)", flush=True)
        for en in estimators:
            o = agg_workloads[w]["leakage_filtered"]["overall"][en]
            print(
                f"  {en:15s} | med={o['median']['mean']:6.2f} | geo={o['geo_mean']['mean']:6.2f} | "
                f"p95={o['p95']['mean']:8.2f}±{o['p95']['std']:5.2f} | p99={o['p99']['mean']:9.2f}",
                flush=True,
            )
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--empty-alpha", type=float, default=0.5)
    add_pg_args(ap)
    args = ap.parse_args(argv)
    run_branch03(pg_config_from_args(args), seeds=args.seeds, empty_alpha=args.empty_alpha)


if __name__ == "__main__":
    main()
