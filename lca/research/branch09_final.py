"""Branch 09: Final controlled 3-seed evaluation (E0-E12 + controls), failure analysis, and runtime benchmarks.

Evaluates all 21 estimators across 3 seeds on `synthetic`, `scale`, `job-light`,
`independent_dev`, `independent_dev_zero`, `independent_test` (n=1,000), and
`independent_test_zero` (n=50). (Note: Branch 01 previously evaluated 3 baseline
estimators on `independent_test` and `independent_test_zero`; see Branch 10 audit.)
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lca.config import ROOT
from lca.data import Schema, _build_schema, _read_csv
from lca.db import (
    DEFAULT_SAMPLES_DIR,
    PGConfig,
    add_pg_args,
    connect_pg,
    pg_config_from_args,
)
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed, unnormalize_cardinality
from lca.db.dataset import load_checkpoint_model
from lca.db.parser import ParsedQuery, parse_sql
from lca.db.predict import estimate_pg_cardinality
from lca.db.samples import SampleStore
from lca.db.setup import _grouped_star_count_sql
from lca.research import (
    ADAPTIVE_SAMPLES_DIR,
    MANIFESTS_DIR,
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    TRAIN_MAX_CARDINALITY,
    TRAIN_SPLIT_SIZE,
)
from lca.research.adaptive_sampling import (
    NestedSampleStore,
    encode_with_adaptive_features,
    evaluate_adaptive_query,
)
from lca.research.branch04_structural import load_structural_checkpoint
from lca.research.branch05_adaptive import load_adaptive_checkpoint
from lca.research.branch06_relational import load_relational_checkpoint
from lca.research.branch07_residual import load_residual_checkpoint, predict_residual_ckpt
from lca.research.canonicalize import canonicalize_parsed, load_train_val_signatures
from lca.research.combined import (
    encode_combined_batch,
    estimate_stat_batch_flexible,
    extract_adaptive_detailed,
    load_combined_checkpoint,
    predict_combined_loaded,
)
from lca.research.counterfactuals import (
    build_incremental_join_chain,
    build_predicate_counterfactuals,
    build_single_table_queries,
    build_unfiltered_join_sql,
)
from lca.research.fanout import (
    StatisticalFanoutEstimator,
    extract_join_statistics_from_training,
    hybrid_combine,
)
from lca.research.metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_PERMUTATIONS,
    aggregate_seed_dicts,
    annotate_family_multiple_comparisons,
    compute_qerror,
    error_direction,
    paired_bootstrap_comparison,
    qerror_metrics,
    signed_log_error,
    summarize_per_query_records,
    timing_metrics,
)
from lca.research.relational_attention import build_relation_batch, build_relation_matrix
from lca.research.residual import build_stat_context_features, invert_residual_prediction
from lca.research.runner import git_metadata, make_postgres_estimator, predict_tensors
from lca.research.structural_features import encode_with_structural_features
from lca.research.workloads import compute_workload_fingerprint, load_workload_queries, verify_frozen_workloads

BRANCH_ID = "09-final-evaluation"

ALL_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "independent_dev",
    "independent_dev_zero",
    "independent_test",
    "independent_test_zero",
)

POSITIVE_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "independent_dev",
    "independent_test",
)

# Full ordered experiment matrix: minimum required E0-E12 plus fair scientific controls
EXPERIMENT_MATRIX: tuple[tuple[str, str, str, str], ...] = (
    # (eval_key, short_label, family, ckpt_folder_or_mode)
    ("E0_postgres", "E0: PostgreSQL 16", "postgres", "postgres"),
    ("E1_mscn_stable", "E1: MSCN-stable", "base", "mscn-stable"),
    ("E2_mscn_matched", "E2: MSCN-matched", "base", "mscn-matched"),
    ("E3_attn_stable", "E3: AttentionMSCN-stable", "base", "attn-stable"),
    ("E3b_attn_unbounded", "E3b: Attn-unbounded (ctrl)", "base", "attn-unbounded"),
    ("E4_stat_pairwise", "E4: Statistical fanout", "stat", "pairwise"),
    ("E4b_stat_indep", "E4b: Statistical indep (ctrl)", "stat", "independence"),
    ("E5_stat_hybrid", "E5: Statistical hybrid", "hybrid", "E3_attn_stable"),
    ("E6_mscn_struct", "E6: MSCN + structural", "struct", "mscn-struct"),
    ("E6b_mscn_matched_struct", "E6b: MSCN-M + structural (ctrl)", "struct", "mscn-matched-struct"),
    ("E7_attn_struct", "E7: Attn + structural", "struct", "attn-struct"),
    ("E8_attn_adaptive", "E8: Attn + adaptive", "adaptive", "attn-adaptive"),
    ("E8b_mscn_adaptive", "E8b: MSCN + adaptive (ctrl)", "adaptive", "mscn-adaptive"),
    ("E9_attn_relbias", "E9: Relational Attn (bias)", "relational", "attn-relbias"),
    ("E9b_attn_relmask", "E9b: Relational Attn (mask ctrl)", "relational", "attn-relmask"),
    ("E10_mscn_residual", "E10: MSCN + residual fanout", "residual", "mscn-residual"),
    ("E10b_mscn_matched_residual", "E10b: MSCN-M + residual (ctrl)", "residual", "mscn-matched-residual"),
    ("E11_attn_residual", "E11: Attn + residual fanout", "residual", "attn-residual"),
    ("E12_comb_attn", "E12: Best Combined (Attn)", "combined", "comb-res-adapt"),
    ("E12b_comb_mscn", "E12b: Combined MSCN-M (ctrl)", "combined", "comb-mscn-res-adapt"),
    ("E12c_comb_all5", "E12c: Combined All-5 (ctrl)", "combined", "comb-all-5"),
)

MAJOR_ARCHS_WORST20: tuple[str, ...] = (
    "E0_postgres",
    "E2_mscn_matched",
    "E3_attn_stable",
    "E4_stat_pairwise",
    "E5_stat_hybrid",
    "E8_attn_adaptive",
    "E10_mscn_residual",
    "E11_attn_residual",
    "E12_comb_attn",
    "E12b_comb_mscn",
)


def _extract_standard_attn_weights(
    model: torch.nn.Module,
    base6: tuple[torch.Tensor, ...],
) -> np.ndarray:
    """Extract [heads, L, L] attention weights from standard AttentionMSCN / ResidualAttentionMSCN."""
    s, p, j, sm, pm, jm = base6
    with torch.no_grad():
        (_, _, _), x, pad_mask = model._encode_tokens(s, p, j, sm, pm, jm)
        layer = model.encoder.layers[0]
        xn = layer.norm1(x)
        _, w = layer.self_attn(
            xn, xn, xn,
            key_padding_mask=pad_mask,
            need_weights=True,
            average_attn_weights=False,
        )
    return w[0].detach().cpu().numpy()


def _predict_single_family_batch(
    family: str,
    folder: str,
    seed: int,
    parsed: Sequence[ParsedQuery],
    bms: Sequence[np.ndarray],
    w_afeats: Sequence[np.ndarray],
    base6: tuple[torch.Tensor, ...],
    rel_t: torch.Tensor,
    store: SampleStore,
    nested_store: NestedSampleStore,
    models_root: Path,
    dev: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run batched prediction for one trained model checkpoint on one workload."""
    ckpt = models_root / folder / f"seed{seed}.pt"
    tables_list = [pq.tables for pq in parsed]
    joins_list = [pq.joins for pq in parsed]
    preds_list = [pq.predicates for pq in parsed]

    if family == "base":
        m, sc, meta = load_checkpoint_model(ckpt, store, dev)
        preds = unnormalize_cardinality(predict_tensors(m, base6, 512, dev), sc.min_val, sc.max_val)
        return preds, {"params": sum(p.numel() for p in m.parameters()), "train_seconds": meta.get("train_seconds"), "best_epoch": meta.get("best_epoch")}

    if family == "struct":
        m, sc, norm, meta = load_structural_checkpoint(ckpt, store, dev)
        tensors = encode_with_structural_features(tables_list, joins_list, preds_list, bms, sc, store, norm)
        preds = unnormalize_cardinality(predict_tensors(m, tensors, 512, dev), sc.min_val, sc.max_val)
        return preds, {"params": sum(p.numel() for p in m.parameters()), "train_seconds": meta.get("train_seconds"), "best_epoch": meta.get("best_epoch")}

    if family == "adaptive":
        m, sc, norm, meta = load_adaptive_checkpoint(ckpt, nested_store, dev)
        tensors = encode_with_adaptive_features(tables_list, joins_list, preds_list, bms, w_afeats, sc, norm)
        preds = unnormalize_cardinality(predict_tensors(m, tensors, 512, dev), sc.min_val, sc.max_val)
        return preds, {"params": sum(p.numel() for p in m.parameters()), "train_seconds": meta.get("train_seconds"), "best_epoch": meta.get("best_epoch")}

    if family == "relational":
        m, sc, meta = load_relational_checkpoint(ckpt, store, dev)
        preds = unnormalize_cardinality(predict_tensors(m, (*base6, rel_t), 512, dev), sc.min_val, sc.max_val)
        return preds, {"params": sum(p.numel() for p in m.parameters()), "train_seconds": meta.get("train_seconds"), "best_epoch": meta.get("best_epoch")}

    if family == "residual":
        preds, _, info = predict_residual_ckpt(ckpt, parsed, bms, store, dev)
        return preds, {"params": info["params"], "train_seconds": info["train_seconds"], "best_epoch": info["best_epoch"]}

    if family == "combined":
        bundle = load_combined_checkpoint(ckpt, store, dev, nested_store=nested_store)
        preds, _ = predict_combined_loaded(bundle, parsed, store, dev, nested_store=nested_store, bitmaps_list=bms)
        meta = bundle["meta"]
        return preds, {"params": int(meta["params"]), "train_seconds": meta.get("train_seconds"), "best_epoch": meta.get("best_epoch")}

    raise ValueError(f"Unknown model family: {family!r}")


def run_final_evaluation(
    cfg: PGConfig,
    store: SampleStore,
    nested_store: NestedSampleStore,
    *,
    seeds: Sequence[int] = (1, 2, 3),
) -> tuple[dict[str, Any], dict[int, dict[str, list[dict[str, Any]]]]]:
    """Phase A: Controlled 3-seed evaluation of E0-E12 + controls across all 7 workloads."""
    print("\n======================================================================", flush=True)
    print("PHASE A: Final Controlled 3-Seed Evaluation (E0-E12 + Controls)", flush=True)
    print("======================================================================", flush=True)
    t_phase = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"

    # Verify every checkpoint exists before starting
    for key, _, fam, folder in EXPERIMENT_MATRIX:
        if fam in ("base", "struct", "adaptive", "relational", "residual", "combined"):
            for s in seeds:
                p = models_root / folder / f"seed{s}.pt"
                if not p.exists():
                    raise FileNotFoundError(f"Missing checkpoint for {key}: {p}")

    # Shared schema & join stats (training-only)
    tables_tr, joins_tr, preds_tr, labels_tr = _read_csv(ROOT / "data" / "train")
    schema = _build_schema(tables_tr, joins_tr, preds_tr, labels_tr)
    join_stats = extract_join_statistics_from_training()
    stat_pair = StatisticalFanoutEstimator(join_stats, mode="pairwise", empty_alpha=0.5)
    stat_indep = StatisticalFanoutEstimator(join_stats, mode="independence", empty_alpha=0.5)

    train_sigs, val_sigs = load_train_val_signatures()
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    run_dir = RESEARCH_RUNS_DIR / BRANCH_ID
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)

    est_keys = [x[0] for x in EXPERIMENT_MATRIX]
    per_seed_reports: dict[int, dict[str, Any]] = {s: {} for s in seeds}
    per_seed_records: dict[int, dict[str, list[dict[str, Any]]]] = {s: {} for s in seeds}
    model_meta: dict[str, dict[str, Any]] = {}
    extrap_stats: dict[str, dict[str, Any]] = {}

    base_1k_mb = round(nested_store.memory_bytes(1_000) / (1024 * 1024), 3)
    nested_100k_mb = round(nested_store.memory_bytes(100_000) / (1024 * 1024), 3)

    for key, label, fam, folder in EXPERIMENT_MATRIX:
        uses_adapt = fam in ("adaptive",) or (fam == "combined")
        uses_stat = fam in ("stat", "hybrid", "residual", "combined")
        model_meta[key] = {
            "label": label,
            "family": fam,
            "source": folder,
            "params": 0,
            "train_seconds_by_seed": {},
            "uses_adaptive_100k": uses_adapt,
            "uses_fanout_stats": uses_stat,
            "sample_ram_mb": 0.0 if fam == "postgres" else (nested_100k_mb if uses_adapt else base_1k_mb),
        }

    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        for w in ALL_WORKLOADS:
            t_w = time.time()
            queries = load_workload_queries(w)
            parsed = [parse_sql(q["raw_sql"]) for q in queries]
            canons = [canonicalize_parsed(pq) for pq in parsed]
            bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]
            tables_list = [pq.tables for pq in parsed]
            joins_list = [pq.joins for pq in parsed]
            preds_list = [pq.predicates for pq in parsed]
            n_joins = np.array([pq.num_joins for pq in parsed])

            # PostgreSQL (validated v2 cache per workload)
            pg_est = make_postgres_estimator(
                conn,
                name="E0_postgres",
                cache_path=pg_cache_dir / f"{w}.json",
                workload_name=w,
                workload_fingerprint=compute_workload_fingerprint(queries),
            )
            pg_preds = np.array(
                [max(float(pg_est.predict_single(pq, bm, {"query_id": q["query_id"], "canonical_query": cq})[0]), 1.0)
                 for q, pq, cq, bm in zip(queries, parsed, canons, bms)],
                dtype=np.float64,
            )
            if pg_est.metadata and callable(pg_est.metadata.get("flush_cache")):
                pg_est.metadata["flush_cache"]()

            # Shared feature encodings for this workload
            base6 = encode_parsed_queries(parsed, bms, schema)
            mt, mp, mj = base6[0].shape[1], base6[1].shape[1], base6[2].shape[1]
            rel_t = build_relation_batch(tables_list, preds_list, joins_list, mt, mp, mj)
            _, w_afeats, w_rcnts, w_sused, _ = extract_adaptive_detailed(
                tables_list, preds_list, nested_store, threshold=0, max_tier=100_000
            )
            st_pair_batch = stat_pair.estimate_batch(tables_list, bms)
            st_indep_batch = stat_indep.estimate_batch(tables_list, bms)

            for s in seeds:
                preds_map: dict[str, np.ndarray] = {
                    "E0_postgres": pg_preds,
                    "E4_stat_pairwise": st_pair_batch["cardinality"],
                    "E4b_stat_indep": st_indep_batch["cardinality"],
                }

                # First evaluate all neural families
                for key, _, fam, folder in EXPERIMENT_MATRIX:
                    if fam in ("postgres", "stat", "hybrid"):
                        continue
                    pc, info = _predict_single_family_batch(
                        fam, folder, s, parsed, bms, w_afeats, base6, rel_t, store, nested_store, models_root, dev
                    )
                    preds_map[key] = pc
                    model_meta[key]["params"] = int(info["params"])
                    model_meta[key]["train_seconds_by_seed"][str(s)] = info.get("train_seconds")

                # Variant C hybrid uses E4_stat_pairwise + E3_attn_stable
                hyb_cards, _ = hybrid_combine(
                    st_pair_batch["cardinality"],
                    preds_map["E3_attn_stable"],
                    n_joins,
                    st_pair_batch["used_empty_fallback"],
                )
                preds_map["E5_stat_hybrid"] = hyb_cards
                model_meta["E5_stat_hybrid"]["params"] = model_meta["E3_attn_stable"]["params"]
                model_meta["E5_stat_hybrid"]["train_seconds_by_seed"][str(s)] = model_meta["E3_attn_stable"]["train_seconds_by_seed"].get(str(s))

                # Track > train_max extrapolation statistics on independent_test and independent_dev
                if w in ("independent_test", "independent_dev", "scale"):
                    for key in est_keys:
                        pc = preds_map[key]
                        extrap_stats.setdefault(w, {}).setdefault(key, {})[str(s)] = {
                            "max_pred": float(pc.max()),
                            "num_preds_above_train_max": int(np.sum(pc > TRAIN_MAX_CARDINALITY)),
                        }

                # Assemble per-query JSONL records
                recs: list[dict[str, Any]] = []
                for i, (q, pq, cq, bm) in enumerate(zip(queries, parsed, canons, bms)):
                    actual = int(q["actual"])
                    in_tr = cq.signature in train_sigs
                    in_va = cq.signature in val_sigs
                    matching = {tbl: int(bm[t_idx].sum()) for t_idx, tbl in enumerate(pq.tables)}
                    empty_tbls = [tbl for tbl, cnt in matching.items() if cnt == 0]
                    preds_i, qerrs_i, sqerrs_i, sles_i, dirs_i = {}, {}, {}, {}, {}
                    for en in est_keys:
                        pv = float(preds_map[en][i])
                        preds_i[en] = round(pv, 4)
                        qe, sqe = compute_qerror(pv, actual)
                        qerrs_i[en] = round(float(qe), 4) if qe is not None else None
                        sqerrs_i[en] = round(float(sqe), 4)
                        sles_i[en] = round(signed_log_error(pv, actual), 6)
                        dirs_i[en] = error_direction(pv, actual)
                    recs.append({
                        "query_id": q["query_id"],
                        "raw_sql": q["raw_sql"],
                        "canonical_query": cq.canonical_sql,
                        "canonical_hash": cq.query_hash,
                        "workload": w,
                        "train_seed": {en: (None if en in ("E0_postgres", "E4_stat_pairwise", "E4b_stat_indep") else s) for en in est_keys},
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
                        "adaptive_counts": {tbl: int(w_rcnts[i][ti]) for ti, tbl in enumerate(pq.tables)},
                        "adaptive_sizes": {tbl: int(w_sused[i][ti]) for ti, tbl in enumerate(pq.tables)},
                        "ground_truth_method": q.get("ground_truth_method", "benchmark_csv"),
                        "timed_out": bool(q.get("direct_timed_out", False)),
                        "in_train_90k": in_tr,
                        "in_val_10k": in_va,
                        "in_train_or_val": in_tr or in_va,
                    })

                jp = run_dir / f"seed{s}" / f"{w}.jsonl"
                jp.parent.mkdir(parents=True, exist_ok=True)
                with open(jp, "w", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")

                clean_recs = [r for r in recs if not r["in_train_or_val"]]
                per_seed_reports[s][w] = {
                    "original": summarize_per_query_records(recs, est_keys),
                    "leakage_filtered": summarize_per_query_records(clean_recs, est_keys),
                }
                per_seed_records[s][w] = recs
            print(f"  Evaluated {w:22s} ({len(queries):4d} queries x {len(est_keys)} models x {len(seeds)} seeds) in {time.time() - t_w:.1f}s", flush=True)

    # Finalize model metadata (mean ± std train time + weight RAM)
    for key, md in model_meta.items():
        tvals = [float(v) for v in md["train_seconds_by_seed"].values() if v is not None]
        md["train_seconds_mean"] = round(float(np.mean(tvals)), 2) if tvals else 0.0
        md["train_seconds_std"] = round(float(np.std(tvals, ddof=0)), 2) if tvals else 0.0
        md["weight_ram_mb"] = round(md["params"] * 4.0 / (1024 * 1024), 3)
        md["total_extra_ram_mb"] = round(md["weight_ram_mb"] + md["sample_ram_mb"], 3)

    # Aggregate across seeds for EVERY grouping (overall, by_joins, by_predicates, by_actual_range, by_bitmap, by_train_range, zero_cardinality)
    agg_workloads: dict[str, Any] = {}
    for w in ALL_WORKLOADS:
        w_out: dict[str, Any] = {}
        for mode in ("original", "leakage_filtered"):
            r0 = per_seed_reports[seeds[0]][w][mode]
            m_out: dict[str, Any] = {
                "total_queries": r0["total_queries"],
                "positive_queries": r0["positive_queries"],
                "zero_cardinality_queries": r0["zero_cardinality_queries"],
                "overall": {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["overall"][en] for s in seeds], keys=("median", "mean", "geo_mean", "p90", "p95", "p99", "max", "under_rate", "over_rate", "mean_signed_log_err")) for en in est_keys},
            }
            for grp_name in ("by_joins", "by_predicates", "by_actual_range", "by_bitmap", "by_train_range"):
                gkeys = list(r0[grp_name].keys())
                m_out[grp_name] = {
                    gk: {
                        "n": r0[grp_name][gk][est_keys[0]]["n"],
                        "metrics": {
                            en: aggregate_seed_dicts([per_seed_reports[s][w][mode][grp_name][gk][en] for s in seeds])
                            for en in est_keys
                        },
                    }
                    for gk in gkeys
                }
            z0 = r0["zero_cardinality"]
            if z0["n"] > 0:
                m_out["zero_cardinality"] = {
                    "n": z0["n"],
                    "convention": z0["convention"],
                    "shifted_qerror": {
                        en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["zero_cardinality"]["shifted_qerror"][en] for s in seeds])
                        for en in est_keys
                    },
                }
            w_out[mode] = m_out
        agg_workloads[w] = w_out

    # Paired bootstrap comparisons across all 5 positive workloads
    comparison_pairs = (
        ("E12_comb_attn", "E0_postgres"),
        ("E12_comb_attn", "E1_mscn_stable"),
        ("E12_comb_attn", "E2_mscn_matched"),
        ("E12_comb_attn", "E3_attn_stable"),
        ("E12_comb_attn", "E4_stat_pairwise"),
        ("E12_comb_attn", "E5_stat_hybrid"),
        ("E12_comb_attn", "E7_attn_struct"),
        ("E12_comb_attn", "E8_attn_adaptive"),
        ("E12_comb_attn", "E9_attn_relbias"),
        ("E12_comb_attn", "E11_attn_residual"),
        ("E12_comb_attn", "E12b_comb_mscn"),
        ("E12_comb_attn", "E12c_comb_all5"),
        ("E12b_comb_mscn", "E0_postgres"),
        ("E12b_comb_mscn", "E2_mscn_matched"),
        ("E12b_comb_mscn", "E3_attn_stable"),
        ("E12b_comb_mscn", "E5_stat_hybrid"),
        ("E12b_comb_mscn", "E10b_mscn_matched_residual"),
        ("E12b_comb_mscn", "E11_attn_residual"),
        ("E11_attn_residual", "E3_attn_stable"),
        ("E11_attn_residual", "E5_stat_hybrid"),
        ("E11_attn_residual", "E10b_mscn_matched_residual"),
        ("E3_attn_stable", "E2_mscn_matched"),
    )
    paired: dict[str, dict[str, Any]] = {}
    for w in POSITIVE_WORKLOADS:
        paired[w] = {}
        clean_idx = [i for i, r in enumerate(per_seed_records[seeds[0]][w]) if r["actual"] >= 1 and not r["in_train_or_val"]]
        for a, b in comparison_pairs:
            qa_mat = np.array(
                [[float(per_seed_records[s][w][i]["qerrors"][a]) for i in clean_idx] for s in seeds],
                dtype=np.float64,
            )
            qb_mat = np.array(
                [[float(per_seed_records[s][w][i]["qerrors"][b]) for i in clean_idx] for s in seeds],
                dtype=np.float64,
            )
            paired[w][f"{a}__vs__{b}"] = paired_bootstrap_comparison(
                qa_mat,
                qb_mat,
                n_bootstrap=DEFAULT_BOOTSTRAP_RESAMPLES,
                n_permutations=DEFAULT_PERMUTATIONS,
                seed=42,
            )
        annotate_family_multiple_comparisons(paired[w])

    wl_manifest = json.loads((MANIFESTS_DIR / "workloads_manifest.json").read_text(encoding="utf-8"))
    summary = {
        "branch_id": BRANCH_ID,
        "git": git_metadata(),
        "seeds": list(seeds),
        "sample_seed": store.seed,
        "sample_1k_fingerprint": store.fingerprint,
        "nested_100k_fingerprint": nested_store.fingerprint,
        "frozen_workload_fingerprints": {k: v["fingerprint"] for k, v in wl_manifest["workloads"].items()},
        "eval_wall_seconds": round(time.time() - t_phase, 2),
        "models": model_meta,
        "extrapolation_above_train_max": extrap_stats,
        "workloads": agg_workloads,
        "paired_comparisons_clean": paired,
    }
    (res_dir / "final_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact CSV table across all positive workloads (original + leakage_filtered)
    csv_rows = [[
        "workload", "mode", "estimator", "label", "params", "train_sec_mean", "ram_mb",
        "med_mean", "geo_mean", "geo_std", "mean_q", "p90_mean", "p95_mean", "p95_std",
        "p99_mean", "max_mean", "under_rate", "over_rate", "mean_sle",
    ]]
    for w in POSITIVE_WORKLOADS:
        for mode in ("original", "leakage_filtered"):
            for key, label, _, _ in EXPERIMENT_MATRIX:
                o = agg_workloads[w][mode]["overall"][key]
                md = model_meta[key]
                csv_rows.append([
                    w, mode, key, label, md["params"], md["train_seconds_mean"], md["total_extra_ram_mb"],
                    o["median"]["mean"], o["geo_mean"]["mean"], o["geo_mean"]["std"], o["mean"]["mean"],
                    o["p90"]["mean"], o["p95"]["mean"], o["p95"]["std"], o["p99"]["mean"], o["max"]["mean"],
                    o["under_rate"]["mean"], o["over_rate"]["mean"], o["mean_signed_log_err"]["mean"],
                ])
    with open(res_dir / "final_eval_summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)

    print("\n=== FINAL UNSEALED independent_test (n=1,000, 3 seeds, Med / Geo / P95 / P99) ===", flush=True)
    for key, label, _, _ in EXPERIMENT_MATRIX:
        o = agg_workloads["independent_test"]["leakage_filtered"]["overall"][key]
        print(
            f"  {key:27s} | med={o['median']['mean']:5.2f} | geo={o['geo_mean']['mean']:5.2f}±{o['geo_mean']['std']:4.2f} | "
            f"p95={o['p95']['mean']:7.2f}±{o['p95']['std']:5.2f} | p99={o['p99']['mean']:8.2f} | under={o['under_rate']['mean']*100:4.1f}%",
            flush=True,
        )

    return summary, per_seed_records


def run_failure_analysis(
    cfg: PGConfig,
    store: SampleStore,
    nested_store: NestedSampleStore,
    per_seed_records: dict[int, dict[str, list[dict[str, Any]]]],
    *,
    seeds: Sequence[int] = (1, 2, 3),
) -> dict[str, Any]:
    """Phase B: Deep-dive failure analysis on JOB-light Query #59 and worst-20 queries per architecture."""
    print("\n======================================================================", flush=True)
    print("PHASE B: Failure Analysis — JOB-light #59 & Worst-20 per Architecture", flush=True)
    print("======================================================================", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. JOB-light #59 (1-based index 59 => 0-based index 58)
    jl_queries = load_workload_queries("job-light")
    q59 = jl_queries[58]
    q59_sql = q59["raw_sql"]
    pq59 = parse_sql(q59_sql)
    bm59 = generate_bitmaps_for_parsed(pq59, store)
    assert int(q59["actual"]) == 191935, f"Expected JOB-light #59 actual=191935, got {q59['actual']}"

    # 1a. Verify mc.company_id=22956 presence in train[:90000]
    tables_tr, _, preds_tr, _ = _read_csv(ROOT / "data" / "train")
    eq_22956 = 0
    range_22956 = 0
    mc_eq_vals: list[int] = []
    for qp in preds_tr[:TRAIN_SPLIT_SIZE]:
        for trip in qp:
            if len(trip) == 3 and trip[0] == "mc.company_id":
                v = int(float(trip[2]))
                if trip[1] == "=":
                    mc_eq_vals.append(v)
                    if v == 22956:
                        eq_22956 += 1
                else:
                    if v == 22956:
                        range_22956 += 1
    nearest_mc_eq = sorted(set(mc_eq_vals), key=lambda x: abs(x - 22956))[:5] if mc_eq_vals else []

    # 1b. Exact full-IMDb ground truth single-table counts & incremental join chain via read-only PG
    # Generated programmatically from the parsed JOB-light #59 SQL (never hardcoded predicates).
    pg_facts: dict[str, Any] = {}
    single_tbl_specs = build_single_table_queries(pq59)
    chain_specs = build_incremental_join_chain(pq59, child_order=("mc", "mi", "ci", "mk"))
    unfilt_sql = build_unfiltered_join_sql(pq59)

    with connect_pg(cfg, readonly=True, timeout_ms=60_000) as conn:
        with conn.cursor() as cur:
            tbl_truth: dict[str, Any] = {}
            for tbl, spec in single_tbl_specs.items():
                cur.execute(spec["unfiltered_sql"])
                tot = int(cur.fetchone()[0])
                cur.execute(spec["filtered_sql"])
                flt = int(cur.fetchone()[0])
                tbl_truth[tbl] = {
                    "table": spec["table"],
                    "predicates": spec["predicates"],
                    "filtered_sql": spec["filtered_sql"],
                    "total_rows": tot,
                    "filtered_rows": flt,
                    "true_selectivity": flt / tot,
                }
            pg_facts["table_ground_truth"] = tbl_truth

            # Exact incremental filtered join chain + exact unfiltered 5-way star join via grouped count
            chain_counts: dict[str, int] = {}
            chain_sqls_recorded: dict[str, str] = {}
            chain_multipliers: dict[str, float] = {}
            prev_cnt: int | None = None
            for step in chain_specs:
                cur.execute(step["sql"])
                cnt = int(cur.fetchone()[0])
                chain_counts[step["step_key"]] = cnt
                chain_sqls_recorded[step["step_key"]] = step["sql"]
                if prev_cnt is not None and prev_cnt > 0:
                    chain_multipliers[step["step_key"]] = round(cnt / prev_cnt, 4)
                prev_cnt = cnt
            cur.execute(q59_sql)
            full_cnt = int(cur.fetchone()[0])
            assert full_cnt == chain_counts[chain_specs[-1]["step_key"]] == 191935
            chain_counts["full_5way_filtered"] = full_cnt

            # Exact unfiltered 5-way star join cardinality using grouped star count
            cur.execute(_grouped_star_count_sql(unfilt_sql))
            exact_unfilt_5way = int(cur.fetchone()[0])
            chain_counts["unfiltered_5way_exact"] = exact_unfilt_5way
            pg_facts["join_chain_counts"] = chain_counts
            pg_facts["join_chain_sqls"] = chain_sqls_recorded
            pg_facts["join_chain_multipliers"] = chain_multipliers

            # Exact independence-under-true-selectivities vs actual -> true cross-table join correlation multiplier
            true_sel_prod = 1.0
            for td in tbl_truth.values():
                true_sel_prod *= td["true_selectivity"]
            indep_true_est = exact_unfilt_5way * true_sel_prod
            pg_facts["true_selectivity_product"] = true_sel_prod
            pg_facts["exact_unfiltered_times_true_sels"] = round(indep_true_est, 2)
            pg_facts["true_cross_table_correlation_factor"] = round(float(full_cnt) / max(indep_true_est, 1e-9), 4)

    # 1c. Sample matches at 1k, 10k, 100k tiers and statistical base estimates
    join_stats = extract_join_statistics_from_training()
    stat_pair = StatisticalFanoutEstimator(join_stats, mode="pairwise", empty_alpha=0.5)
    stat_indep = StatisticalFanoutEstimator(join_stats, mode="independence", empty_alpha=0.5)
    tier_matches: dict[str, dict[str, int]] = {}
    tier_sample_sizes: dict[str, dict[str, int]] = {}
    for tier in (1_000, 10_000, 100_000):
        ev_t = evaluate_adaptive_query(pq59.tables, pq59.predicates, nested_store, threshold=10**9, max_tier=tier)
        tier_matches[str(tier)] = {
            tbl: (tier if int(n_u) < tier and int(c) == int(n_u) else int(c))
            for tbl, c, n_u in zip(pq59.tables, ev_t.refined_counts, ev_t.sample_sizes_used)
        }
        tier_sample_sizes[str(tier)] = {tbl: tier for tbl in pq59.tables}

    ev_tau0 = evaluate_adaptive_query(pq59.tables, pq59.predicates, nested_store, threshold=0, max_tier=100_000)
    ev_100k = evaluate_adaptive_query(pq59.tables, pq59.predicates, nested_store, threshold=10**9, max_tier=100_000)
    stat_breakdown = {
        "pairwise_unfiltered_5way": round(math.exp(stat_pair.log_unfiltered_join(pq59.tables)), 2),
        "indep_unfiltered_5way": round(math.exp(stat_indep.log_unfiltered_join(pq59.tables)), 2),
        "pairwise_1k_fallback": round(stat_pair.estimate_query(pq59.tables, bm59).cardinality, 2),
        "indep_1k_fallback": round(stat_indep.estimate_query(pq59.tables, bm59).cardinality, 2),
        "pairwise_adaptive_tau0": round(stat_pair.estimate_from_counts(pq59.tables, ev_tau0.refined_counts, sample_sizes=ev_tau0.sample_sizes_used).cardinality, 2),
        "pairwise_all_100k": round(stat_pair.estimate_from_counts(pq59.tables, ev_100k.refined_counts, sample_sizes=ev_100k.sample_sizes_used).cardinality, 2),
        "tau0_counts": {tbl: int(c) for tbl, c in zip(pq59.tables, ev_tau0.refined_counts)},
        "tau0_sizes": {tbl: int(n) for tbl, n in zip(pq59.tables, ev_tau0.sample_sizes_used)},
    }

    # 1d. 3-seed predictions of all 21 models on JOB-light #59
    q59_all_models: dict[str, Any] = {}
    for key, label, _, _ in EXPERIMENT_MATRIX:
        ps = [float(per_seed_records[s]["job-light"][58]["predictions"][key]) for s in seeds]
        qs = [float(per_seed_records[s]["job-light"][58]["qerrors"][key]) for s in seeds]
        q59_all_models[key] = {
            "label": label,
            "pred_by_seed": [round(x, 2) for x in ps],
            "pred_mean": round(float(np.mean(ps)), 2),
            "qerror_by_seed": [round(x, 2) for x in qs],
            "qerror_geo_mean": round(float(np.exp(np.mean(np.log(qs)))), 2),
        }

    # 1e. Individual predicate counterfactuals generated programmatically from parsed JOB-light #59
    cf_specs = build_predicate_counterfactuals(pq59, drop_tables=("movie_keyword mk",))
    cf_names = list(cf_specs.keys())
    cf_parsed = [cf_specs[k]["parsed"] for k in cf_names]
    cf_bms = [generate_bitmaps_for_parsed(pq, store) for pq in cf_parsed]
    m_e3, sc_e3, _ = load_checkpoint_model(models_root / "attn-stable" / "seed1.pt", store, dev)
    m_e8, sc_e8, norm_e8, _ = load_adaptive_checkpoint(models_root / "attn-adaptive" / "seed1.pt", nested_store, dev)
    b_e12 = load_combined_checkpoint(models_root / "comb-res-adapt" / "seed1.pt", store, dev, nested_store=nested_store)
    b_e12b = load_combined_checkpoint(models_root / "comb-mscn-res-adapt" / "seed1.pt", store, dev, nested_store=nested_store)

    cf_base6 = encode_parsed_queries(cf_parsed, cf_bms, sc_e3)
    cf_p_e3 = unnormalize_cardinality(predict_tensors(m_e3, cf_base6, 32, dev), sc_e3.min_val, sc_e3.max_val)
    _, cf_af, _, _, _ = extract_adaptive_detailed([p.tables for p in cf_parsed], [p.predicates for p in cf_parsed], nested_store, threshold=0, max_tier=100_000)
    cf_t8 = encode_with_adaptive_features([p.tables for p in cf_parsed], [p.joins for p in cf_parsed], [p.predicates for p in cf_parsed], cf_bms, cf_af, sc_e8, norm_e8)
    cf_p_e8 = unnormalize_cardinality(predict_tensors(m_e8, cf_t8, 32, dev), sc_e8.min_val, sc_e8.max_val)
    cf_p_e11, cf_r_e11, _ = predict_residual_ckpt(models_root / "attn-residual" / "seed1.pt", cf_parsed, cf_bms, store, dev)
    cf_p_e12, cf_aux12 = predict_combined_loaded(b_e12, cf_parsed, store, dev, nested_store=nested_store, bitmaps_list=cf_bms)
    cf_p_e12b, cf_aux12b = predict_combined_loaded(b_e12b, cf_parsed, store, dev, nested_store=nested_store, bitmaps_list=cf_bms)

    counterfactuals: dict[str, Any] = {}
    for idx, cname in enumerate(cf_names):
        counterfactuals[cname] = {
            "kind": cf_specs[cname]["kind"],
            "dropped": cf_specs[cname]["dropped"],
            "sql": cf_specs[cname]["sql"],
            "canonical_sql": cf_specs[cname]["canonical_sql"],
            "E3_attn_stable": round(float(cf_p_e3[idx]), 1),
            "E4_stat_pairwise_1k": round(float(stat_pair.estimate_query(cf_parsed[idx].tables, cf_bms[idx]).cardinality), 1),
            "E8_attn_adaptive": round(float(cf_p_e8[idx]), 1),
            "E11_attn_residual": round(float(cf_p_e11[idx]), 1),
            "E11_residual_log": round(float(cf_r_e11[idx]), 3),
            "E12_comb_attn": round(float(cf_p_e12[idx]), 1),
            "E12_residual_log": round(float(cf_aux12["raw_output"][idx]), 3),
            "E12b_comb_mscn": round(float(cf_p_e12b[idx]), 1),
            "E12b_residual_log": round(float(cf_aux12b["raw_output"][idx]), 3),
        }

    # 1f. Attention weight matrices on JOB-light #59 across E3, E9, E9b, E11, E12 (seed 1)
    token_labels = (
        [f"T:{t.split()[-1]}" for t in pq59.tables]
        + [f"P:{p.column}{p.op}{int(p.value)}" for p in pq59.predicates]
        + [f"J:{j}" for j in pq59.joins]
    )
    b6_59 = tuple(t.to(dev) for t in encode_parsed_queries([pq59], [bm59], sc_e3))
    w_e3 = _extract_standard_attn_weights(m_e3, b6_59)  # [H, L, L]

    m_e9, sc_e9, _ = load_relational_checkpoint(models_root / "attn-relbias" / "seed1.pt", store, dev)
    m_e9b, _, _ = load_relational_checkpoint(models_root / "attn-relmask" / "seed1.pt", store, dev)
    rel59 = build_relation_batch([pq59.tables], [pq59.predicates], [pq59.joins], len(pq59.tables), len(pq59.predicates), len(pq59.joins)).to(dev)
    w_e9 = m_e9.extract_attention(*b6_59, rel_ids=rel59)[0][0].numpy()
    w_e9b = m_e9b.extract_attention(*b6_59, rel_ids=rel59)[0][0].numpy()

    m_e11, sc_e11, _, _, _ = load_residual_checkpoint(models_root / "attn-residual" / "seed1.pt", store, dev)
    w_e11 = _extract_standard_attn_weights(m_e11, b6_59)

    t_e12, _ = encode_combined_batch(
        [pq59.tables], [pq59.joins], [pq59.predicates], b_e12["schema"], store, b_e12["combined_config"],
        nested_store=nested_store, adapt_norm=b_e12["adapt_norm"], stat_norm=b_e12["stat_norm"],
        join_stats=b_e12["join_stats"], bitmaps_list=[bm59],
    )
    w_e12 = b_e12["model"].extract_attention(*(x.to(dev) for x in t_e12[:6]))[0][0].numpy()

    mc_tbl_idx = [i for i, t in enumerate(pq59.tables) if "movie_companies" in t][0]
    mc_pred_idx = len(pq59.tables) + [i for i, p in enumerate(pq59.predicates) if "mc.company_id" in p.column][0]

    attn_summary: dict[str, Any] = {"token_labels": token_labels, "mc_table_idx": mc_tbl_idx, "mc_pred_idx": mc_pred_idx, "models": {}}
    for aname, w_arr in (("E3_attn_stable", w_e3), ("E9_attn_relbias", w_e9), ("E9b_attn_relmask", w_e9b), ("E11_attn_residual", w_e11), ("E12_comb_attn", w_e12)):
        w_mean = w_arr.mean(axis=0)  # [L, L] mean over heads
        col_mass = w_mean.mean(axis=0)  # average attention received by each key token
        attn_summary["models"][aname] = {
            "mean_attn_matrix": np.round(w_mean, 4).tolist(),
            "mean_received_mass_by_token": {tok: round(float(col_mass[i]), 4) for i, tok in enumerate(token_labels)},
            "mc_table_received_mass": round(float(col_mass[mc_tbl_idx]), 4),
            "mc_pred_received_mass": round(float(col_mass[mc_pred_idx]), 4),
            "mc_pred_to_mc_table_weight": round(float(w_mean[mc_pred_idx, mc_tbl_idx]), 4),
            "mc_table_to_mc_pred_weight": round(float(w_mean[mc_tbl_idx, mc_pred_idx]), 4),
        }

    # 2. Worst-20 queries on independent_test for every major architecture
    worst20_by_arch: dict[str, Any] = {}
    test_recs_s1 = per_seed_records[seeds[0]]["independent_test"]
    n_test = len(test_recs_s1)
    for arch in MAJOR_ARCHS_WORST20:
        scored = []
        for i in range(n_test):
            r0 = test_recs_s1[i]
            qs = [float(per_seed_records[s]["independent_test"][i]["qerrors"][arch]) for s in seeds]
            ps = [float(per_seed_records[s]["independent_test"][i]["predictions"][arch]) for s in seeds]
            g_q = float(np.exp(np.mean(np.log(qs))))
            m_p = float(np.exp(np.mean(np.log(np.maximum(ps, 1.0)))))
            scored.append((g_q, m_p, r0))
        scored.sort(key=lambda x: x[0], reverse=True)
        top20 = scored[:20]

        n_j4 = sum(1 for _, _, r in top20 if r["num_joins"] == 4)
        n_j3 = sum(1 for _, _, r in top20 if r["num_joins"] == 3)
        n_empty = sum(1 for _, _, r in top20 if r["any_empty_bitmap"])
        n_beyond = sum(1 for _, _, r in top20 if r["actual"] > TRAIN_MAX_CARDINALITY)
        n_under = sum(1 for _, mp, r in top20 if mp < r["actual"])
        worst20_by_arch[arch] = {
            "summary": {
                "max_qerror": round(top20[0][0], 2),
                "rank20_qerror": round(top20[-1][0], 2),
                "median_worst20_qerror": round(float(np.median([x[0] for x in top20])), 2),
                "count_4_joins": n_j4,
                "count_3_joins": n_j3,
                "count_empty_1k_bitmap": n_empty,
                "count_beyond_train_max": n_beyond,
                "count_underestimation": n_under,
                "count_overestimation": 20 - n_under,
                "median_actual": int(np.median([x[2]["actual"] for x in top20])),
            },
            "queries": [
                {
                    "rank": rank + 1,
                    "query_id": r["query_id"],
                    "actual": r["actual"],
                    "pred_geo_mean": round(mp, 1),
                    "qerror_geo_mean": round(gq, 2),
                    "direction": "under" if mp < r["actual"] else "over",
                    "num_joins": r["num_joins"],
                    "num_predicates": r["num_predicates"],
                    "any_empty_bitmap": r["any_empty_bitmap"],
                    "beyond_train_max": r["actual"] > TRAIN_MAX_CARDINALITY,
                    "matching_samples": r["matching_samples"],
                    "adaptive_counts": r["adaptive_counts"],
                    "adaptive_sizes": r["adaptive_sizes"],
                    "raw_sql": r["raw_sql"],
                }
                for rank, (gq, mp, r) in enumerate(top20)
            ],
        }

    out = {
        "job_light_q59": {
            "query_id": q59["query_id"],
            "one_based_index": 59,
            "raw_sql": q59_sql,
            "actual": 191935,
            "train_90k_mc_company_id_22956": {
                "exact_equality_occurrences": eq_22956,
                "range_occurrences": range_22956,
                "total_mc_company_id_eq_preds": len(mc_eq_vals),
                "nearest_training_company_ids": nearest_mc_eq,
            },
            "pg_ground_truth": pg_facts,
            "sample_matches_by_tier": tier_matches,
            "statistical_estimates": stat_breakdown,
            "all_models_3seed": q59_all_models,
            "predicate_counterfactuals_seed1": counterfactuals,
            "attention_analysis_seed1": attn_summary,
        },
        "worst20_independent_test": worst20_by_arch,
    }
    (res_dir / "failure_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"  JOB-light #59: exact_unfilt_5way={pg_facts['join_chain_counts']['unfiltered_5way_exact']:,} | "
        f"true_sel_prod*unfilt={pg_facts['exact_unfiltered_times_true_sels']:,.1f} | "
        f"true_corr_factor={pg_facts['true_cross_table_correlation_factor']:.2f}x | "
        f"train eq(22956)={eq_22956}",
        flush=True,
    )
    print("  Worst-20 independent_test summary:", flush=True)
    for arch in MAJOR_ARCHS_WORST20:
        ws = worst20_by_arch[arch]["summary"]
        print(
            f"    {arch:20s} | max={ws['max_qerror']:9.1f} r20={ws['rank20_qerror']:7.1f} | "
            f"4j={ws['count_4_joins']:2d} 3j={ws['count_3_joins']:2d} empty={ws['count_empty_1k_bitmap']:2d} "
            f">460M={ws['count_beyond_train_max']:2d} under={ws['count_underestimation']:2d}/20",
            flush=True,
        )
    return out


def run_runtime_benchmark(
    cfg: PGConfig,
    store: SampleStore,
    nested_store: NestedSampleStore,
    *,
    n_warm_per_join: int = 40,
    n_exec_per_join: int = 10,
    exec_timeout_ms: int = 10_000,
) -> dict[str, Any]:
    """Phase C: Comprehensive cold-start, warm single-query, batched, and PostgreSQL runtime evaluation."""
    print("\n======================================================================", flush=True)
    print("PHASE C: Runtime Evaluation (Cold / Warm CPU / Batched / PG Execution)", flush=True)
    print("======================================================================", flush=True)
    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    cuda = torch.device("cuda") if torch.cuda.is_available() else None

    test_queries = load_workload_queries("independent_test")
    by_j: dict[int, list[dict[str, Any]]] = {j: [] for j in range(5)}
    for q in test_queries:
        by_j[int(q["num_joins"])].append(q)

    # Stratified 200-query timing workload (40 per join count 0..4) + 10 warmup queries
    warm_qs: list[dict[str, Any]] = []
    exec_qs: list[dict[str, Any]] = []
    for j in range(5):
        warm_qs.extend(by_j[j][:n_warm_per_join])
        exec_qs.extend(by_j[j][:n_exec_per_join])
    warmup_qs = [by_j[j][n_warm_per_join] for j in range(5)] * 2

    # 1. Cold-start timing (fresh load of sample stores + checkpoints + first query)
    print("  Measuring cold start...", flush=True)
    cold: dict[str, float] = {}
    t0 = time.perf_counter()
    _s1k = SampleStore.load(DEFAULT_SAMPLES_DIR)
    cold["load_sample_1k_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    _s100k = NestedSampleStore.load(ADAPTIVE_SAMPLES_DIR / f"seed{store.seed}", base_store=_s1k)
    cold["load_nested_100k_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    _jstats = extract_join_statistics_from_training()
    cold["extract_join_stats_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    first_sql = warm_qs[0]["raw_sql"]
    for cname, fam, folder in (
        ("E1_mscn_stable", "base", "mscn-stable"),
        ("E2_mscn_matched", "base", "mscn-matched"),
        ("E3_attn_stable", "base", "attn-stable"),
        ("E8_attn_adaptive", "adaptive", "attn-adaptive"),
        ("E11_attn_residual", "residual", "attn-residual"),
        ("E12_comb_attn", "combined", "comb-res-adapt"),
        ("E12b_comb_mscn", "combined", "comb-mscn-res-adapt"),
    ):
        gc.collect()
        t0 = time.perf_counter()
        p_ckpt = models_root / folder / "seed1.pt"
        pq0 = parse_sql(first_sql)
        if fam == "base":
            m, sc, _ = load_checkpoint_model(p_ckpt, _s1k, cpu)
            bm0 = generate_bitmaps_for_parsed(pq0, _s1k)
            with torch.no_grad():
                _ = m(*encode_parsed_queries([pq0], [bm0], sc))
        elif fam == "adaptive":
            m, sc, nm, _ = load_adaptive_checkpoint(p_ckpt, _s100k, cpu)
            ev0 = evaluate_adaptive_query(pq0.tables, pq0.predicates, _s100k, threshold=0, max_tier=100_000)
            with torch.no_grad():
                _ = m(*encode_with_adaptive_features([pq0.tables], [pq0.joins], [pq0.predicates], [ev0.base_bitmaps], [ev0.table_features], sc, nm))
        elif fam == "residual":
            m, sc, sn, js, _ = load_residual_checkpoint(p_ckpt, _s1k, cpu)
            bm0 = generate_bitmaps_for_parsed(pq0, _s1k)
            se0 = StatisticalFanoutEstimator(js, mode="pairwise", empty_alpha=0.5)
            sb0 = se0.estimate_batch([pq0.tables], [bm0])
            ctx0 = torch.from_numpy(sn.transform(build_stat_context_features(sb0, [pq0.tables], mode=sn.mode)))
            with torch.no_grad():
                _ = m(*encode_parsed_queries([pq0], [bm0], sc), ctx0)
        elif fam == "combined":
            b = load_combined_checkpoint(p_ckpt, _s1k, cpu, nested_store=_s100k)
            _ = predict_combined_loaded(b, [pq0], _s1k, cpu, nested_store=_s100k, batch_size=1)
        cold[f"{cname}_load_and_first_query_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Warm single-query per-stage breakdown on CPU across 200 stratified independent_test queries
    print(f"  Measuring warm single-query CPU latency across {len(warm_qs)} stratified queries...", flush=True)
    # Warmup parser + bitmaps + adaptive
    for wq in warmup_qs:
        pqw = parse_sql(wq["raw_sql"])
        _ = generate_bitmaps_for_parsed(pqw, store)
        _ = evaluate_adaptive_query(pqw.tables, pqw.predicates, nested_store, threshold=0, max_tier=100_000)

    parse_ms, bm1k_ms, adapt_ms, stat_1k_ms, stat_adapt_ms, rel_ms = [], [], [], [], [], []
    parsed_warm: list[ParsedQuery] = []
    bms_warm: list[np.ndarray] = []
    evs_warm = []

    stat_pair = StatisticalFanoutEstimator(_jstats, mode="pairwise", empty_alpha=0.5)
    for q in warm_qs:
        t0 = time.perf_counter()
        pq = parse_sql(q["raw_sql"])
        parse_ms.append((time.perf_counter() - t0) * 1000.0)
        parsed_warm.append(pq)

        t1 = time.perf_counter()
        bm = generate_bitmaps_for_parsed(pq, store)
        bm1k_ms.append((time.perf_counter() - t1) * 1000.0)
        bms_warm.append(bm)

        t2 = time.perf_counter()
        ev = evaluate_adaptive_query(pq.tables, pq.predicates, nested_store, threshold=0, max_tier=100_000)
        adapt_ms.append((time.perf_counter() - t2) * 1000.0)
        evs_warm.append(ev)

        t3 = time.perf_counter()
        _ = stat_pair.estimate_query(pq.tables, bm)
        stat_1k_ms.append((time.perf_counter() - t3) * 1000.0)

        t4 = time.perf_counter()
        _ = stat_pair.estimate_from_counts(pq.tables, ev.refined_counts, sample_sizes=ev.sample_sizes_used)
        stat_adapt_ms.append((time.perf_counter() - t4) * 1000.0)

        t5 = time.perf_counter()
        _ = build_relation_matrix(pq.tables, pq.predicates, pq.joins, len(pq.tables), max(1, len(pq.predicates)), max(1, len(pq.joins)))
        rel_ms.append((time.perf_counter() - t5) * 1000.0)

    stages_summary = {
        "n_queries": len(warm_qs),
        "sql_parse": timing_metrics(parse_ms),
        "bitmap_1k": timing_metrics(bm1k_ms),
        "adaptive_sampling_1k_100k": timing_metrics(adapt_ms),
        "stat_fanout_1k": timing_metrics(stat_1k_ms),
        "stat_fanout_adaptive": timing_metrics(stat_adapt_ms),
        "relational_matrix": timing_metrics(rel_ms),
    }

    # Per-model warm single-query CPU timing (encode, nn_infer, end_to_end_with_parse, end_to_end_no_parse)
    warm_models: dict[str, Any] = {}

    # E4 standalone statistical fanout
    e4_no_parse = [b + st for b, st in zip(bm1k_ms, stat_1k_ms)]
    e4_with_parse = [p + np_ for p, np_ in zip(parse_ms, e4_no_parse)]
    warm_models["E4_stat_pairwise"] = {
        "encode_ms": timing_metrics([0.0] * len(warm_qs)),
        "nn_infer_ms": timing_metrics([0.0] * len(warm_qs)),
        "no_parse_ms": timing_metrics(e4_no_parse),
        "end_to_end_ms": timing_metrics(e4_with_parse),
    }

    timed_neural_specs = (
        ("E1_mscn_stable", "base", "mscn-stable"),
        ("E2_mscn_matched", "base", "mscn-matched"),
        ("E3_attn_stable", "base", "attn-stable"),
        ("E7_attn_struct", "struct", "attn-struct"),
        ("E8_attn_adaptive", "adaptive", "attn-adaptive"),
        ("E9_attn_relbias", "relational", "attn-relbias"),
        ("E10_mscn_residual", "residual", "mscn-residual"),
        ("E10b_mscn_matched_residual", "residual", "mscn-matched-residual"),
        ("E11_attn_residual", "residual", "attn-residual"),
        ("E12_comb_attn", "combined", "comb-res-adapt"),
        ("E12b_comb_mscn", "combined", "comb-mscn-res-adapt"),
        ("E12c_comb_all5", "combined", "comb-all-5"),
    )

    e3_per_query_no_parse: list[float] = []
    warmup_parsed = [parse_sql(wq["raw_sql"]) for wq in warmup_qs[:5]]
    warmup_bms = [generate_bitmaps_for_parsed(pqw, store) for pqw in warmup_parsed]
    warmup_evs = [evaluate_adaptive_query(pqw.tables, pqw.predicates, nested_store, threshold=0, max_tier=100_000) for pqw in warmup_parsed]

    for key, fam, folder in timed_neural_specs:
        ckpt = models_root / folder / "seed1.pt"
        enc_t, inf_t, no_parse_t, e2e_t = [], [], [], []
        if fam == "base":
            m, sc, _ = load_checkpoint_model(ckpt, store, cpu)
            for pqw, bmw in zip(warmup_parsed, warmup_bms):
                with torch.no_grad():
                    _ = m(*encode_parsed_queries([pqw], [bmw], sc))
            for i, (pq, bm) in enumerate(zip(parsed_warm, bms_warm)):
                t0 = time.perf_counter()
                ts = encode_parsed_queries([pq], [bm], sc)
                em = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                with torch.no_grad():
                    _ = float(m(*ts).view(-1)[0].item())
                im = (time.perf_counter() - t1) * 1000.0
                enc_t.append(em)
                inf_t.append(im)
                np_m = bm1k_ms[i] + em + im
                no_parse_t.append(np_m)
                e2e_t.append(parse_ms[i] + np_m)
            if key == "E3_attn_stable":
                e3_per_query_no_parse = list(no_parse_t)

        elif fam == "struct":
            m, sc, norm, _ = load_structural_checkpoint(ckpt, store, cpu)
            for pqw, bmw in zip(warmup_parsed, warmup_bms):
                with torch.no_grad():
                    _ = m(*encode_with_structural_features([pqw.tables], [pqw.joins], [pqw.predicates], [bmw], sc, store, norm))
            for i, (pq, bm) in enumerate(zip(parsed_warm, bms_warm)):
                t0 = time.perf_counter()
                ts = encode_with_structural_features([pq.tables], [pq.joins], [pq.predicates], [bm], sc, store, norm)
                em = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                with torch.no_grad():
                    _ = float(m(*ts).view(-1)[0].item())
                im = (time.perf_counter() - t1) * 1000.0
                enc_t.append(em)
                inf_t.append(im)
                np_m = bm1k_ms[i] + em + im
                no_parse_t.append(np_m)
                e2e_t.append(parse_ms[i] + np_m)

        elif fam == "adaptive":
            m, sc, norm, _ = load_adaptive_checkpoint(ckpt, nested_store, cpu)
            for pqw, evw in zip(warmup_parsed, warmup_evs):
                with torch.no_grad():
                    _ = m(*encode_with_adaptive_features([pqw.tables], [pqw.joins], [pqw.predicates], [evw.base_bitmaps], [evw.table_features], sc, norm))
            for i, (pq, ev) in enumerate(zip(parsed_warm, evs_warm)):
                t0 = time.perf_counter()
                ts = encode_with_adaptive_features([pq.tables], [pq.joins], [pq.predicates], [ev.base_bitmaps], [ev.table_features], sc, norm)
                em = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                with torch.no_grad():
                    _ = float(m(*ts).view(-1)[0].item())
                im = (time.perf_counter() - t1) * 1000.0
                enc_t.append(em)
                inf_t.append(im)
                np_m = adapt_ms[i] + em + im
                no_parse_t.append(np_m)
                e2e_t.append(parse_ms[i] + np_m)

        elif fam == "relational":
            m, sc, _ = load_relational_checkpoint(ckpt, store, cpu)
            for pqw, bmw in zip(warmup_parsed, warmup_bms):
                b6w = encode_parsed_queries([pqw], [bmw], sc)
                rtw = build_relation_batch([pqw.tables], [pqw.predicates], [pqw.joins], b6w[0].shape[1], b6w[1].shape[1], b6w[2].shape[1])
                with torch.no_grad():
                    _ = m(*b6w, rtw)
            for i, (pq, bm) in enumerate(zip(parsed_warm, bms_warm)):
                t0 = time.perf_counter()
                b6 = encode_parsed_queries([pq], [bm], sc)
                rt = build_relation_batch([pq.tables], [pq.predicates], [pq.joins], b6[0].shape[1], b6[1].shape[1], b6[2].shape[1])
                em = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                with torch.no_grad():
                    _ = float(m(*b6, rt).view(-1)[0].item())
                im = (time.perf_counter() - t1) * 1000.0
                enc_t.append(em)
                inf_t.append(im)
                np_m = bm1k_ms[i] + em + im
                no_parse_t.append(np_m)
                e2e_t.append(parse_ms[i] + np_m)

        elif fam == "residual":
            m, sc, sn, js, _ = load_residual_checkpoint(ckpt, store, cpu)
            se = StatisticalFanoutEstimator(js, mode="pairwise", empty_alpha=0.5)
            for pqw, bmw in zip(warmup_parsed, warmup_bms):
                sbw = se.estimate_batch([pqw.tables], [bmw])
                ctxw = torch.from_numpy(sn.transform(build_stat_context_features(sbw, [pqw.tables], mode=sn.mode)))
                with torch.no_grad():
                    _ = m(*encode_parsed_queries([pqw], [bmw], sc), ctxw)
            for i, (pq, bm) in enumerate(zip(parsed_warm, bms_warm)):
                t0 = time.perf_counter()
                sb = se.estimate_batch([pq.tables], [bm])
                ctx = torch.from_numpy(sn.transform(build_stat_context_features(sb, [pq.tables], mode=sn.mode)))
                b6 = encode_parsed_queries([pq], [bm], sc)
                em = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                with torch.no_grad():
                    _ = float(m(*b6, ctx).view(-1)[0].item())
                im = (time.perf_counter() - t1) * 1000.0
                enc_t.append(em)
                inf_t.append(im)
                np_m = bm1k_ms[i] + em + im
                no_parse_t.append(np_m)
                e2e_t.append(parse_ms[i] + np_m)

        elif fam == "combined":
            bundle = load_combined_checkpoint(ckpt, store, cpu, nested_store=nested_store)
            for pqw, evw in zip(warmup_parsed, warmup_evs):
                tsw, _ = encode_combined_batch(
                    [pqw.tables], [pqw.joins], [pqw.predicates], bundle["schema"], store, bundle["combined_config"],
                    nested_store=nested_store, struct_norm=bundle["struct_norm"], adapt_norm=bundle["adapt_norm"],
                    stat_norm=bundle["stat_norm"], join_stats=bundle["join_stats"],
                    bitmaps_list=[evw.base_bitmaps],
                    pre_adaptive=([evw.table_features], [evw.refined_counts], [evw.sample_sizes_used]),
                )
                with torch.no_grad():
                    _ = bundle["model"](*tsw)
            for i, (pq, ev) in enumerate(zip(parsed_warm, evs_warm)):
                t0 = time.perf_counter()
                ts, _ = encode_combined_batch(
                    [pq.tables], [pq.joins], [pq.predicates], bundle["schema"], store, bundle["combined_config"],
                    nested_store=nested_store, struct_norm=bundle["struct_norm"], adapt_norm=bundle["adapt_norm"],
                    stat_norm=bundle["stat_norm"], join_stats=bundle["join_stats"],
                    bitmaps_list=[ev.base_bitmaps],
                    pre_adaptive=([ev.table_features], [ev.refined_counts], [ev.sample_sizes_used]),
                )
                em = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                with torch.no_grad():
                    _ = float(bundle["model"](*ts).view(-1)[0].item())
                im = (time.perf_counter() - t1) * 1000.0
                enc_t.append(em)
                inf_t.append(im)
                np_m = adapt_ms[i] + em + im
                no_parse_t.append(np_m)
                e2e_t.append(parse_ms[i] + np_m)

        warm_models[key] = {
            "encode_ms": timing_metrics(enc_t),
            "nn_infer_ms": timing_metrics(inf_t),
            "no_parse_ms": timing_metrics(no_parse_t),
            "end_to_end_ms": timing_metrics(e2e_t),
        }

    # E5 hybrid warm single-query timing (runs E4 when joins>=3 & non-empty else actual per-query E3 timing)
    e5_no_parse, e5_e2e = [], []
    for i, (pq, bm) in enumerate(zip(parsed_warm, bms_warm)):
        any_emp = any(int(bm[ti].sum()) == 0 for ti in range(bm.shape[0]))
        if pq.num_joins >= 3 and not any_emp:
            np_m = e4_no_parse[i]
        else:
            np_m = e3_per_query_no_parse[i]
        e5_no_parse.append(np_m)
        e5_e2e.append(parse_ms[i] + np_m)
    warm_models["E5_stat_hybrid"] = {
        "no_parse_ms": timing_metrics(e5_no_parse),
        "end_to_end_ms": timing_metrics(e5_e2e),
    }

    # 3. Batched NN inference timing (batch=64 and batch=256, CPU and CUDA)
    print("  Measuring batched inference (batch=64, 256 on CPU and CUDA)...", flush=True)
    all_parsed_test = [parse_sql(q["raw_sql"]) for q in test_queries[:256]]
    all_bms_test = [generate_bitmaps_for_parsed(pq, store) for pq in all_parsed_test]
    batched: dict[str, Any] = {}
    for key, fam, folder in (
        ("E1_mscn_stable", "base", "mscn-stable"),
        ("E2_mscn_matched", "base", "mscn-matched"),
        ("E3_attn_stable", "base", "attn-stable"),
        ("E11_attn_residual", "residual", "attn-residual"),
        ("E12_comb_attn", "combined", "comb-res-adapt"),
        ("E12b_comb_mscn", "combined", "comb-mscn-res-adapt"),
    ):
        ckpt = models_root / folder / "seed1.pt"
        batched[key] = {}
        for dev_name, dev_obj in (("cpu", cpu), ("cuda", cuda)):
            if dev_obj is None:
                continue
            if fam == "base":
                m, sc, _ = load_checkpoint_model(ckpt, store, dev_obj)
                ts_all = encode_parsed_queries(all_parsed_test, all_bms_test, sc)
            elif fam == "residual":
                m, sc, sn, js, _ = load_residual_checkpoint(ckpt, store, dev_obj)
                se = StatisticalFanoutEstimator(js, mode="pairwise", empty_alpha=0.5)
                sb = se.estimate_batch([pq.tables for pq in all_parsed_test], all_bms_test)
                ctx = torch.from_numpy(sn.transform(build_stat_context_features(sb, [pq.tables for pq in all_parsed_test], mode=sn.mode)))
                ts_all = (*encode_parsed_queries(all_parsed_test, all_bms_test, sc), ctx)
            else:
                bundle = load_combined_checkpoint(ckpt, store, dev_obj, nested_store=nested_store)
                m = bundle["model"]
                ts_all, _ = encode_combined_batch(
                    [pq.tables for pq in all_parsed_test], [pq.joins for pq in all_parsed_test], [pq.predicates for pq in all_parsed_test],
                    bundle["schema"], store, bundle["combined_config"],
                    nested_store=nested_store, struct_norm=bundle["struct_norm"], adapt_norm=bundle["adapt_norm"],
                    stat_norm=bundle["stat_norm"], join_stats=bundle["join_stats"], bitmaps_list=all_bms_test,
                )
            for bs in (64, 256):
                batch = tuple(t[:bs].to(dev_obj) for t in ts_all)
                with torch.no_grad():
                    for _ in range(3):
                        _ = m(*batch)
                    if dev_obj.type == "cuda":
                        torch.cuda.synchronize()
                    reps = []
                    for _ in range(15):
                        t0 = time.perf_counter()
                        _ = m(*batch)
                        if dev_obj.type == "cuda":
                            torch.cuda.synchronize()
                        reps.append((time.perf_counter() - t0) * 1000.0)
                med_batch = float(np.median(reps))
                batched[key][f"{dev_name}_b{bs}"] = {
                    "batch_median_ms": round(med_batch, 4),
                    "per_query_ms": round(med_batch / bs, 5),
                }

    # 4. PostgreSQL EXPLAIN wall time, planning time (200 warm queries), AND actual SQL execution time (50 stratified queries)
    print(f"  Measuring live PostgreSQL EXPLAIN ({len(warm_qs)} queries) & SQL execution ({len(exec_qs)} queries, timeout={exec_timeout_ms}ms)...", flush=True)
    pg_explain_wall, pg_plan_rep = [], []
    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        for wq in warmup_qs[:5]:
            _ = estimate_pg_cardinality(conn, parse_sql(wq["raw_sql"]))
        for pq in parsed_warm:
            _, w_ms, p_ms = estimate_pg_cardinality(conn, pq)
            pg_explain_wall.append(w_ms)
            if p_ms is not None:
                pg_plan_rep.append(p_ms)

    exec_completed_ms: list[float] = []
    exec_by_join: dict[str, dict[str, Any]] = {}
    n_timeouts = 0
    n_errors = 0
    with connect_pg(cfg, readonly=True, timeout_ms=exec_timeout_ms) as conn:
        for j in range(5):
            j_ms: list[float] = []
            j_to = 0
            for q in by_j[j][:n_exec_per_join]:
                t0 = time.perf_counter()
                try:
                    with conn.cursor() as cur:
                        cur.execute(q["raw_sql"])
                        _ = cur.fetchone()
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    j_ms.append(elapsed)
                    exec_completed_ms.append(elapsed)
                except Exception as exc:
                    conn.rollback()
                    if "statement timeout" in str(exc).lower() or "canceling statement" in str(exc).lower():
                        n_timeouts += 1
                        j_to += 1
                    else:
                        n_errors += 1
            exec_by_join[str(j)] = {
                "attempted": n_exec_per_join,
                "completed": len(j_ms),
                "timeouts": j_to,
                "completed_timing": timing_metrics(j_ms),
            }

    pg_runtime = {
        "explain_n": len(warm_qs),
        "explain_wall_ms": timing_metrics(pg_explain_wall),
        "planning_reported_ms": timing_metrics(pg_plan_rep),
        "actual_sql_execution": {
            "statement_timeout_ms": exec_timeout_ms,
            "queries_attempted": len(exec_qs),
            "queries_completed": len(exec_completed_ms),
            "queries_timed_out": n_timeouts,
            "sql_errors": n_errors,
            "completed_timing": timing_metrics(exec_completed_ms),
            "by_joins": exec_by_join,
            "note": "Actual SQL execution timings reflect PostgreSQL's native execution plans only; no claim of improved execution speed under learned cardinality estimates is made.",
        },
    }

    out = {
        "cold_start_ms": cold,
        "warm_single_query_stages_cpu": stages_summary,
        "warm_single_query_models_cpu": warm_models,
        "batched_inference": batched,
        "postgres_runtime": pg_runtime,
    }
    (res_dir / "runtime_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"  PG EXPLAIN wall med={pg_runtime['explain_wall_ms']['median_ms']:.2f}ms (p95={pg_runtime['explain_wall_ms']['p95_ms']:.2f}ms) | "
        f"PG planning med={pg_runtime['planning_reported_ms']['median_ms']:.2f}ms | "
        f"Actual SQL exec: {len(exec_completed_ms)}/{len(exec_qs)} completed ({n_timeouts} timeouts, {n_errors} errors), "
        f"med={pg_runtime['actual_sql_execution']['completed_timing']['median_ms']:.1f}ms",
        flush=True,
    )
    print(
        f"  E12_comb_attn warm CPU e2e med={warm_models['E12_comb_attn']['end_to_end_ms']['median_ms']:.2f}ms "
        f"(no-parse {warm_models['E12_comb_attn']['no_parse_ms']['median_ms']:.2f}ms, p95 {warm_models['E12_comb_attn']['end_to_end_ms']['p95_ms']:.2f}ms)",
        flush=True,
    )
    print(
        f"  E12b_comb_mscn warm CPU e2e med={warm_models['E12b_comb_mscn']['end_to_end_ms']['median_ms']:.2f}ms "
        f"(no-parse {warm_models['E12b_comb_mscn']['no_parse_ms']['median_ms']:.2f}ms, p95 {warm_models['E12b_comb_mscn']['end_to_end_ms']['p95_ms']:.2f}ms)",
        flush=True,
    )
    return out


def plot_branch09(
    eval_summary: dict[str, Any],
    failure_data: dict[str, Any],
    runtime_data: dict[str, Any],
) -> list[Path]:
    """Phase D: Generate 5 publication-quality comparative figures."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "--", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    fig_dir = RESEARCH_RESULTS_DIR / BRANCH_ID / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    ov = eval_summary["workloads"]["independent_test"]["leakage_filtered"]["overall"]

    # Figure 1: Overall E0-E12 (+ key controls) on unsealed independent_test (Geo-Mean & P95)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), sharey=True)
    ordered = [
        ("E0_postgres", "E0: PostgreSQL 16", "#2c7fb8"),
        ("E1_mscn_stable", "E1: MSCN-stable", "#969696"),
        ("E2_mscn_matched", "E2: MSCN-matched", "#636363"),
        ("E3_attn_stable", "E3: AttentionMSCN-stable", "#fdae6b"),
        ("E4_stat_pairwise", "E4: Stat Pairwise", "#9e9ac8"),
        ("E5_stat_hybrid", "E5: Stat Hybrid", "#756bb1"),
        ("E6_mscn_struct", "E6: MSCN + Struct", "#bdbdbd"),
        ("E7_attn_struct", "E7: Attn + Struct", "#fd8d3c"),
        ("E8_attn_adaptive", "E8: Attn + Adaptive", "#6baed6"),
        ("E9_attn_relbias", "E9: Relational Attn", "#e6550d"),
        ("E10_mscn_residual", "E10: MSCN + Residual", "#74c476"),
        ("E11_attn_residual", "E11: Attn + Residual", "#31a354"),
        ("E12c_comb_all5", "E12c: Combined All-5 (ctrl)", "#a1d99b"),
        ("E12_comb_attn", "E12: Best Combined (Attn)", "#006d2c"),
        ("E12b_comb_mscn", "E12b: Combined MSCN-M (ctrl)", "#00441b"),
    ]
    y = np.arange(len(ordered))
    lbls = [x[1] for x in ordered]
    cols = [x[2] for x in ordered]

    geos = [ov[k]["geo_mean"]["mean"] for k, _, _ in ordered]
    geo_s = [ov[k]["geo_mean"]["std"] or 0.0 for k, _, _ in ordered]
    axes[0].barh(y, geos, xerr=geo_s, capsize=2, color=cols, alpha=0.9)
    axes[0].set_yticks(y, lbls, fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Geometric Mean Q-error (3-seed mean ± std)", title="(a) independent_test (n=1,000): Geo-Mean Q-error")
    for yi, g in enumerate(geos):
        axes[0].text(g + 0.15, yi, f"{g:.2f}", va="center", fontsize=8)
    axes[0].set_xlim(right=max(geos) * 1.18)

    p95s = [ov[k]["p95"]["mean"] for k, _, _ in ordered]
    p95_s = [ov[k]["p95"]["std"] or 0.0 for k, _, _ in ordered]
    axes[1].barh(y, p95s, xerr=p95_s, capsize=2, color=cols, alpha=0.9)
    axes[1].set_xscale("log")
    axes[1].set(xlabel="P95 Q-error (log scale, 3-seed mean ± std)", title="(b) independent_test (n=1,000): P95 Q-error")
    for yi, p in enumerate(p95s):
        axes[1].text(p * 1.12, yi, f"{p:.1f}", va="center", fontsize=8)
    axes[1].set_xlim(right=max(p95s) * 2.8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig_09_overall_e0_e12.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)

    # Figure 2: Join scaling (0..4) and Within vs Beyond train_max (460.5M) on independent_test
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    bj = eval_summary["workloads"]["independent_test"]["leakage_filtered"]["by_joins"]
    ks = sorted(bj.keys(), key=int)
    xs = [int(k) for k in ks]
    series = (
        ("E0_postgres", "E0: PG 16", "#2c7fb8", "o", "--"),
        ("E2_mscn_matched", "E2: MSCN-matched", "#737373", "s", ":"),
        ("E3_attn_stable", "E3: Attn-stable", "#fdae6b", "^", "-."),
        ("E5_stat_hybrid", "E5: Stat Hybrid", "#756bb1", "D", ":"),
        ("E11_attn_residual", "E11: Attn+Res", "#31a354", "v", "--"),
        ("E12_comb_attn", "E12: Best Comb (Attn)", "#006d2c", "*", "-"),
        ("E12b_comb_mscn", "E12b: Comb MSCN-M", "#00441b", "P", "-"),
    )
    for k, lbl, col, mk, ls in series:
        ys = [bj[j]["metrics"][k]["p95"]["mean"] for j in ks]
        axes[0].plot(xs, ys, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.2, color=col, label=lbl)
    axes[0].axvline(2.5, color="#444", linestyle=":", linewidth=1.2)
    axes[0].text(2.56, axes[0].get_ylim()[0] * 1.3 if axes[0].get_ylim()[0] > 0 else 2.5, "OOD (3-4 joins)", fontsize=8, color="#444")
    axes[0].set_yscale("log")
    axes[0].set_xticks(xs, [f"{k}" for k in ks])
    axes[0].set(xlabel="Number of joins", ylabel="P95 Q-error (log scale)", title="(a) independent_test: P95 scaling across 0-4 joins")
    axes[0].legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    br = eval_summary["workloads"]["independent_test"]["leakage_filtered"]["by_train_range"]
    r_keys = ("within_train_max", "beyond_train_max")
    r_lbls = [f"Within ≤460.5M\n(n={br['within_train_max']['n']})", f"Beyond >460.5M\n(n={br['beyond_train_max']['n']})"]
    rx = np.arange(2)
    wb = 0.115
    for idx, (k, lbl, col, _, _) in enumerate(series):
        ys = [br[rk]["metrics"][k]["p95"]["mean"] for rk in r_keys]
        stds = [br[rk]["metrics"][k]["p95"]["std"] or 0.0 for rk in r_keys]
        axes[1].bar(rx + (idx - (len(series) - 1) / 2.0) * wb, ys, wb, yerr=stds, capsize=1.5, color=col, label=lbl)
    axes[1].set_yscale("log")
    axes[1].set_xticks(rx, r_lbls)
    axes[1].set(ylabel="P95 Q-error (log scale)", title="(b) independent_test: Extrapolation beyond train_max (460.5M)")
    axes[1].legend(loc="upper left", fontsize=7.5, ncol=2, framealpha=0.92)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig_09_join_scaling_and_range.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)

    # Figure 3: Accuracy vs Warm Single-Query CPU Latency Pareto Trade-off
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    wm = runtime_data["warm_single_query_models_cpu"]
    pg_lat = runtime_data["postgres_runtime"]["explain_wall_ms"]["median_ms"]
    pts = [
        ("E0_postgres", "E0: PG 16", pg_lat, "#2c7fb8", "D"),
        ("E4_stat_pairwise", "E4: Stat Pairwise", wm["E4_stat_pairwise"]["end_to_end_ms"]["median_ms"], "#9e9ac8", "s"),
        ("E5_stat_hybrid", "E5: Stat Hybrid", wm["E5_stat_hybrid"]["end_to_end_ms"]["median_ms"], "#756bb1", "s"),
        ("E1_mscn_stable", "E1: MSCN-stable", wm["E1_mscn_stable"]["end_to_end_ms"]["median_ms"], "#969696", "o"),
        ("E2_mscn_matched", "E2: MSCN-matched", wm["E2_mscn_matched"]["end_to_end_ms"]["median_ms"], "#636363", "o"),
        ("E3_attn_stable", "E3: Attn-stable", wm["E3_attn_stable"]["end_to_end_ms"]["median_ms"], "#fdae6b", "^"),
        ("E7_attn_struct", "E7: Attn+Struct", wm["E7_attn_struct"]["end_to_end_ms"]["median_ms"], "#fd8d3c", "^"),
        ("E8_attn_adaptive", "E8: Attn+Adapt", wm["E8_attn_adaptive"]["end_to_end_ms"]["median_ms"], "#6baed6", "^"),
        ("E9_attn_relbias", "E9: RelAttn", wm["E9_attn_relbias"]["end_to_end_ms"]["median_ms"], "#e6550d", "^"),
        ("E10_mscn_residual", "E10: MSCN+Res", wm["E10_mscn_residual"]["end_to_end_ms"]["median_ms"], "#74c476", "v"),
        ("E11_attn_residual", "E11: Attn+Res", wm["E11_attn_residual"]["end_to_end_ms"]["median_ms"], "#31a354", "v"),
        ("E12_comb_attn", "E12: Best Comb (Attn)", wm["E12_comb_attn"]["end_to_end_ms"]["median_ms"], "#006d2c", "*"),
        ("E12b_comb_mscn", "E12b: Comb MSCN-M", wm["E12b_comb_mscn"]["end_to_end_ms"]["median_ms"], "#00441b", "P"),
        ("E12c_comb_all5", "E12c: All-5", wm["E12c_comb_all5"]["end_to_end_ms"]["median_ms"], "#a1d99b", "X"),
    ]
    for k, lbl, lat, col, mk in pts:
        p95_v = ov[k]["p95"]["mean"]
        sz = 150 if k in ("E12_comb_attn", "E12b_comb_mscn") else 75
        ax.scatter(lat, p95_v, s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.6, zorder=4)
        ax.annotate(lbl, (lat, p95_v), xytext=(5, 4), textcoords="offset points", fontsize=7.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(
        xlabel="Warm single-query CPU end-to-end latency — median ms (log scale, incl. SQL parse)",
        ylabel="independent_test P95 Q-error (log scale)",
        title="Accuracy vs. Latency Trade-off on independent_test (lower-left is better)",
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig_09_accuracy_vs_latency.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)

    # Figure 4: JOB-light #59 progression + Attention mass comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    q59_m = failure_data["job_light_q59"]["all_models_3seed"]
    q59_keys = [
        ("E0_postgres", "E0: PG 16", "#2c7fb8"),
        ("E1_mscn_stable", "E1: MSCN", "#969696"),
        ("E2_mscn_matched", "E2: MSCN-M", "#636363"),
        ("E3_attn_stable", "E3: Attn", "#fdae6b"),
        ("E4_stat_pairwise", "E4: Stat-Pair", "#9e9ac8"),
        ("E8_attn_adaptive", "E8: Attn+Adp", "#6baed6"),
        ("E9b_attn_relmask", "E9b: RelMask", "#e6550d"),
        ("E11_attn_residual", "E11: Attn+Res", "#31a354"),
        ("E12_comb_attn", "E12: Comb-Attn", "#006d2c"),
        ("E12b_comb_mscn", "E12b: Comb-MSCN", "#00441b"),
    ]
    x59 = np.arange(len(q59_keys))
    preds59 = [q59_m[k]["pred_mean"] for k, _, _ in q59_keys]
    axes[0].bar(x59, preds59, color=[c for _, _, c in q59_keys], alpha=0.9)
    axes[0].axhline(191935, color="#d7301f", linestyle="--", linewidth=1.8, label="Actual = 191,935")
    axes[0].axhline(failure_data["job_light_q59"]["pg_ground_truth"]["exact_unfiltered_times_true_sels"], color="#555", linestyle=":", linewidth=1.3, label="Exact Unfilt × True Sels")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x59, [lbl for _, lbl, _ in q59_keys], rotation=32, ha="right", fontsize=8)
    axes[0].set(ylabel="Predicted cardinality (log scale)", title="(a) JOB-light #59 predictions vs. ground truth (191,935)")
    axes[0].legend(loc="upper left", fontsize=8)

    attn_m = failure_data["job_light_q59"]["attention_analysis_seed1"]["models"]
    a_keys = ("E3_attn_stable", "E9_attn_relbias", "E9b_attn_relmask", "E11_attn_residual", "E12_comb_attn")
    a_lbls = ("E3: Attn", "E9: RelBias", "E9b: RelMask", "E11: Attn+Res", "E12: Comb-Attn")
    xa = np.arange(len(a_keys))
    w_tbl = [attn_m[k]["mc_table_received_mass"] for k in a_keys]
    w_prd = [attn_m[k]["mc_pred_received_mass"] for k in a_keys]
    axes[1].bar(xa - 0.18, w_tbl, 0.35, label="Attention received by T:mc (empty 1k)", color="#e67e22")
    axes[1].bar(xa + 0.18, w_prd, 0.35, label="Attention received by P:mc.company_id=22956", color="#2c7fb8")
    n_tokens_q59 = len(failure_data["job_light_q59"]["attention_analysis_seed1"]["token_labels"])
    axes[1].axhline(1.0 / n_tokens_q59, color="#444", linestyle=":", label=f"Uniform (1/{n_tokens_q59})")
    axes[1].set_xticks(xa, a_lbls, fontsize=8.5)
    axes[1].set(ylabel="Mean incoming attention weight", title="(b) JOB-light #59: Attention mass on movie_companies tokens")
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig_09_job_light_q59_analysis.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)

    # Figure 5: Empty vs Non-Empty Bitmap Breakdown + Underestimation Calibration on independent_test
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    bb = eval_summary["workloads"]["independent_test"]["leakage_filtered"]["by_bitmap"]
    b_keys = [
        ("E0_postgres", "E0: PG", "#2c7fb8"),
        ("E2_mscn_matched", "E2: MSCN-M", "#636363"),
        ("E3_attn_stable", "E3: Attn", "#fdae6b"),
        ("E8_attn_adaptive", "E8: Attn+Adp", "#6baed6"),
        ("E11_attn_residual", "E11: Attn+Res", "#31a354"),
        ("E12_comb_attn", "E12: Comb-Attn", "#006d2c"),
        ("E12b_comb_mscn", "E12b: Comb-MSCN", "#00441b"),
    ]
    xb = np.arange(len(b_keys))
    e_p95 = [bb["empty_bitmap"]["metrics"][k]["p95"]["mean"] for k, _, _ in b_keys]
    ne_p95 = [bb["non_empty_bitmap"]["metrics"][k]["p95"]["mean"] for k, _, _ in b_keys]
    axes[0].bar(xb - 0.19, e_p95, 0.36, label=f"Empty 1k bitmap (n={bb['empty_bitmap']['n']})", color="#d95f02")
    axes[0].bar(xb + 0.19, ne_p95, 0.36, label=f"Non-empty 1k bitmap (n={bb['non_empty_bitmap']['n']})", color="#1b9e77")
    axes[0].set_yscale("log")
    axes[0].set_xticks(xb, [lbl for _, lbl, _ in b_keys], rotation=22, ha="right", fontsize=8.3)
    axes[0].set(ylabel="P95 Q-error (log scale)", title="(a) independent_test: Empty vs. Non-Empty 1k Bitmap P95")
    axes[0].legend(loc="upper right", fontsize=8)

    # Panel (b): Underestimation rate & mean signed log error across key architectures
    u_rates = [ov[k]["under_rate"]["mean"] * 100.0 for k, _, _ in b_keys]
    o_rates = [ov[k]["over_rate"]["mean"] * 100.0 for k, _, _ in b_keys]
    axes[1].bar(xb - 0.19, u_rates, 0.36, label="Underestimation %", color="#3182bd")
    axes[1].bar(xb + 0.19, o_rates, 0.36, label="Overestimation %", color="#e6550d")
    axes[1].axhline(50.0, color="#444", linestyle=":", linewidth=1.1)
    axes[1].set_xticks(xb, [lbl for _, lbl, _ in b_keys], rotation=22, ha="right", fontsize=8.3)
    axes[1].set(ylabel="Percentage of queries (%)", title="(b) independent_test: Underestimation vs. Overestimation Rate")
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig_09_error_distributions.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def run_branch09(
    cfg: PGConfig,
    *,
    seeds: list[int] = [1, 2, 3],
    n_warm_per_join: int = 40,
    n_exec_per_join: int = 10,
    skip_eval: bool = False,
) -> dict[str, Any]:
    verify_frozen_workloads()
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    nested_store = NestedSampleStore.load(ADAPTIVE_SAMPLES_DIR / f"seed{store.seed}", base_store=store)

    if skip_eval:
        from lca.research.runner import read_jsonl_records
        res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
        run_dir = RESEARCH_RUNS_DIR / BRANCH_ID
        eval_summary = json.loads((res_dir / "final_eval_summary.json").read_text(encoding="utf-8"))
        per_seed_records = {
            s: {w: read_jsonl_records(run_dir / f"seed{s}" / f"{w}.jsonl") for w in ("job-light", "independent_test")}
            for s in seeds
        }
    else:
        eval_summary, per_seed_records = run_final_evaluation(cfg, store, nested_store, seeds=seeds)
    failure_data = run_failure_analysis(cfg, store, nested_store, per_seed_records, seeds=seeds)
    runtime_data = run_runtime_benchmark(
        cfg, store, nested_store, n_warm_per_join=n_warm_per_join, n_exec_per_join=n_exec_per_join
    )
    figs = plot_branch09(eval_summary, failure_data, runtime_data)
    print(f"\nBranch 09 complete! Saved {len(figs)} figure files to {RESEARCH_RESULTS_DIR / BRANCH_ID / 'figures'}.", flush=True)
    return {"eval": eval_summary, "failure": failure_data, "runtime": runtime_data}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--warm-per-join", type=int, default=40)
    ap.add_argument("--exec-per-join", type=int, default=10)
    ap.add_argument("--skip-eval", action="store_true")
    add_pg_args(ap)
    args = ap.parse_args(argv)
    run_branch09(
        pg_config_from_args(args),
        seeds=args.seeds,
        n_warm_per_join=args.warm_per_join,
        n_exec_per_join=args.exec_per_join,
        skip_eval=args.skip_eval,
    )


if __name__ == "__main__":
    main()
