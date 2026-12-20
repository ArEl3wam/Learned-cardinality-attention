"""Branch 11: Compact, version-controlled research artifact exporter for offline reproducibility.

Exports exact benchmark workloads (8 workloads), full-precision raw predictions for all 21
estimators across all seeds, comprehensive experiment/checkpoint/environment metadata, and
canonical published summaries under `research_artifacts/` so an external researcher can
verify every numerical result from GitHub alone without PostgreSQL, PyTorch, GPU, or checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from lca.config import ROOT
from lca.data import _build_schema, _read_csv
from lca.db import DEFAULT_SAMPLES_DIR, PGConfig, add_pg_args, connect_pg, pg_config_from_args
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.research import (
    ADAPTIVE_SAMPLES_DIR,
    MANIFESTS_DIR,
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    TRAIN_MAX_CARDINALITY,
    TRAIN_SPLIT_SIZE,
)
from lca.research.adaptive_sampling import NestedSampleStore
from lca.research.branch09_final import (
    ALL_WORKLOADS,
    EXPERIMENT_MATRIX,
    POSITIVE_WORKLOADS,
    _predict_single_family_batch,
)
from lca.research.canonicalize import canonicalize_parsed, load_train_val_signatures
from lca.research.combined import extract_adaptive_detailed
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
    signed_log_error,
    summarize_per_query_records,
)
from lca.research.relational_attention import build_relation_batch
from lca.research.runner import (
    collect_pg_cache_metadata,
    compute_pg_metadata_digest,
    git_metadata,
    make_postgres_estimator,
    read_jsonl_records,
)
from lca.research.workloads import (
    compute_workload_fingerprint,
    load_workload_queries,
    verify_frozen_workloads,
)

ARTIFACTS_DIR: Path = ROOT / "research_artifacts"
ALL_8_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "legacy_unseen",
    "independent_dev",
    "independent_dev_zero",
    "independent_test",
    "independent_test_zero",
)
DETERMINISTIC_ESTIMATORS: frozenset[str] = frozenset({
    "E0_postgres",
    "E4_stat_pairwise",
    "E4b_stat_indep",
})
SYNTHETIC_VERIFY_PAIRS: tuple[str, ...] = (
    "E12b_comb_mscn__vs__E0_postgres",
    "E12b_comb_mscn__vs__E3_attn_stable",
    "E12b_comb_mscn__vs__E5_stat_hybrid",
    "E12_comb_attn__vs__E12b_comb_mscn",
    "E12_comb_attn__vs__E12c_comb_all5",
    "E3_attn_stable__vs__E2_mscn_matched",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_gzip_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic gzip (mtime=0) so checksums are reproducible across exports.
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with open(path, "wb") as f_raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f_raw, mtime=0) as gz:
            gz.write(raw)
    return path


def _write_gzip_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f_raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f_raw, mtime=0) as gz:
            import io
            text_stream = io.TextIOWrapper(gz, encoding="utf-8", newline="")
            writer = csv.writer(text_stream)
            writer.writerow(header)
            writer.writerows(rows)
            text_stream.flush()
            text_stream.detach()
    return path


def _git_branch_commits() -> dict[str, str | None]:
    branches = [
        "main",
        "lca_db_integration",
        "01-benchmark-corrections",
        "02-controlled-baselines",
        "03-statistical-fanout",
        "04-structural-features",
        "05-adaptive-sampling",
        "06-relational-attention",
        "07-residual-learning",
        "08-combined-model",
        "09-final-evaluation",
        "10-evaluation-corrections",
    ]
    out: dict[str, str | None] = {}
    for b in branches:
        try:
            r = subprocess.run(
                ["git", "rev-parse", b],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            out[b] = r.stdout.strip()
        except Exception:
            out[b] = None
    return out


def _collect_hardware_info() -> dict[str, Any]:
    cpu_name = platform.processor() or "unknown"
    ram_gb = None
    if platform.system() == "Windows":
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                ram_gb = round(st.ullTotalPhys / (1024 ** 3), 2)
        except Exception:
            pass
    gpu_info = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": props.name,
            "vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "cuda_version": torch.version.cuda,
        }
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_processor": cpu_name,
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "gpu": gpu_info,
    }


def _collect_dependency_versions() -> dict[str, str]:
    pkgs = ["torch", "numpy", "matplotlib", "sqlglot", "psycopg", "psycopg-binary", "pytest"]
    out: dict[str, str] = {}
    for p in pkgs:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


def export_reproducibility_artifacts(
    cfg: PGConfig,
    *,
    seeds: Sequence[int] = (1, 2, 3),
    out_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Export all 8 workloads, raw predictions (21 estimators x seeds), metadata, and summaries."""
    t_all = time.time()
    verify_frozen_workloads()
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    nested_store = NestedSampleStore.load(ADAPTIVE_SAMPLES_DIR / f"seed{store.seed}", base_store=store)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"

    tables_tr, joins_tr, preds_tr, labels_tr = _read_csv(ROOT / "data" / "train")
    schema = _build_schema(
        tables_tr[:TRAIN_SPLIT_SIZE],
        joins_tr[:TRAIN_SPLIT_SIZE],
        preds_tr[:TRAIN_SPLIT_SIZE],
        labels_tr[:TRAIN_SPLIT_SIZE],
    )
    join_stats = extract_join_statistics_from_training()
    stat_pair = StatisticalFanoutEstimator(join_stats, mode="pairwise", empty_alpha=0.5)
    stat_indep = StatisticalFanoutEstimator(join_stats, mode="independence", empty_alpha=0.5)
    train_sigs, val_sigs = load_train_val_signatures()
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    b09_run_dir = RESEARCH_RUNS_DIR / "09-final-evaluation"
    est_keys = [x[0] for x in EXPERIMENT_MATRIX]

    wl_manifest = json.loads((MANIFESTS_DIR / "workloads_manifest.json").read_text(encoding="utf-8"))
    adapt_manifest = json.loads((MANIFESTS_DIR / "adaptive_samples_manifest.json").read_text(encoding="utf-8"))

    workloads_meta: dict[str, Any] = {}
    published_workloads: dict[str, Any] = {}
    cross_check_b09: dict[str, dict[str, Any]] = {}
    model_seed_meta: dict[str, dict[str, Any]] = {}
    exported_wl_and_preds: dict[str, tuple[list[dict[str, Any]], dict[int, dict[str, np.ndarray]]]] = {}

    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        pg_meta = collect_pg_cache_metadata(conn)
        pg_digest = compute_pg_metadata_digest(pg_meta)

        for w in ALL_8_WORKLOADS:
            t_w = time.time()
            queries = load_workload_queries(w)
            wl_fp = compute_workload_fingerprint(queries)
            if w in wl_manifest.get("workloads", {}):
                assert wl_fp == wl_manifest["workloads"][w]["fingerprint"], f"Frozen fingerprint mismatch on {w}!"

            parsed = [parse_sql(q["raw_sql"]) for q in queries]
            canons = [canonicalize_parsed(pq) for pq in parsed]
            bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]
            tables_list = [pq.tables for pq in parsed]
            joins_list = [pq.joins for pq in parsed]
            preds_list = [pq.predicates for pq in parsed]
            n_joins = np.array([pq.num_joins for pq in parsed])

            # Base + adaptive features
            base6 = encode_parsed_queries(parsed, bms, schema)
            mt, mp, mj = base6[0].shape[1], base6[1].shape[1], base6[2].shape[1]
            rel_t = build_relation_batch(tables_list, preds_list, joins_list, mt, mp, mj)
            _, w_afeats, w_rcnts, w_sused, _ = extract_adaptive_detailed(
                tables_list, preds_list, nested_store, threshold=0, max_tier=100_000
            )
            st_pair_batch = stat_pair.estimate_batch(tables_list, bms)
            st_indep_batch = stat_indep.estimate_batch(tables_list, bms)

            # PostgreSQL validated v2 estimates
            pg_est = make_postgres_estimator(
                conn,
                name="E0_postgres",
                cache_path=pg_cache_dir / f"{w}.json",
                workload_name=w,
                workload_fingerprint=wl_fp,
                db_metadata=pg_meta,
            )
            pg_preds = np.array(
                [
                    max(float(pg_est.predict_single(pq, bm, {"query_id": q["query_id"], "canonical_query": cq})[0]), 1.0)
                    for q, pq, cq, bm in zip(queries, parsed, canons, bms)
                ],
                dtype=np.float64,
            )
            pg_est.metadata["flush_cache"]()

            # 1. Build rich workload record list (every required field!)
            wl_records: list[dict[str, Any]] = []
            for i, (q, pq, cq, bm) in enumerate(zip(queries, parsed, canons, bms)):
                actual = int(q["actual"])
                in_tr = cq.signature in train_sigs
                in_va = cq.signature in val_sigs
                matching = {tbl: int(bm[ti].sum()) for ti, tbl in enumerate(pq.tables)}
                empty_tbls = [tbl for tbl, cnt in matching.items() if cnt == 0]
                wl_records.append({
                    "query_id": q["query_id"],
                    "workload": w,
                    "raw_sql": q["raw_sql"],
                    "canonical_sql": cq.canonical_sql,
                    "canonical_hash": cq.query_hash,
                    "actual": actual,
                    "num_joins": pq.num_joins,
                    "num_tables": len(pq.tables),
                    "num_predicates": pq.num_predicates,
                    "ground_truth_method": q.get("ground_truth_method", "benchmark_csv"),
                    "in_train_90k": in_tr,
                    "in_val_10k": in_va,
                    "in_train_or_val": in_tr or in_va,
                    "matching_samples": matching,
                    "empty_bitmap_tables": empty_tbls,
                    "any_empty_bitmap": len(empty_tbls) > 0,
                    "adaptive_counts": {tbl: int(w_rcnts[i][ti]) for ti, tbl in enumerate(pq.tables)},
                    "adaptive_sizes": {tbl: int(w_sused[i][ti]) for ti, tbl in enumerate(pq.tables)},
                    "exceeds_train_max": actual > TRAIN_MAX_CARDINALITY,
                })

            # Verify fingerprint computed directly from exported workload records matches exactly!
            assert compute_workload_fingerprint(wl_records) == wl_fp
            wl_path = out_dir / "workloads" / f"{w}.json.gz"
            _write_gzip_json(wl_path, wl_records)

            # 2. Run all 21 estimators across seeds (full float64 precision!)
            preds_by_seed: dict[int, dict[str, np.ndarray]] = {}
            for s in seeds:
                pmap: dict[str, np.ndarray] = {
                    "E0_postgres": pg_preds,
                    "E4_stat_pairwise": st_pair_batch["cardinality"],
                    "E4b_stat_indep": st_indep_batch["cardinality"],
                }
                for key, _, fam, folder in EXPERIMENT_MATRIX:
                    if fam in ("postgres", "stat", "hybrid"):
                        continue
                    pc, info = _predict_single_family_batch(
                        fam, folder, s, parsed, bms, w_afeats, base6, rel_t, store, nested_store, models_root, dev
                    )
                    pmap[key] = np.asarray(pc, dtype=np.float64)
                    model_seed_meta.setdefault(key, {})[str(s)] = info
                hyb_cards, _ = hybrid_combine(
                    st_pair_batch["cardinality"],
                    pmap["E3_attn_stable"],
                    n_joins,
                    st_pair_batch["used_empty_fallback"],
                )
                pmap["E5_stat_hybrid"] = np.asarray(hyb_cards, dtype=np.float64)
                preds_by_seed[s] = pmap

            # Cross-check against persisted Branch 09 JSONLs for all 7 Branch 09 workloads!
            if w in ALL_WORKLOADS:
                max_rel_diff = 0.0
                max_abs_diff = 0.0
                mismatches_gt_1e2 = 0
                for s in seeds:
                    b09_recs = read_jsonl_records(b09_run_dir / f"seed{s}" / f"{w}.jsonl")
                    assert len(b09_recs) == len(queries)
                    for i, br in enumerate(b09_recs):
                        for en in est_keys:
                            v_new = max(float(preds_by_seed[s][en][i]), 1.0)
                            v_old = float(br["predictions"][en])
                            ad = abs(v_new - v_old)
                            rd = ad / max(v_old, 1.0)
                            max_abs_diff = max(max_abs_diff, ad)
                            max_rel_diff = max(max_rel_diff, rd)
                            if rd > 1e-4 and ad > 1e-2:
                                mismatches_gt_1e2 += 1
                cross_check_b09[w] = {
                    "max_abs_diff_vs_branch09_jsonl": round(max_abs_diff, 6),
                    "max_rel_diff_vs_branch09_jsonl": round(max_rel_diff, 8),
                    "mismatches_gt_tol": mismatches_gt_1e2,
                }
                assert mismatches_gt_1e2 == 0, f"Checkpoint prediction drift detected on {w}: {cross_check_b09[w]}"

            # 3. Write compact full-precision gzipped CSV of raw predictions
            # Deterministic models stored once (train_seed="deterministic"); seeded models stored for seeds 1, 2, 3.
            pred_rows: list[list[Any]] = []
            for key in est_keys:
                if key in DETERMINISTIC_ESTIMATORS:
                    arr = preds_by_seed[seeds[0]][key]
                    for i, rec in enumerate(wl_records):
                        pv = max(float(arr[i]), 1.0)
                        pred_rows.append([w, rec["query_id"], key, "deterministic", store.seed, rec["actual"], f"{pv:.12g}"])
                else:
                    for s in seeds:
                        arr = preds_by_seed[s][key]
                        for i, rec in enumerate(wl_records):
                            pv = max(float(arr[i]), 1.0)
                            pred_rows.append([w, rec["query_id"], key, str(s), store.seed, rec["actual"], f"{pv:.12g}"])

            pred_path = out_dir / "predictions" / f"{w}.csv.gz"
            _write_gzip_csv(
                pred_path,
                ["workload", "query_id", "model_id", "train_seed", "sample_seed", "actual", "predicted"],
                pred_rows,
            )

            # Save in memory for exact full-precision paired statistical computation below
            exported_wl_and_preds[w] = (wl_records, preds_by_seed)

            # 4. Compute canonical published summary directly from these exact full-precision predictions
            per_seed_summaries: dict[int, dict[str, Any]] = {}
            for s in seeds:
                recs_s = []
                for i, rec in enumerate(wl_records):
                    actual = rec["actual"]
                    preds_i, qerrs_i, sqerrs_i, sles_i, dirs_i = {}, {}, {}, {}, {}
                    for en in est_keys:
                        pv = max(float(preds_by_seed[s][en][i]), 1.0)
                        preds_i[en] = pv
                        qe, sqe = compute_qerror(pv, actual)
                        qerrs_i[en] = float(qe) if qe is not None else None
                        sqerrs_i[en] = float(sqe)
                        sles_i[en] = signed_log_error(pv, actual)
                        dirs_i[en] = error_direction(pv, actual)
                    recs_s.append({
                        **rec,
                        "predictions": preds_i,
                        "qerrors": qerrs_i,
                        "shifted_qerrors": sqerrs_i,
                        "signed_log_errors": sles_i,
                        "error_directions": dirs_i,
                    })
                clean_s = [r for r in recs_s if not r["in_train_or_val"]]
                per_seed_summaries[s] = {
                    "original": summarize_per_query_records(recs_s, est_keys),
                    "leakage_filtered": summarize_per_query_records(clean_s, est_keys),
                }

            w_pub: dict[str, Any] = {}
            for mode in ("original", "leakage_filtered"):
                r0 = per_seed_summaries[seeds[0]][mode]
                m_out: dict[str, Any] = {
                    "total_queries": r0["total_queries"],
                    "positive_queries": r0["positive_queries"],
                    "zero_cardinality_queries": r0["zero_cardinality_queries"],
                    "overall": {
                        en: aggregate_seed_dicts(
                            [per_seed_summaries[s][mode]["overall"][en] for s in seeds],
                            keys=("median", "mean", "geo_mean", "p90", "p95", "p99", "max", "under_rate", "over_rate", "exact_rate", "mean_signed_log_err"),
                            ddof=1,
                        )
                        for en in est_keys
                    },
                }
                for grp in ("by_joins", "by_predicates", "by_actual_range", "by_bitmap", "by_train_range"):
                    m_out[grp] = {
                        gk: {
                            "n": r0[grp][gk][est_keys[0]]["n"],
                            "metrics": {
                                en: aggregate_seed_dicts(
                                    [per_seed_summaries[s][mode][grp][gk][en] for s in seeds],
                                    keys=("median", "mean", "geo_mean", "p90", "p95", "p99", "max", "under_rate", "over_rate"),
                                    ddof=1,
                                )
                                for en in est_keys
                            },
                        }
                        for gk in r0[grp].keys()
                    }
                z0 = r0["zero_cardinality"]
                if z0["n"] > 0:
                    m_out["zero_cardinality"] = {
                        "n": z0["n"],
                        "convention": z0["convention"],
                        "shifted_qerror": {
                            en: aggregate_seed_dicts(
                                [per_seed_summaries[s][mode]["zero_cardinality"]["shifted_qerror"][en] for s in seeds],
                                keys=("median", "mean", "geo_mean", "p90", "p95", "p99", "max"),
                                ddof=1,
                            )
                            for en in est_keys
                        },
                    }
                w_pub[mode] = m_out
            published_workloads[w] = w_pub

            workloads_meta[w] = {
                "workload": w,
                "n_queries": len(wl_records),
                "positive_queries": sum(1 for r in wl_records if r["actual"] >= 1),
                "zero_cardinality_queries": sum(1 for r in wl_records if r["actual"] == 0),
                "overlap_train_90k": sum(1 for r in wl_records if r["in_train_90k"]),
                "overlap_val_10k": sum(1 for r in wl_records if r["in_val_10k"]),
                "overlap_train_or_val": sum(1 for r in wl_records if r["in_train_or_val"]),
                "leakage_free_queries": sum(1 for r in wl_records if not r["in_train_or_val"]),
                "empty_1k_bitmap_queries": sum(1 for r in wl_records if r["any_empty_bitmap"]),
                "exceeds_train_max_queries": sum(1 for r in wl_records if r["exceeds_train_max"]),
                "fingerprint": wl_fp,
                "is_original_frozen_workload": w in wl_manifest.get("workloads", {}),
                "predictions_provenance": (
                    "Exact full-precision predictions regenerated from frozen Branches 02-08 checkpoints and cross-checked against Branch 09 JSONLs (0 mismatches)."
                    if w in ALL_WORKLOADS
                    else "Evaluated on Branch 11 from identical frozen Branches 02-08 checkpoints + validated PG v2 cache (Branch 09 did not include legacy_unseen; Branch 01 legacy 3-baseline predictions also preserved separately)."
                ),
                "workload_file": f"workloads/{w}.json.gz",
                "predictions_file": f"predictions/{w}.csv.gz",
            }
            print(
                f"  Exported {w:22s}: n={len(wl_records):4d} | rows={len(pred_rows):6d} | "
                f"wl={wl_path.stat().st_size/1024:6.1f}KB | pred={pred_path.stat().st_size/1024:7.1f}KB ({time.time() - t_w:.1f}s)",
                flush=True,
            )

    # Also preserve Branch 01's original legacy_unseen 3-baseline predictions (postgres, mscn_s1, attn_s1)
    b01_lu_path = RESEARCH_RUNS_DIR / "01-benchmark-corrections" / "legacy_unseen.jsonl"
    if b01_lu_path.exists():
        b01_recs = read_jsonl_records(b01_lu_path)
        b01_rows = []
        for est_b01 in ("postgres", "mscn_s1", "attn_s1"):
            tseed = "deterministic" if est_b01 == "postgres" else "1"
            for r in b01_recs:
                b01_rows.append([
                    "legacy_unseen", r["query_id"], f"branch01_{est_b01}", tseed, r["sample_seed"],
                    int(r["actual"]), f"{float(r['predictions'][est_b01]):.12g}",
                ])
        _write_gzip_csv(
            out_dir / "predictions" / "legacy_unseen_branch01_baselines.csv.gz",
            ["workload", "query_id", "model_id", "train_seed", "sample_seed", "actual", "predicted"],
            b01_rows,
        )

    # 5. Export comprehensive models metadata (all 21 estimators + all 54 checkpoint SHA-256 fingerprints!)
    models_meta_out: dict[str, Any] = {}
    for key, label, fam, folder in EXPERIMENT_MATRIX:
        entry: dict[str, Any] = {
            "model_id": key,
            "label": label,
            "family": fam,
            "source_folder": folder,
            "deterministic": key in DETERMINISTIC_ESTIMATORS,
            "checkpoint_selection_criterion": (
                None if key in DETERMINISTIC_ESTIMATORS
                else "Lowest validation geometric-mean Q-error on data/train.csv[90000:100000] (best_val=True)"
            ),
            "train_split": {"file": "data/train.csv", "train_rows": "0..89999 (90,000)", "val_rows": "90000..99999 (10,000)"},
            "sample_seed": store.seed,
            "sample_1k_fingerprint": store.fingerprint,
            "nested_100k_fingerprint": nested_store.fingerprint if fam in ("adaptive", "combined") else None,
            "seeds": {},
        }
        if fam in ("base", "struct", "adaptive", "relational", "residual", "combined"):
            for s in seeds:
                ckpt_p = models_root / folder / f"seed{s}.pt"
                json_p = models_root / folder / f"seed{s}.json"
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                jmeta = json.loads(json_p.read_text(encoding="utf-8")) if json_p.exists() else {}
                entry["params"] = int(ck.get("params", sum(t.numel() for t in ck["model_state"].values())))
                entry["config"] = ck.get("config")
                if "combined_config" in ck:
                    entry["combined_config"] = ck["combined_config"]
                if "rel_mode" in ck:
                    entry["rel_mode"] = ck["rel_mode"]
                if "groups" in ck:
                    entry["structural_groups"] = ck["groups"]
                if "residual_loss" in ck:
                    entry["residual_loss"] = ck["residual_loss"]
                entry["seeds"][str(s)] = {
                    "checkpoint_relpath": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"),
                    "checkpoint_sha256": sha256_file(ckpt_p),
                    "checkpoint_bytes": ckpt_p.stat().st_size,
                    "best_epoch": ck.get("best_epoch", jmeta.get("best_epoch")),
                    "train_seconds": ck.get("train_seconds", jmeta.get("train_seconds")),
                    "validation_overall": jmeta.get("validation_overall"),
                    "source_git": ck.get("git", jmeta.get("git")),
                }
        elif fam == "hybrid":
            entry["params"] = models_meta_out["E3_attn_stable"]["params"]
            entry["routing_rule"] = "Use E4_stat_pairwise when num_joins >= 3 and no empty 1k bitmap; else E3_attn_stable."
            entry["depends_on"] = ["E4_stat_pairwise", "E3_attn_stable"]
            entry["seeds"] = {str(s): {"backed_by_checkpoint_sha256": models_meta_out["E3_attn_stable"]["seeds"][str(s)]["checkpoint_sha256"]} for s in seeds}
        elif fam == "stat":
            entry["params"] = 0
            entry["stat_mode"] = folder
            entry["empty_alpha"] = 0.5
            entry["join_statistics_source"] = join_stats.source
            entry["join_statistics"] = join_stats.to_dict()
        else:
            entry["params"] = 0
            entry["postgres_server_version"] = pg_meta["server_version"]
            entry["postgres_metadata_digest"] = pg_digest
        models_meta_out[key] = entry

    meta_dir = out_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "models_metadata.json").write_bytes((json.dumps(models_meta_out, indent=2) + "\n").encode("utf-8"))

    wl_meta_payload = {
        "format_version": 1,
        "train_max_cardinality": TRAIN_MAX_CARDINALITY,
        "train_split_size": TRAIN_SPLIT_SIZE,
        "val_split_size": 10_000,
        "sample_seed": store.seed,
        "sample_1k_fingerprint": store.fingerprint,
        "nested_100k_fingerprint": nested_store.fingerprint,
        "nested_samples_tiers": adapt_manifest["tiers"],
        "nested_samples_ram_mb": adapt_manifest["memory_mb_by_tier"],
        "branch09_prediction_crosscheck": cross_check_b09,
        "workloads": workloads_meta,
    }
    (meta_dir / "workloads_metadata.json").write_bytes((json.dumps(wl_meta_payload, indent=2) + "\n").encode("utf-8"))

    env_meta = {
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "git_current": git_metadata(),
        "branch_commits": _git_branch_commits(),
        "python_version": sys.version,
        "dependencies": _collect_dependency_versions(),
        "hardware": _collect_hardware_info(),
        "postgres": {
            "metadata_digest": pg_digest,
            "server_version": pg_meta["server_version"],
            "planner_settings": pg_meta["planner_settings"],
            "table_stats": pg_meta["table_stats"],
        },
        "reproduction_commands": {
            "offline_verification": "python scripts/verify_research_results.py --all",
            "full_test_suite": "pytest tests/ -v",
            "branch10_corrections": "python -m lca.research.branch10_corrections",
            "branch11_export": "python -m lca.research.branch11_export",
        },
    }
    (meta_dir / "environment_metadata.json").write_bytes((json.dumps(env_meta, indent=2) + "\n").encode("utf-8"))

    # 6. Compute canonical paired statistical comparisons directly from the exact exported full-precision predictions
    from lca.research.branch10_corrections import COMPARISON_PAIRS

    def _qmat(wname: str, idxs: list[int], model_key: str, *, shifted: bool = False) -> np.ndarray:
        recs_w, p_by_s = exported_wl_and_preds[wname]
        act = np.array([int(recs_w[i]["actual"]) for i in idxs], dtype=np.float64)
        rows_s = []
        for s in seeds:
            pv = np.maximum(np.array([float(p_by_s[s][model_key][i]) for i in idxs], dtype=np.float64), 1.0)
            if shifted:
                rows_s.append(pv)
            else:
                rows_s.append(np.maximum(pv / act, act / pv))
        return np.stack(rows_s, axis=0)

    print("\nComputing exact full-precision paired comparisons for published_summaries.json.gz...", flush=True)
    paired_for_verification: dict[str, dict[str, Any]] = {}
    for w in POSITIVE_WORKLOADS:
        recs_w, _ = exported_wl_and_preds[w]
        clean_idx = [i for i, r in enumerate(recs_w) if int(r["actual"]) >= 1 and not bool(r["in_train_or_val"])]
        pairs_w = (
            [tuple(pk.split("__vs__", 1)) for pk in SYNTHETIC_VERIFY_PAIRS]
            if w == "synthetic"
            else list(COMPARISON_PAIRS)
        )
        paired_for_verification[w] = {}
        for ma, mb in pairs_w:
            paired_for_verification[w][f"{ma}__vs__{mb}"] = paired_bootstrap_comparison(
                _qmat(w, clean_idx, ma),
                _qmat(w, clean_idx, mb),
                n_bootstrap=DEFAULT_BOOTSTRAP_RESAMPLES,
                n_permutations=DEFAULT_PERMUTATIONS,
                seed=42,
                include_per_query_geomean=False,
            )
        annotate_family_multiple_comparisons(paired_for_verification[w])

    t_recs0, _ = exported_wl_and_preds["independent_test"]
    z_recs0, _ = exported_wl_and_preds["independent_test_zero"]
    strat_defs = {
        "joins_3": ("independent_test", [i for i, r in enumerate(t_recs0) if r["num_joins"] == 3], False, [("E12_comb_attn", "E12b_comb_mscn"), ("E12_comb_attn", "E11_attn_residual"), ("E12b_comb_mscn", "E10b_mscn_matched_residual"), ("E3_attn_stable", "E2_mscn_matched")]),
        "joins_4": ("independent_test", [i for i, r in enumerate(t_recs0) if r["num_joins"] == 4], False, [("E12_comb_attn", "E12b_comb_mscn"), ("E12_comb_attn", "E11_attn_residual"), ("E12b_comb_mscn", "E10b_mscn_matched_residual"), ("E3_attn_stable", "E2_mscn_matched")]),
        "joins_3_and_4": ("independent_test", [i for i, r in enumerate(t_recs0) if r["num_joins"] in (3, 4)], False, [("E12_comb_attn", "E12b_comb_mscn"), ("E12b_comb_mscn", "E3_attn_stable"), ("E12_comb_attn", "E3_attn_stable")]),
        "beyond_train_max": ("independent_test", [i for i, r in enumerate(t_recs0) if int(r["actual"]) > TRAIN_MAX_CARDINALITY], False, [("E12b_comb_mscn", "E3_attn_stable"), ("E12_comb_attn", "E3_attn_stable"), ("E12b_comb_mscn", "E4_stat_pairwise"), ("E12b_comb_mscn", "E5_stat_hybrid"), ("E12b_comb_mscn", "E12_comb_attn")]),
        "empty_1k_bitmap": ("independent_test", [i for i, r in enumerate(t_recs0) if bool(r["any_empty_bitmap"])], False, [("E8_attn_adaptive", "E3_attn_stable"), ("E12_comb_attn", "E11_attn_residual"), ("E12b_comb_mscn", "E10b_mscn_matched_residual"), ("E12b_comb_mscn", "E12_comb_attn")]),
        "independent_test_zero_shifted": ("independent_test_zero", list(range(len(z_recs0))), True, [("E8_attn_adaptive", "E3_attn_stable"), ("E12_comb_attn", "E11_attn_residual"), ("E12b_comb_mscn", "E10b_mscn_matched_residual"), ("E12b_comb_mscn", "E12_comb_attn"), ("E12b_comb_mscn", "E0_postgres"), ("E12_comb_attn", "E12c_comb_all5")]),
    }
    strat_paired: dict[str, dict[str, Any]] = {}
    for sname, (sw, s_idxs, is_sh, spairs) in strat_defs.items():
        strat_paired[sname] = {}
        for ma, mb in spairs:
            strat_paired[sname][f"{ma}__vs__{mb}"] = paired_bootstrap_comparison(
                _qmat(sw, s_idxs, ma, shifted=is_sh),
                _qmat(sw, s_idxs, mb, shifted=is_sh),
                n_bootstrap=DEFAULT_BOOTSTRAP_RESAMPLES,
                n_permutations=DEFAULT_PERMUTATIONS,
                seed=42,
                include_per_query_geomean=False,
            )
        annotate_family_multiple_comparisons(strat_paired[sname])

    published_payload = {
        "format_version": 1,
        "source_branch": "11-reproducibility",
        "seeds": list(seeds),
        "sample_seed": store.seed,
        "train_max_cardinality": TRAIN_MAX_CARDINALITY,
        "std_ddof": 1,
        "paired_test_config": {
            "n_bootstrap": DEFAULT_BOOTSTRAP_RESAMPLES,
            "n_permutations": DEFAULT_PERMUTATIONS,
            "seed": 42,
            "unit_of_observation": "query",
            "target_statistic": "seed_mean_of_metrics",
        },
        "workloads": published_workloads,
        "paired_comparisons_clean": paired_for_verification,
        "stratified_independent_test_paired": strat_paired,
    }
    # Remove legacy uncompressed published_summaries.json if present and store compact gzipped JSON (~400 KB)
    old_uncomp = meta_dir / "published_summaries.json"
    if old_uncomp.exists():
        old_uncomp.unlink()
    _write_gzip_json(meta_dir / "published_summaries.json.gz", published_payload)

    print(f"\nExported all Branch 11 research artifacts to {out_dir} in {time.time() - t_all:.1f}s.", flush=True)
    return {"workloads_meta": wl_meta_payload, "models_count": len(models_meta_out)}


def build_artifact_inventory(out_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Generate SHA-256 checksums and file sizes for every file in `research_artifacts/`."""
    inv_path = out_dir / "artifact_inventory.json"
    files: list[dict[str, Any]] = []
    total_bytes = 0
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p == inv_path:
            continue
        rel = str(p.relative_to(out_dir)).replace("\\", "/")
        sz = p.stat().st_size
        total_bytes += sz
        files.append({
            "path": rel,
            "bytes": sz,
            "sha256": sha256_file(p),
        })
    payload = {
        "format_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "root": "research_artifacts",
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 3),
        "files": files,
    }
    inv_path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--inventory-only", action="store_true")
    add_pg_args(ap)
    args = ap.parse_args(argv)
    if not args.inventory_only:
        export_reproducibility_artifacts(pg_config_from_args(args), seeds=args.seeds)
    inv = build_artifact_inventory()
    print(f"Artifact inventory: {inv['file_count']} files, {inv['total_mb']:.3f} MB total.", flush=True)


if __name__ == "__main__":
    main()
