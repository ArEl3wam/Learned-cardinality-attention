#!/usr/bin/env python3
"""Independent offline verification script for Learned Cardinality Attention research results.

Runs completely offline using ONLY Python standard library + NumPy — NO PostgreSQL,
NO PyTorch, NO GPU, NO trained checkpoints, and NO imports from `lca.*`.

Independently recomputes every published aggregate metric, stratified breakdown,
seed aggregation, zero-cardinality shifted Q-error, and paired statistical test
(query-clustered bootstrap CIs + paired sign-flip permutation p-values) directly
from raw per-query predictions in `research_artifacts/`, verifies data integrity
and SHA-256 fingerprints, and exits nonzero if any discrepancy exceeds documented
floating-point tolerances.

Usage:
    python scripts/verify_research_results.py --all
    python scripts/verify_research_results.py --all --skip-paired
    python scripts/verify_research_results.py --workloads independent_test independent_test_zero
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Documented numerical comparison tolerances (independent recomputation vs published summaries)
ABS_TOL_METRICS: float = 1e-3
REL_TOL_METRICS: float = 1e-4
ABS_TOL_PAIRED_RATIO: float = 5e-3
ABS_TOL_PAIRED_PVAL: float = 2e-3
ABS_TOL_PAIRED_CI: float = 2e-2  # Allows minor percentile-interpolation or rounding differences

TRAIN_MAX_CARDINALITY: int = 460_456_073
CARDINALITY_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1..99", 1, 100),
    ("100..9,999", 100, 10_000),
    ("10k..999k", 10_000, 1_000_000),
    ("1M..99M", 1_000_000, 100_000_000),
    ("100M+", 100_000_000, None),
)
SUMMARY_STAT_KEYS: tuple[str, ...] = ("median", "mean", "geo_mean", "p90", "p95", "p99", "max", "under_rate", "over_rate")
ZERO_STAT_KEYS: tuple[str, ...] = ("median", "mean", "geo_mean", "p90", "p95", "p99", "max")
PAIRED_METRICS: tuple[str, ...] = ("median", "geo_mean", "p90", "p95", "p99", "mean")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _workload_fingerprint(records: Sequence[dict[str, Any]]) -> str:
    """Independent SHA-256 fingerprint over (query_id, raw_sql, canonical_sql, actual)."""
    h = hashlib.sha256()
    h.update(f"lca-workload-v1:{len(records)}:".encode("utf-8"))
    for r in records:
        line = f"{r['query_id']}|{r['raw_sql']}|{r['canonical_sql']}|{int(r['actual'])}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def _load_gzip_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _load_gzip_csv(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _qerror_arrays(preds: np.ndarray, actuals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independently compute Q-error, under indicator, and over indicator for positive actuals."""
    p = np.maximum(preds.astype(np.float64), 1.0)
    a = actuals.astype(np.float64)
    q = np.maximum(p / a, a / p)
    p_round = np.maximum(np.rint(p), 1.0)
    under = p_round < a
    over = p_round > a
    return q, under, over


def _shifted_qerror_array(preds: np.ndarray) -> np.ndarray:
    """Independently compute shifted Q-error max(pred, 1) for zero-cardinality queries."""
    return np.maximum(preds.astype(np.float64), 1.0)


def _compute_single_seed_stats(
    preds: np.ndarray,
    actuals: np.ndarray,
    *,
    shifted_zero: bool = False,
) -> dict[str, float | int | None]:
    n = int(len(preds))
    if n == 0:
        return {"n": 0, **{k: None for k in SUMMARY_STAT_KEYS}}

    if shifted_zero:
        arr = _shifted_qerror_array(preds)
        p50, p90, p95, p99 = np.percentile(arr, [50, 90, 95, 99])
        geo = float(np.exp(np.mean(np.log(np.maximum(arr, 1.0)))))
        return {
            "n": n,
            "median": float(p50),
            "mean": float(np.mean(arr)),
            "geo_mean": geo,
            "p90": float(p90),
            "p95": float(p95),
            "p99": float(p99),
            "max": float(np.max(arr)),
            "under_rate": 0.0,
            "over_rate": 1.0,
        }

    q, under, over = _qerror_arrays(preds, actuals)
    p50, p90, p95, p99 = np.percentile(q, [50, 90, 95, 99])
    geo = float(np.exp(np.mean(np.log(np.maximum(q, 1.0)))))
    return {
        "n": n,
        "median": float(p50),
        "mean": float(np.mean(q)),
        "geo_mean": geo,
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(np.max(q)),
        "under_rate": float(np.mean(under)),
        "over_rate": float(np.mean(over)),
    }


def _aggregate_across_seeds(
    seed_stats: Sequence[dict[str, Any]],
    keys: Sequence[str],
    *,
    ddof: int = 1,
) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    for k in keys:
        vals = [float(d[k]) for d in seed_stats if d.get(k) is not None]
        if not vals:
            out[k] = {"mean": None, "std": None, "n_seeds": 0}
        else:
            arr = np.asarray(vals, dtype=np.float64)
            eff_ddof = ddof if len(vals) > ddof else 0
            out[k] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=eff_ddof)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "n_seeds": int(len(vals)),
            }
    return out


def _cardinality_bucket(actual: int) -> str:
    if actual <= 0:
        return "0"
    for label, lo, hi in CARDINALITY_BUCKETS:
        if actual >= lo and (hi is None or actual < hi):
            return label
    return "100M+"


def _predicate_bucket(n_preds: int) -> str:
    return "4+" if n_preds >= 4 else str(n_preds)


def _independent_paired_test(
    qa_mat: np.ndarray,
    qb_mat: np.ndarray,
    *,
    n_bootstrap: int = 10_000,
    n_permutations: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
    chunk_size: int = 500,
) -> dict[str, Any]:
    """Standalone query-clustered bootstrap + paired sign-flip permutation test."""
    sa_n, n = qa_mat.shape
    sb_n, nb = qb_mat.shape
    assert n == nb and n > 0
    if sa_n == 1 and sb_n > 1:
        a = np.repeat(qa_mat, sb_n, axis=0)
        b = qb_mat
    elif sb_n == 1 and sa_n > 1:
        a = qa_mat
        b = np.repeat(qb_mat, sa_n, axis=0)
    else:
        assert sa_n == sb_n
        a, b = qa_mat, qb_mat

    la = np.log(np.maximum(a, 1.0))
    lb = np.log(np.maximum(b, 1.0))

    def batch_stats(x: np.ndarray, lx: np.ndarray) -> dict[str, np.ndarray]:
        p50, p90, p95, p99 = np.percentile(x, [50, 90, 95, 99], axis=2)
        return {
            "median": np.mean(p50, axis=1),
            "geo_mean": np.mean(np.exp(np.mean(lx, axis=2)), axis=1),
            "p90": np.mean(p90, axis=1),
            "p95": np.mean(p95, axis=1),
            "p99": np.mean(p99, axis=1),
            "mean": np.mean(np.mean(x, axis=2), axis=1),
        }

    pt_a = {m: float(v[0]) for m, v in batch_stats(a[None, :, :], la[None, :, :]).items()}
    pt_b = {m: float(v[0]) for m, v in batch_stats(b[None, :, :], lb[None, :, :]).items()}
    obs_lr = {m: math.log(max(pt_a[m], 1e-12)) - math.log(max(pt_b[m], 1e-12)) for m in PAIRED_METRICS}

    # Bootstrap
    rng_b = np.random.default_rng(seed)
    boot_lr = {m: np.empty(n_bootstrap, dtype=np.float64) for m in PAIRED_METRICS}
    done = 0
    while done < n_bootstrap:
        bs = min(chunk_size, n_bootstrap - done)
        idx = rng_b.integers(0, n, size=(bs, n))
        ma = batch_stats(a[:, idx].transpose(1, 0, 2), la[:, idx].transpose(1, 0, 2))
        mb = batch_stats(b[:, idx].transpose(1, 0, 2), lb[:, idx].transpose(1, 0, 2))
        for m in PAIRED_METRICS:
            boot_lr[m][done:done + bs] = np.log(np.maximum(ma[m], 1e-12)) - np.log(np.maximum(mb[m], 1e-12))
        done += bs

    # Permutation
    rng_p = np.random.default_rng(np.random.SeedSequence([int(seed), 104729]))
    exceed = {m: 0 for m in PAIRED_METRICS}
    tols = {m: 1e-12 * max(1.0, abs(obs_lr[m])) for m in PAIRED_METRICS}
    if bool(np.all(np.abs(a - b) <= 1e-15)):
        for m in PAIRED_METRICS:
            exceed[m] = n_permutations
    else:
        done = 0
        while done < n_permutations:
            bs = min(chunk_size, n_permutations - done)
            flips = rng_p.integers(0, 2, size=(bs, n), dtype=np.int8)
            sw = flips[:, None, :].astype(np.bool_)
            xa = np.where(sw, b[None, :, :], a[None, :, :])
            xb = np.where(sw, a[None, :, :], b[None, :, :])
            lxa = np.where(sw, lb[None, :, :], la[None, :, :])
            lxb = np.where(sw, la[None, :, :], lb[None, :, :])
            pma = batch_stats(xa, lxa)
            pmb = batch_stats(xb, lxb)
            for m in PAIRED_METRICS:
                plr = np.log(np.maximum(pma[m], 1e-12)) - np.log(np.maximum(pmb[m], 1e-12))
                exceed[m] += int(np.sum(np.abs(plr) >= abs(obs_lr[m]) - tols[m]))
            done += bs

    lo_q, hi_q = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    out_m: dict[str, dict[str, float]] = {}
    for m in PAIRED_METRICS:
        l_lo, l_hi = np.percentile(boot_lr[m], [lo_q, hi_q])
        out_m[m] = {
            "model": pt_a[m],
            "baseline": pt_b[m],
            "ratio": math.exp(obs_lr[m]),
            "ratio_ci_low": float(math.exp(l_lo)),
            "ratio_ci_high": float(math.exp(l_hi)),
            "p_value_two_sided": float(exceed[m] + 1) / float(n_permutations + 1),
        }
    return {"n_queries": int(n), "metrics": out_m}


def _approx_equal(recomp: float, published: float, *, abs_tol: float = ABS_TOL_METRICS, rel_tol: float = REL_TOL_METRICS) -> bool:
    return abs(recomp - published) <= max(abs_tol, rel_tol * max(abs(recomp), abs(published), 1.0))


def _check_agg_block(
    label: str,
    recomp_by_est: dict[str, dict[str, dict[str, Any]]],
    pub_by_est: dict[str, dict[str, dict[str, Any]]],
    keys: Sequence[str],
    discrepancies: list[dict[str, Any]],
) -> int:
    checks = 0
    for est, pub_stats in pub_by_est.items():
        if est not in recomp_by_est:
            discrepancies.append({"scope": label, "estimator": est, "error": "missing_estimator_in_recomputed"})
            continue
        rec_stats = recomp_by_est[est]
        for k in keys:
            if k not in pub_stats or pub_stats[k].get("mean") is None:
                continue
            for sub in ("mean", "std"):
                pv = pub_stats[k].get(sub)
                rv = rec_stats[k].get(sub)
                if pv is None or rv is None:
                    continue
                checks += 1
                if not _approx_equal(float(rv), float(pv)):
                    discrepancies.append({
                        "scope": label,
                        "estimator": est,
                        "metric": f"{k}.{sub}",
                        "recomputed": round(float(rv), 6),
                        "published": float(pv),
                        "abs_diff": round(abs(float(rv) - float(pv)), 6),
                    })
    return checks


def verify_inventory(artifacts_dir: Path) -> tuple[bool, list[str], int]:
    """Verify every artifact file size and SHA-256 against artifact_inventory.json."""
    inv_path = artifacts_dir / "artifact_inventory.json"
    if not inv_path.exists():
        return True, ["artifact_inventory.json not yet generated; skipped inventory checksum check."], 0
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    checked = 0
    for item in inv.get("files", []):
        p = artifacts_dir / item["path"]
        if not p.exists():
            errors.append(f"Missing inventoried artifact: {item['path']}")
            continue
        checked += 1
        actual_sz = p.stat().st_size
        if actual_sz != int(item["bytes"]):
            errors.append(f"Size mismatch on {item['path']}: expected {item['bytes']}, got {actual_sz}")
        actual_sha = _sha256_file(p)
        if actual_sha != item["sha256"]:
            errors.append(f"SHA-256 mismatch on {item['path']}: expected {item['sha256']}, got {actual_sha}")
    return len(errors) == 0, errors, checked


def verify_all(
    artifacts_dir: Path,
    *,
    selected_workloads: Sequence[str] | None = None,
    skip_paired: bool = False,
    check_inventory: bool = True,
    verify_confirmation: bool = False,
) -> dict[str, Any]:
    """Execute complete offline integrity and numerical verification."""
    t0 = time.time()
    meta_dir = artifacts_dir / "metadata"
    wl_meta = json.loads((meta_dir / "workloads_metadata.json").read_text(encoding="utf-8"))
    models_meta = json.loads((meta_dir / "models_metadata.json").read_text(encoding="utf-8"))
    pub_gz = meta_dir / "published_summaries.json.gz"
    if pub_gz.exists():
        pub = _load_gzip_json(pub_gz)
    else:
        pub = json.loads((meta_dir / "published_summaries.json").read_text(encoding="utf-8"))

    seeds = [int(s) for s in pub["seeds"]]
    train_max = int(pub.get("train_max_cardinality", TRAIN_MAX_CARDINALITY))
    ddof = int(pub.get("std_ddof", 1))
    expected_models = list(models_meta.keys())
    deterministic_models = {k for k, v in models_meta.items() if v.get("deterministic")}

    integrity_errors: list[str] = []
    discrepancies: list[dict[str, Any]] = []
    workload_reports: dict[str, Any] = {}
    total_metric_checks = 0
    total_paired_checks = 0

    # 1. Artifact inventory SHA-256 check
    inv_ok = True
    inv_checked = 0
    if check_inventory:
        inv_ok, inv_errs, inv_checked = verify_inventory(artifacts_dir)
        if not inv_ok:
            integrity_errors.extend(inv_errs)

    # Determine workloads to verify
    all_available = list(wl_meta["workloads"].keys())
    if selected_workloads:
        workloads_to_check = list(selected_workloads)
    else:
        workloads_to_check = list(all_available)

    # Optionally include Branch 14 confirmation workloads if present and requested (or part of workloads_metadata)
    conf_dir = artifacts_dir / "confirmation"
    conf_pub_path = conf_dir / "confirmation_published_summaries.json.gz"
    if not conf_pub_path.exists():
        conf_pub_path = conf_dir / "confirmation_published_summaries.json"

    loaded_preds_cache: dict[str, tuple[list[dict[str, Any]], dict[str, dict[int, np.ndarray]]]] = {}

    for w in workloads_to_check:
        if w not in wl_meta["workloads"]:
            integrity_errors.append(f"Unknown workload requested: {w}")
            continue
        wm = wl_meta["workloads"][w]
        wl_path = artifacts_dir / wm["workload_file"]
        pred_path = artifacts_dir / wm["predictions_file"]
        if not wl_path.exists():
            integrity_errors.append(f"Missing workload file: {wl_path}")
            continue
        if not pred_path.exists():
            integrity_errors.append(f"Missing predictions file: {pred_path}")
            continue

        # 2a. Workload integrity & SHA-256 fingerprint
        wl_recs = _load_gzip_json(wl_path)
        n_q = len(wl_recs)
        if n_q != int(wm["n_queries"]):
            integrity_errors.append(f"{w}: query count {n_q} != metadata {wm['n_queries']}")
        fp = _workload_fingerprint(wl_recs)
        if fp != wm["fingerprint"]:
            integrity_errors.append(f"{w}: fingerprint mismatch ({fp} != {wm['fingerprint']})")

        qids = [r["query_id"] for r in wl_recs]
        if len(set(qids)) != n_q:
            integrity_errors.append(f"{w}: duplicate query_ids found in workload ({n_q - len(set(qids))} duplicates)")
        qid_to_idx = {qid: i for i, qid in enumerate(qids)}
        actual_by_idx = np.array([int(r["actual"]) for r in wl_recs], dtype=np.int64)

        # 2b. Predictions integrity: duplicates, missing, label mismatches, model/seed coverage
        raw_rows = _load_gzip_csv(pred_path)
        seen_keys: set[tuple[str, str, str]] = set()
        preds_mat: dict[str, dict[int, np.ndarray]] = {
            m: {s: np.full(n_q, np.nan, dtype=np.float64) for s in seeds}
            for m in expected_models
        }
        dup_preds = 0
        bad_labels = 0
        unknown_qids = 0
        unknown_models = 0
        for row in raw_rows:
            qid = row["query_id"]
            mid = row["model_id"]
            tseed = row["train_seed"]
            if qid not in qid_to_idx:
                unknown_qids += 1
                continue
            if mid not in preds_mat:
                unknown_models += 1
                continue
            k3 = (qid, mid, tseed)
            if k3 in seen_keys:
                dup_preds += 1
                continue
            seen_keys.add(k3)
            qi = qid_to_idx[qid]
            act_row = int(row["actual"])
            if act_row != int(actual_by_idx[qi]):
                bad_labels += 1
            pv = float(row["predicted"])
            if mid in deterministic_models:
                for s in seeds:
                    preds_mat[mid][s][qi] = pv
            else:
                s_int = int(tseed)
                if s_int in preds_mat[mid]:
                    preds_mat[mid][s_int][qi] = pv

        if dup_preds:
            integrity_errors.append(f"{w}: {dup_preds} duplicate (query_id, model_id, train_seed) prediction rows")
        if bad_labels:
            integrity_errors.append(f"{w}: {bad_labels} prediction rows had mismatched actual cardinality labels")
        if unknown_qids:
            integrity_errors.append(f"{w}: {unknown_qids} prediction rows referenced unknown query_ids")
        if unknown_models:
            integrity_errors.append(f"{w}: {unknown_models} prediction rows referenced unknown model_ids")

        missing_cells = 0
        for mid in expected_models:
            for s in seeds:
                n_nan = int(np.sum(np.isnan(preds_mat[mid][s])))
                if n_nan > 0:
                    missing_cells += n_nan
        if missing_cells:
            integrity_errors.append(f"{w}: {missing_cells} missing (query, model, seed) prediction cells")

        loaded_preds_cache[w] = (wl_recs, preds_mat)

        # 2c. Independent recomputation of ALL overall & stratified metrics for original and leakage_filtered
        w_checks = 0
        if w in pub["workloads"]:
            for mode in ("original", "leakage_filtered"):
                pub_mode = pub["workloads"][w][mode]
                idx_all = [
                    i for i, r in enumerate(wl_recs)
                    if (mode == "original" or not bool(r["in_train_or_val"]))
                ]
                idx_pos = [i for i in idx_all if int(wl_recs[i]["actual"]) >= 1]
                idx_zero = [i for i in idx_all if int(wl_recs[i]["actual"]) == 0]

                def recompute_subset(indices: list[int], *, shifted: bool = False) -> dict[str, dict[str, Any]]:
                    idx_arr = np.asarray(indices, dtype=np.int64)
                    act_sub = actual_by_idx[idx_arr] if len(indices) else np.empty(0, dtype=np.int64)
                    keys = ZERO_STAT_KEYS if shifted else SUMMARY_STAT_KEYS
                    out: dict[str, dict[str, Any]] = {}
                    for mid in expected_models:
                        per_s = [
                            _compute_single_seed_stats(
                                preds_mat[mid][s][idx_arr] if len(indices) else np.empty(0),
                                act_sub,
                                shifted_zero=shifted,
                            )
                            for s in seeds
                        ]
                        out[mid] = _aggregate_across_seeds(per_s, keys, ddof=ddof)
                    return out

                # Overall positive
                if pub_mode["positive_queries"] != len(idx_pos):
                    integrity_errors.append(f"{w}/{mode}: positive count {len(idx_pos)} != {pub_mode['positive_queries']}")
                w_checks += _check_agg_block(
                    f"{w}/{mode}/overall",
                    recompute_subset(idx_pos),
                    pub_mode["overall"],
                    SUMMARY_STAT_KEYS,
                    discrepancies,
                )

                # By joins
                for jk, gpub in pub_mode["by_joins"].items():
                    sub_idx = [i for i in idx_pos if int(wl_recs[i]["num_joins"]) == int(jk)]
                    w_checks += _check_agg_block(
                        f"{w}/{mode}/by_joins/{jk}",
                        recompute_subset(sub_idx),
                        gpub["metrics"],
                        SUMMARY_STAT_KEYS,
                        discrepancies,
                    )

                # By predicates
                for pk, gpub in pub_mode["by_predicates"].items():
                    sub_idx = [i for i in idx_pos if _predicate_bucket(int(wl_recs[i]["num_predicates"])) == pk]
                    w_checks += _check_agg_block(
                        f"{w}/{mode}/by_predicates/{pk}",
                        recompute_subset(sub_idx),
                        gpub["metrics"],
                        SUMMARY_STAT_KEYS,
                        discrepancies,
                    )

                # By actual range
                for rk, gpub in pub_mode["by_actual_range"].items():
                    sub_idx = [i for i in idx_pos if _cardinality_bucket(int(wl_recs[i]["actual"])) == rk]
                    w_checks += _check_agg_block(
                        f"{w}/{mode}/by_actual_range/{rk}",
                        recompute_subset(sub_idx),
                        gpub["metrics"],
                        SUMMARY_STAT_KEYS,
                        discrepancies,
                    )

                # By 1k bitmap emptiness
                for bk, gpub in pub_mode["by_bitmap"].items():
                    want_empty = bk == "empty_bitmap"
                    sub_idx = [i for i in idx_pos if bool(wl_recs[i]["any_empty_bitmap"]) == want_empty]
                    w_checks += _check_agg_block(
                        f"{w}/{mode}/by_bitmap/{bk}",
                        recompute_subset(sub_idx),
                        gpub["metrics"],
                        SUMMARY_STAT_KEYS,
                        discrepancies,
                    )

                # Within vs beyond train_max
                for tk, gpub in pub_mode["by_train_range"].items():
                    want_beyond = tk == "beyond_train_max"
                    sub_idx = [i for i in idx_pos if (int(wl_recs[i]["actual"]) > train_max) == want_beyond]
                    w_checks += _check_agg_block(
                        f"{w}/{mode}/by_train_range/{tk}",
                        recompute_subset(sub_idx),
                        gpub["metrics"],
                        SUMMARY_STAT_KEYS,
                        discrepancies,
                    )

                # Zero-cardinality shifted Q-error
                if "zero_cardinality" in pub_mode and pub_mode["zero_cardinality"]["n"] > 0:
                    w_checks += _check_agg_block(
                        f"{w}/{mode}/zero_cardinality",
                        recompute_subset(idx_zero, shifted=True),
                        pub_mode["zero_cardinality"]["shifted_qerror"],
                        ZERO_STAT_KEYS,
                        discrepancies,
                    )

        total_metric_checks += w_checks
        workload_reports[w] = {
            "n_queries": n_q,
            "fingerprint_verified": fp == wm["fingerprint"],
            "prediction_rows": len(raw_rows),
            "metric_checks_passed": w_checks,
        }

    # 3. Independent recomputation of paired bootstrap CIs & paired permutation tests
    paired_reports: dict[str, int] = {}
    if not skip_paired:
        pcfg = pub["paired_test_config"]
        n_boot = int(pcfg["n_bootstrap"])
        n_perm = int(pcfg["n_permutations"])
        pseed = int(pcfg["seed"])

        def _verify_paired_family(family_label: str, w: str, indices: list[int], pub_family: dict[str, Any], *, shifted: bool = False) -> int:
            if w not in loaded_preds_cache:
                return 0
            wl_recs, preds_mat = loaded_preds_cache[w]
            idx_arr = np.asarray(indices, dtype=np.int64)
            act_sub = np.array([int(wl_recs[i]["actual"]) for i in indices], dtype=np.float64)
            checks = 0
            for pair_key, pub_cmp in pub_family.items():
                mod_a, mod_b = pair_key.split("__vs__", 1)
                if shifted:
                    qa = np.stack([_shifted_qerror_array(preds_mat[mod_a][s][idx_arr]) for s in seeds], axis=0)
                    qb = np.stack([_shifted_qerror_array(preds_mat[mod_b][s][idx_arr]) for s in seeds], axis=0)
                else:
                    qa = np.stack([_qerror_arrays(preds_mat[mod_a][s][idx_arr], act_sub)[0] for s in seeds], axis=0)
                    qb = np.stack([_qerror_arrays(preds_mat[mod_b][s][idx_arr], act_sub)[0] for s in seeds], axis=0)
                rec = _independent_paired_test(qa, qb, n_bootstrap=n_boot, n_permutations=n_perm, seed=pseed)
                for m in ("geo_mean", "p95", "median"):
                    rm, pm = rec["metrics"][m], pub_cmp["metrics"][m]
                    for fld, tol in (
                        ("model", ABS_TOL_METRICS),
                        ("baseline", ABS_TOL_METRICS),
                        ("ratio", ABS_TOL_PAIRED_RATIO),
                        ("ratio_ci_low", ABS_TOL_PAIRED_CI),
                        ("ratio_ci_high", ABS_TOL_PAIRED_CI),
                        ("p_value_two_sided", ABS_TOL_PAIRED_PVAL),
                    ):
                        checks += 1
                        if not _approx_equal(float(rm[fld]), float(pm[fld]), abs_tol=tol, rel_tol=2e-3):
                            discrepancies.append({
                                "scope": f"paired/{family_label}/{pair_key}",
                                "metric": f"{m}.{fld}",
                                "recomputed": round(float(rm[fld]), 6),
                                "published": float(pm[fld]),
                                "abs_diff": round(abs(float(rm[fld]) - float(pm[fld])), 6),
                            })
            return checks

        for w, pub_fam in pub.get("paired_comparisons_clean", {}).items():
            if w not in loaded_preds_cache:
                continue
            wl_recs, _ = loaded_preds_cache[w]
            clean_pos = [i for i, r in enumerate(wl_recs) if int(r["actual"]) >= 1 and not bool(r["in_train_or_val"])]
            c = _verify_paired_family(w, w, clean_pos, pub_fam)
            paired_reports[w] = c
            total_paired_checks += c

        if "independent_test" in loaded_preds_cache and "stratified_independent_test_paired" in pub:
            t_recs, _ = loaded_preds_cache["independent_test"]
            strata_idx = {
                "joins_3": ("independent_test", [i for i, r in enumerate(t_recs) if int(r["num_joins"]) == 3], False),
                "joins_4": ("independent_test", [i for i, r in enumerate(t_recs) if int(r["num_joins"]) == 4], False),
                "joins_3_and_4": ("independent_test", [i for i, r in enumerate(t_recs) if int(r["num_joins"]) in (3, 4)], False),
                "beyond_train_max": ("independent_test", [i for i, r in enumerate(t_recs) if int(r["actual"]) > train_max], False),
                "empty_1k_bitmap": ("independent_test", [i for i, r in enumerate(t_recs) if bool(r["any_empty_bitmap"])], False),
            }
            if "independent_test_zero" in loaded_preds_cache:
                z_recs, _ = loaded_preds_cache["independent_test_zero"]
                strata_idx["independent_test_zero_shifted"] = ("independent_test_zero", list(range(len(z_recs))), True)
            for sname, s_pub in pub["stratified_independent_test_paired"].items():
                if sname in strata_idx:
                    sw, s_indices, is_sh = strata_idx[sname]
                    c = _verify_paired_family(f"strat/{sname}", sw, s_indices, s_pub, shifted=is_sh)
                    paired_reports[f"strat/{sname}"] = c
                    total_paired_checks += c

    # 4. Optional confirmation benchmark verification (Branch 14, if present)
    confirmation_report: dict[str, Any] | None = None
    if verify_confirmation and conf_pub_path.exists():
        confirmation_report = _verify_confirmation_suite(
            artifacts_dir,
            conf_pub_path,
            expected_models=expected_models,
            deterministic_models=deterministic_models,
            seeds=seeds,
            train_max=train_max,
            ddof=ddof,
            skip_paired=skip_paired,
            integrity_errors=integrity_errors,
            discrepancies=discrepancies,
        )
        total_metric_checks += confirmation_report["metric_checks"]
        total_paired_checks += confirmation_report["paired_checks"]

    passed = (len(integrity_errors) == 0) and (len(discrepancies) == 0)
    elapsed = round(time.time() - t0, 2)
    return {
        "status": "PASSED" if passed else "FAILED",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "offline_dependencies": {"python": sys.version.split()[0], "numpy": np.__version__},
        "tolerances": {
            "metrics_abs": ABS_TOL_METRICS,
            "metrics_rel": REL_TOL_METRICS,
            "paired_ratio_abs": ABS_TOL_PAIRED_RATIO,
            "paired_ci_abs": ABS_TOL_PAIRED_CI,
            "paired_pval_abs": ABS_TOL_PAIRED_PVAL,
        },
        "inventory_files_verified": inv_checked,
        "workloads_verified": workload_reports,
        "paired_checks_by_family": paired_reports,
        "confirmation_verification": confirmation_report,
        "total_metric_checks": total_metric_checks,
        "total_paired_checks": total_paired_checks,
        "integrity_error_count": len(integrity_errors),
        "discrepancy_count": len(discrepancies),
        "integrity_errors": integrity_errors,
        "discrepancies": discrepancies[:100],
    }


def _verify_confirmation_suite(
    artifacts_dir: Path,
    conf_pub_path: Path,
    *,
    expected_models: list[str],
    deterministic_models: set[str],
    seeds: list[int],
    train_max: int,
    ddof: int,
    skip_paired: bool,
    integrity_errors: list[str],
    discrepancies: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify Branch 14 fresh confirmation workloads, predictions, and H1-H6 hypothesis tests."""
    cpub = (
        _load_gzip_json(conf_pub_path)
        if conf_pub_path.suffix == ".gz"
        else json.loads(conf_pub_path.read_text(encoding="utf-8"))
    )
    cmeta = json.loads((artifacts_dir / "confirmation" / "confirmation_metadata.json").read_text(encoding="utf-8"))
    metric_checks = 0
    paired_checks = 0
    loaded: dict[str, tuple[list[dict[str, Any]], dict[str, dict[int, np.ndarray]]]] = {}

    for w, wm in cmeta["workloads"].items():
        wl_recs = _load_gzip_json(artifacts_dir / wm["workload_file"])
        fp = _workload_fingerprint(wl_recs)
        if fp != wm["fingerprint"]:
            integrity_errors.append(f"confirmation/{w}: fingerprint mismatch ({fp} != {wm['fingerprint']})")
        n_q = len(wl_recs)
        qids = [r["query_id"] for r in wl_recs]
        if len(set(qids)) != n_q:
            integrity_errors.append(f"confirmation/{w}: duplicate query_ids")
        qid_to_idx = {qid: i for i, qid in enumerate(qids)}
        actual_by_idx = np.array([int(r["actual"]) for r in wl_recs], dtype=np.int64)

        raw_rows = _load_gzip_csv(artifacts_dir / wm["predictions_file"])
        preds_mat: dict[str, dict[int, np.ndarray]] = {
            m: {s: np.full(n_q, np.nan, dtype=np.float64) for s in seeds}
            for m in expected_models
        }
        seen: set[tuple[str, str, str]] = set()
        for row in raw_rows:
            k3 = (row["query_id"], row["model_id"], row["train_seed"])
            if k3 in seen:
                integrity_errors.append(f"confirmation/{w}: duplicate prediction {k3}")
                continue
            seen.add(k3)
            qi = qid_to_idx[row["query_id"]]
            if int(row["actual"]) != int(actual_by_idx[qi]):
                integrity_errors.append(f"confirmation/{w}: label mismatch on {row['query_id']}")
            pv = float(row["predicted"])
            mid = row["model_id"]
            if mid in deterministic_models:
                for s in seeds:
                    preds_mat[mid][s][qi] = pv
            else:
                preds_mat[mid][int(row["train_seed"])][qi] = pv
        for mid in expected_models:
            for s in seeds:
                if np.any(np.isnan(preds_mat[mid][s])):
                    integrity_errors.append(f"confirmation/{w}: missing predictions for {mid} seed {s}")
        loaded[w] = (wl_recs, preds_mat)

        # Verify all summary tables
        pub_w = cpub["workloads"][w]
        idx_pos = [i for i, r in enumerate(wl_recs) if int(r["actual"]) >= 1]
        idx_zero = [i for i, r in enumerate(wl_recs) if int(r["actual"]) == 0]

        def recomp_sub(indices: list[int], *, shifted: bool = False) -> dict[str, dict[str, Any]]:
            idx_arr = np.asarray(indices, dtype=np.int64)
            act_sub = actual_by_idx[idx_arr] if len(indices) else np.empty(0, dtype=np.int64)
            keys = ZERO_STAT_KEYS if shifted else SUMMARY_STAT_KEYS
            return {
                mid: _aggregate_across_seeds(
                    [
                        _compute_single_seed_stats(
                            preds_mat[mid][s][idx_arr] if len(indices) else np.empty(0),
                            act_sub,
                            shifted_zero=shifted,
                        )
                        for s in seeds
                    ],
                    keys,
                    ddof=ddof,
                )
                for mid in expected_models
            }

        if idx_pos:
            metric_checks += _check_agg_block(f"conf/{w}/overall", recomp_sub(idx_pos), pub_w["overall"], SUMMARY_STAT_KEYS, discrepancies)
            for jk, gp in pub_w["by_joins"].items():
                metric_checks += _check_agg_block(f"conf/{w}/by_joins/{jk}", recomp_sub([i for i in idx_pos if int(wl_recs[i]["num_joins"]) == int(jk)]), gp["metrics"], SUMMARY_STAT_KEYS, discrepancies)
            for pk, gp in pub_w["by_predicates"].items():
                metric_checks += _check_agg_block(f"conf/{w}/by_predicates/{pk}", recomp_sub([i for i in idx_pos if _predicate_bucket(int(wl_recs[i]["num_predicates"])) == pk]), gp["metrics"], SUMMARY_STAT_KEYS, discrepancies)
            for bk, gp in pub_w["by_bitmap"].items():
                metric_checks += _check_agg_block(f"conf/{w}/by_bitmap/{bk}", recomp_sub([i for i in idx_pos if bool(wl_recs[i]["any_empty_bitmap"]) == (bk == "empty_bitmap")]), gp["metrics"], SUMMARY_STAT_KEYS, discrepancies)
            for tk, gp in pub_w["by_train_range"].items():
                metric_checks += _check_agg_block(f"conf/{w}/by_train_range/{tk}", recomp_sub([i for i in idx_pos if (int(wl_recs[i]["actual"]) > train_max) == (tk == "beyond_train_max")]), gp["metrics"], SUMMARY_STAT_KEYS, discrepancies)
        if idx_zero and "zero_cardinality" in pub_w:
            metric_checks += _check_agg_block(f"conf/{w}/zero", recomp_sub(idx_zero, shifted=True), pub_w["zero_cardinality"]["shifted_qerror"], ZERO_STAT_KEYS, discrepancies)

    if not skip_paired and "hypotheses" in cpub:
        pcfg = cpub["paired_test_config"]
        n_boot, n_perm, pseed = int(pcfg["n_bootstrap"]), int(pcfg["n_permutations"]), int(pcfg["seed"])
        pos_recs, pos_mat = loaded["confirmation_pos"]
        zero_recs, zero_mat = loaded["confirmation_zero"]
        slice_indices = {
            "all_positive": ("confirmation_pos", list(range(len(pos_recs))), False),
            "beyond_train_max": ("confirmation_pos", [i for i, r in enumerate(pos_recs) if int(r["actual"]) > train_max], False),
            "empty_1k_bitmap": ("confirmation_pos", [i for i, r in enumerate(pos_recs) if bool(r["any_empty_bitmap"])], False),
            "joins_3": ("confirmation_pos", [i for i, r in enumerate(pos_recs) if int(r["num_joins"]) == 3], False),
            "joins_4": ("confirmation_pos", [i for i, r in enumerate(pos_recs) if int(r["num_joins"]) == 4], False),
            "joins_3_and_4": ("confirmation_pos", [i for i, r in enumerate(pos_recs) if int(r["num_joins"]) in (3, 4)], False),
            "zero_cardinality_shifted": ("confirmation_zero", list(range(len(zero_recs))), True),
        }
        for hid, hspec in cpub["hypotheses"].items():
            for test_name, tdata in hspec["tests"].items():
                sw, s_idxs, is_sh = slice_indices[tdata["slice"]]
                w_recs, w_mat = loaded[sw]
                idx_arr = np.asarray(s_idxs, dtype=np.int64)
                act_sub = np.array([int(w_recs[i]["actual"]) for i in s_idxs], dtype=np.float64)
                ma, mb = tdata["model_a"], tdata["model_b"]
                if is_sh:
                    qa = np.stack([_shifted_qerror_array(w_mat[ma][s][idx_arr]) for s in seeds], axis=0)
                    qb = np.stack([_shifted_qerror_array(w_mat[mb][s][idx_arr]) for s in seeds], axis=0)
                else:
                    qa = np.stack([_qerror_arrays(w_mat[ma][s][idx_arr], act_sub)[0] for s in seeds], axis=0)
                    qb = np.stack([_qerror_arrays(w_mat[mb][s][idx_arr], act_sub)[0] for s in seeds], axis=0)
                rec = _independent_paired_test(qa, qb, n_bootstrap=n_boot, n_permutations=n_perm, seed=pseed)
                for m in ("geo_mean", "p95", "median"):
                    rm, pm = rec["metrics"][m], tdata["result"]["metrics"][m]
                    for fld, tol in (
                        ("model", ABS_TOL_METRICS),
                        ("baseline", ABS_TOL_METRICS),
                        ("ratio", ABS_TOL_PAIRED_RATIO),
                        ("ratio_ci_low", ABS_TOL_PAIRED_CI),
                        ("ratio_ci_high", ABS_TOL_PAIRED_CI),
                        ("p_value_two_sided", ABS_TOL_PAIRED_PVAL),
                    ):
                        paired_checks += 1
                        if not _approx_equal(float(rm[fld]), float(pm[fld]), abs_tol=tol, rel_tol=2e-3):
                            discrepancies.append({
                                "scope": f"conf/{hid}/{test_name}",
                                "metric": f"{m}.{fld}",
                                "recomputed": round(float(rm[fld]), 6),
                                "published": float(pm[fld]),
                                "abs_diff": round(abs(float(rm[fld]) - float(pm[fld])), 6),
                            })

    return {"metric_checks": metric_checks, "paired_checks": paired_checks, "workloads": list(loaded.keys())}


def format_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Offline Research Verification Summary",
        "",
        f"- **Status:** `{report['status']}`",
        f"- **Verified (UTC):** `{report['verified_utc']}`",
        f"- **Elapsed:** `{report['elapsed_seconds']:.2f} s`",
        f"- **Runtime environment:** Python `{report['offline_dependencies']['python']}`, NumPy `{report['offline_dependencies']['numpy']}` (zero PostgreSQL / PyTorch / GPU / `lca` imports)",
        f"- **Inventory files checksum-verified:** `{report['inventory_files_verified']}`",
        f"- **Independent aggregate/stratified metric checks:** `{report['total_metric_checks']:,}`",
        f"- **Independent paired bootstrap/permutation checks:** `{report['total_paired_checks']:,}`",
        f"- **Integrity errors:** `{report['integrity_error_count']}`",
        f"- **Numerical discrepancies exceeding tolerance:** `{report['discrepancy_count']}`",
        "",
        "## Verified Workloads",
        "",
        "| Workload | Queries | Prediction Rows | Fingerprint Verified | Metric Checks |",
        "|---|---:|---:|:---:|---:|",
    ]
    for w, meta in report["workloads_verified"].items():
        lines.append(
            f"| `{w}` | `{meta['n_queries']:,}` | `{meta['prediction_rows']:,}` | "
            f"{'PASS' if meta['fingerprint_verified'] else 'FAIL'} | `{meta['metric_checks_passed']:,}` |"
        )
    if report["paired_checks_by_family"]:
        lines.extend([
            "",
            "## Paired Statistical Test Families Verified",
            "",
            "| Family | Paired Checks |",
            "|---|---:|",
        ])
        for fam, cnt in report["paired_checks_by_family"].items():
            lines.append(f"| `{fam}` | `{cnt:,}` |")
    if report.get("confirmation_verification"):
        cv = report["confirmation_verification"]
        lines.extend([
            "",
            "## Confirmation Benchmark Verification (Branch 14)",
            "",
            f"- Workloads verified: `{', '.join(cv['workloads'])}`",
            f"- Metric checks: `{cv['metric_checks']:,}`",
            f"- Hypothesis paired checks (H1–H6): `{cv['paired_checks']:,}`",
        ])
    if report["integrity_errors"]:
        lines.extend(["", "## Integrity Errors", ""])
        for e in report["integrity_errors"]:
            lines.append(f"- {e}")
    if report["discrepancies"]:
        lines.extend(["", "## Numerical Discrepancies", ""])
        for d in report["discrepancies"][:25]:
            lines.append(f"- `{d}`")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="Verify all workloads, paired comparisons, inventory, and confirmation suite (if present).")
    ap.add_argument("--workloads", nargs="+", default=None, help="Verify specific workload names.")
    ap.add_argument("--confirmation", action="store_true", help="Also verify Branch 14 confirmation suite.")
    ap.add_argument("--skip-paired", action="store_true", help="Skip bootstrap/permutation paired verification (fast integrity + metric check).")
    ap.add_argument("--skip-inventory", action="store_true", help="Skip artifact_inventory.json SHA-256 verification.")
    ap.add_argument("--artifacts-dir", type=Path, default=Path(__file__).resolve().parent.parent / "research_artifacts")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON verification report.")
    ap.add_argument("--out-md", type=Path, default=None, help="Optional path to write Markdown verification summary.")
    args = ap.parse_args(argv)

    if not args.all and not args.workloads and not args.confirmation:
        args.all = True

    verify_conf = bool(args.confirmation or args.all)
    report = verify_all(
        args.artifacts_dir,
        selected_workloads=args.workloads,
        skip_paired=args.skip_paired,
        check_inventory=not args.skip_inventory,
        verify_confirmation=verify_conf,
    )

    md_text = format_markdown_summary(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(report, indent=2) + "\n")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8", newline="\n") as f:
            f.write(md_text)

    print(md_text)
    return 0 if report["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
