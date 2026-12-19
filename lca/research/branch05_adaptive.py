"""Branch 05: Nested adaptive sampling (1k/10k/100k) generation, threshold ablation, and 3-seed evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lca.config import ROOT, load_experiment
from lca.data import Schema, _build_schema, _read_csv
from lca.db import DEFAULT_SAMPLES_DIR, PGConfig, add_pg_args, connect_pg, pg_config_from_args
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed, unnormalize_cardinality
from lca.db.dataset import SampleFingerprintMismatchError, load_checkpoint_model, schema_from_dict, schema_to_dict
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.evaluate import geo_mean, qerrors, stats
from lca.models import build_model
from lca.research import (
    ADAPTIVE_SAMPLES_DIR,
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    TRAIN_SPLIT_SIZE,
)
from lca.research.adaptive_sampling import (
    ADAPTIVE_TABLE_FEAT_DIM,
    ADAPTIVE_TIERS,
    AdaptiveNormalizer,
    NestedSampleStore,
    encode_with_adaptive_features,
    evaluate_adaptive_query,
    extract_adaptive_batch,
    fit_adaptive_normalizer,
    generate_nested_samples,
)
from lca.research.canonicalize import canonicalize_parsed, load_train_val_signatures
from lca.research.metrics import (
    aggregate_seed_dicts,
    compute_qerror,
    error_direction,
    paired_bootstrap_comparison,
    qerror_metrics,
    signed_log_error,
    summarize_per_query_records,
)
from lca.research.runner import (
    git_metadata,
    make_postgres_estimator,
    predict_tensors,
    train_model_fast,
)
from lca.research.workloads import load_workload_queries, verify_frozen_workloads

BRANCH_ID = "05-adaptive-sampling"

EVAL_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "independent_dev",
    "independent_dev_zero",
)

HIGH_CARD_EQ_COLS: frozenset[str] = frozenset(("mc.company_id", "mk.keyword_id", "ci.person_id"))


def load_adaptive_checkpoint(
    ckpt_path: Path,
    nested_store: NestedSampleStore,
    device: torch.device,
) -> tuple[torch.nn.Module, Schema, AdaptiveNormalizer, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("nested_sample_fingerprint") != nested_store.fingerprint:
        raise SampleFingerprintMismatchError(f"Nested sample fingerprint mismatch for {ckpt_path}.")
    schema = schema_from_dict(ckpt["schema"])
    norm = AdaptiveNormalizer.from_dict(ckpt["adaptive_normalizer"])
    aug_feats = (schema.feats[0] + norm.dim, schema.feats[1], schema.feats[2])
    model = build_model(aug_feats, ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, schema, norm, meta


def train_adaptive_experiment(
    exp_name: str,
    base_experiment: str,
    nested_store: NestedSampleStore,
    *,
    threshold: int = 2,
    max_tier: int = 100_000,
    seeds: Sequence[int] = (1, 2, 3),
    overrides: Sequence[str] = (),
    models_dir: Path | None = None,
    force: bool = False,
    precomputed_train_val: tuple | None = None,
) -> list[Path]:
    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR / f"seed{nested_store.seed}"
    out_dir = models_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = [int(s) for s in seeds if force or not (out_dir / f"seed{s}.pt").exists()]
    if not pending:
        print(f"Skipping {exp_name}: seeds {list(seeds)} already trained in {out_dir}.", flush=True)
        return [out_dir / f"seed{s}.pt" for s in seeds]

    cfg = load_experiment(base_experiment, overrides)
    cfg["adaptive_threshold"] = int(threshold)
    cfg["adaptive_max_tier"] = int(max_tier)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if precomputed_train_val is not None:
        schema, normalizer, train_tensors, val_tensors, y_val, adaptive_train_stats = precomputed_train_val
    else:
        tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
        schema = _build_schema(tables, joins, predicates, labels)
        cards = np.asarray(labels, dtype=np.float64)
        y_norm = np.clip((np.log(cards) - schema.min_val) / (schema.max_val - schema.min_val), 0.0, 1.0).astype(np.float32)

        n_train = int(cfg["queries"] * 0.9)
        tr = slice(0, n_train)
        val = slice(TRAIN_SPLIT_SIZE, None) if cfg["queries"] >= 10000 else slice(n_train, cfg["queries"])

        t_ext = time.time()
        tr_bms, tr_afeats, adaptive_train_stats = extract_adaptive_batch(
            tables[tr], predicates[tr], nested_store, threshold=threshold, max_tier=max_tier
        )
        va_bms, va_afeats, _ = extract_adaptive_batch(
            tables[val], predicates[val], nested_store, threshold=threshold, max_tier=max_tier
        )
        print(
            f"  Adaptive extraction (tau={threshold}, max_tier={max_tier}) took {time.time() - t_ext:.1f}s | "
            f"empty_res={adaptive_train_stats['empty_resolution_rate']*100:.1f}%",
            flush=True,
        )
        normalizer = fit_adaptive_normalizer(tr_afeats, threshold=threshold, max_tier=max_tier)
        max_j = max(max(len(x) for x in joins[tr]), max(len(x) for x in joins[val]))
        max_p = max(max(len(x) for x in predicates[tr]), max(len(x) for x in predicates[val]))
        max_t = max_j + 1

        tr_in = encode_with_adaptive_features(
            tables[tr], joins[tr], predicates[tr], tr_bms, tr_afeats, schema, normalizer,
            max_tables=max_t, max_preds=max_p, max_joins=max_j,
        )
        va_in = encode_with_adaptive_features(
            tables[val], joins[val], predicates[val], va_bms, va_afeats, schema, normalizer,
            max_tables=max_t, max_preds=max_p, max_joins=max_j,
        )
        train_tensors = (*tr_in, torch.from_numpy(y_norm[tr]))
        val_tensors = (*va_in, torch.from_numpy(y_norm[val]))
        y_val = cards[val]

    aug_feats = (schema.feats[0] + normalizer.dim, schema.feats[1], schema.feats[2])

    for seed in pending:
        print(f"\n=== Training {exp_name} (base={base_experiment}, tau={threshold}, max_tier={max_tier}) | seed {seed} ===", flush=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = build_model(aug_feats, cfg).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        losses, val_curve, best_epoch, train_sec = train_model_fast(
            model, train_tensors, val_tensors, y_val, cfg, dev, schema, seed=seed,
        )
        val_pred = predict_tensors(model, val_tensors[:-1], cfg["batch"], dev)
        val_q = qerrors(val_pred, y_val, schema.min_val, schema.max_val)
        val_stats = stats(val_q)

        ckpt_path = out_dir / f"seed{seed}.pt"
        json_path = out_dir / f"seed{seed}.json"
        torch.save(
            {
                "format_version": 2,
                "model_family": "adaptive",
                "experiment": exp_name,
                "base_experiment": base_experiment,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg,
                "feats": aug_feats,
                "base_feats": schema.feats,
                "params": n_params,
                "min_val": schema.min_val,
                "max_val": schema.max_val,
                "schema": schema_to_dict(schema),
                "adaptive_normalizer": normalizer.to_dict(),
                "sample_fingerprint": nested_store.base_1k_fingerprint,
                "nested_sample_fingerprint": nested_store.fingerprint,
                "sample_seed": nested_store.seed,
                "seed": seed,
                "best_epoch": best_epoch,
                "train_seconds": round(train_sec, 2),
                "git": git_metadata(),
            },
            ckpt_path,
        )
        meta = {
            "experiment": exp_name,
            "base_experiment": base_experiment,
            "threshold": threshold,
            "max_tier": max_tier,
            "seed": seed,
            "params": n_params,
            "train_seconds": round(train_sec, 2),
            "best_epoch": best_epoch,
            "adaptive_train_stats": adaptive_train_stats,
            "validation_overall": val_stats,
            "val_geo_qerror": val_curve,
            "loss": losses,
            "git": git_metadata(),
        }
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"  Done {exp_name} seed={seed} ({n_params:,} params, {train_sec:.1f}s) | "
            f"val med={val_stats['median']:.2f} p95={val_stats['p95']:.2f} gmean={geo_mean(val_q):.3f}",
            flush=True,
        )

    return [out_dir / f"seed{s}.pt" for s in seeds]


def _measure_sampling_latency_tradeoff(nested_store: NestedSampleStore, queries_parsed) -> dict[str, Any]:
    """Measure uncached single-query adaptive sampling latency across thresholds (0, 2, 5) and tiers."""
    out = {}
    for label, tau, max_t in (
        ("base_1k_only", -1, 1_000),
        ("tau0_10k", 0, 10_000),
        ("tau0_100k", 0, 100_000),
        ("tau2_100k", 2, 100_000),
        ("tau5_100k", 5, 100_000),
    ):
        # Warmup
        for pq in queries_parsed[:5]:
            evaluate_adaptive_query(pq.tables, pq.predicates, nested_store, threshold=tau, max_tier=max_t)
        lat_ms = []
        base_empty = 0
        resolved = 0
        tier_hits = {1_000: 0, 10_000: 0, 100_000: 0}
        for pq in queries_parsed:
            t0 = time.perf_counter()
            ev = evaluate_adaptive_query(pq.tables, pq.predicates, nested_store, threshold=tau, max_tier=max_t)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            for c0, cr, nu in zip(ev.base_counts, ev.refined_counts, ev.sample_sizes_used):
                tier_hits[nu] = tier_hits.get(nu, 0) + 1
                if c0 == 0:
                    base_empty += 1
                    if cr > 0:
                        resolved += 1
        arr = np.asarray(lat_ms, dtype=np.float64)
        out[label] = {
            "threshold": tau,
            "max_tier": max_t,
            "median_ms": round(float(np.percentile(arr, 50)), 4),
            "mean_ms": round(float(arr.mean()), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "base_empty_tables": base_empty,
            "resolved_empty_tables": resolved,
            "empty_resolution_rate": round(resolved / max(1, base_empty), 4),
            "tier_hits": {str(k): v for k, v in tier_hits.items()},
        }
    return out


def _plot_branch05(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "--", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))

    # Panel (a): Empty-bitmap queries P95 (baseline vs adaptive across workloads)
    ax = axes[0]
    ws = ["synthetic", "scale", "job-light", "independent_dev"]
    x = np.arange(len(ws))
    wb = 0.2
    for idx, (m, lbl, col) in enumerate((
        ("mscn-stable", "MSCN-stable", "#adb5bd"),
        ("mscn-adaptive", "MSCN+Adaptive", "#495057"),
        ("attn-stable", "Attn-stable", "#fdae6b"),
        ("attn-adaptive", "Attn+Adaptive", "#1b9e77"),
    )):
        ys = [summary["workloads"][w]["leakage_filtered"]["by_bitmap"]["empty_bitmap"][m]["p95"]["mean"] for w in ws]
        stds = [summary["workloads"][w]["leakage_filtered"]["by_bitmap"]["empty_bitmap"][m]["p95"]["std"] or 0.0 for w in ws]
        ax.bar(x + (idx - 1.5) * wb, ys, wb, yerr=stds, capsize=2, label=lbl, color=col)
    ax.set_yscale("log")
    ax.set_xticks(x, ["synthetic", "scale(c)", "job-light(c)", "ind_dev"])
    ax.set(ylabel="Empty-bitmap P95 Q-error (log scale)", title="(a) Empty 1k-bitmap queries: baseline vs adaptive")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    # Panel (b): Threshold latency vs accuracy trade-off on independent_dev (seed 1)
    ax = axes[1]
    ab = summary["threshold_dev_ablation_seed1"]
    lat = summary["sampling_latency_ind_dev"]
    cfg_pairs = [
        ("attn-stable", "base_1k_only", "Base 1k"),
        ("attn-adapt-t0-10k", "tau0_10k", "tau=0 (10k)"),
        ("attn-adapt-t0-100k", "tau0_100k", "tau=0 (100k)"),
        ("attn-adapt-t2-100k", "tau2_100k", "tau=2 (100k)"),
        ("attn-adapt-t5-100k", "tau5_100k", "tau=5 (100k)"),
    ]
    xs = [lat[lk]["mean_ms"] for _, lk, _ in cfg_pairs]
    ys = [ab[mk]["empty_bitmap_p95"] for mk, _, _ in cfg_pairs]
    colors = ["#adb5bd", "#74add1", "#4575b4", "#1b9e77", "#d95f02"]
    for xv, yv, (_, _, lbl), col in zip(xs, ys, cfg_pairs, colors):
        ax.scatter([xv], [yv], s=85, color=col, zorder=4, label=lbl)
        ax.annotate(lbl, (xv, yv), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Mean per-query sampling latency (ms)", ylabel="Empty-bitmap P95 Q-error (ind_dev, seed 1)",
           title="(b) Adaptive sampling accuracy vs latency trade-off")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig_05_adaptive_sampling.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def run_branch05(cfg: PGConfig, *, seeds: list[int] = [1, 2, 3], smoke: bool = False, force_train: bool = False) -> dict[str, Any]:
    verify_frozen_workloads()
    base_store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    nested_store = generate_nested_samples(cfg, base_samples_dir=DEFAULT_SAMPLES_DIR, tiers=ADAPTIVE_TIERS)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Inspect JOB-light #59 on nested 1k / 10k / 100k samples
    jl_queries = load_workload_queries("job-light")
    jl59_pq = parse_sql(jl_queries[58]["raw_sql"])
    jl59_sampling = {}
    for mt in ADAPTIVE_TIERS:
        ev = evaluate_adaptive_query(jl59_pq.tables, jl59_pq.predicates, nested_store, threshold=5, max_tier=mt)
        jl59_sampling[str(mt)] = {
            "tables": list(jl59_pq.tables),
            "base_1k_counts": ev.base_counts,
            "refined_counts": ev.refined_counts,
            "sample_sizes_used": ev.sample_sizes_used,
            "refined_selectivities": [round(s, 6) for s in ev.refined_selectivities],
        }
    print("=== JOB-light #59 Nested Sampling Resolution ===", flush=True)
    for mt, info in jl59_sampling.items():
        print(f"  max_tier={mt:>6s}: counts={info['refined_counts']} / sizes={info['sample_sizes_used']} -> sels={info['refined_selectivities']}", flush=True)

    if smoke:
        print("=== Branch 05 Smoke Test (3k queries, 2 epochs) ===", flush=True)
        train_adaptive_experiment("_smoke_attn-adaptive", "attn-stable", nested_store, threshold=2, max_tier=100_000, seeds=[1], overrides=["queries=3000", "epochs=2"], force=True)
        print("Branch 05 smoke test passed!", flush=True)
        return {"smoke": True, "jl59_sampling": jl59_sampling}

    # Measure sampling latency trade-off on independent_dev
    dev_queries = load_workload_queries("independent_dev")
    dev_parsed = [parse_sql(q["raw_sql"]) for q in dev_queries]
    dev_actuals = [int(q["actual"]) for q in dev_queries]
    lat_tradeoff = _measure_sampling_latency_tradeoff(nested_store, dev_parsed)
    print("\n=== Adaptive Sampling Latency & Resolution on independent_dev (n=250) ===", flush=True)
    for k, d in lat_tradeoff.items():
        print(f"  {k:14s} | med={d['median_ms']:.4f}ms mean={d['mean_ms']:.4f}ms p95={d['p95_ms']:.4f}ms | resolved={d['resolved_empty_tables']}/{d['base_empty_tables']} ({d['empty_resolution_rate']*100:.1f}%)", flush=True)

    models_root = RESEARCH_MODELS_DIR / f"seed{nested_store.seed}"

    # 1. Threshold / tier ablation on independent_dev (seed 1)
    ablation_specs = [
        ("attn-adapt-t0-10k", 0, 10_000),
        ("attn-adapt-t0-100k", 0, 100_000),
        ("attn-adapt-t2-100k", 2, 100_000),
        ("attn-adapt-t5-100k", 5, 100_000),
    ]
    for nm, tau, mt in ablation_specs:
        train_adaptive_experiment(nm, "attn-stable", nested_store, threshold=tau, max_tier=mt, seeds=[1], models_dir=models_root, force=force_train)

    # Evaluate threshold ablations on independent_dev (seed 1)
    dev_bms_1k = [generate_bitmaps_for_parsed(pq, base_store) for pq in dev_parsed]
    dev_empty_mask = [any(bm[ti].sum() == 0 for ti in range(len(pq.tables))) for pq, bm in zip(dev_parsed, dev_bms_1k)]
    ablation_eval: dict[str, Any] = {}

    # Baseline attn-stable seed 1 on dev
    m_base, sc_base, _ = load_checkpoint_model(models_root / "attn-stable" / "seed1.pt", base_store, dev)
    t_base = encode_parsed_queries(dev_parsed, dev_bms_1k, sc_base)
    c_base = unnormalize_cardinality(predict_tensors(m_base, t_base, 512, dev), sc_base.min_val, sc_base.max_val)
    q_base = [compute_qerror(float(c), a)[0] for c, a in zip(c_base, dev_actuals)]
    ablation_eval["attn-stable"] = {
        "threshold": None, "max_tier": 1000,
        **qerror_metrics(q_base),
        "empty_bitmap_p95": qerror_metrics([q for q, em in zip(q_base, dev_empty_mask) if em])["p95"],
        "empty_bitmap_geo": qerror_metrics([q for q, em in zip(q_base, dev_empty_mask) if em])["geo_mean"],
    }

    for nm, tau, mt in ablation_specs:
        m, sc, norm, _ = load_adaptive_checkpoint(models_root / nm / "seed1.pt", nested_store, dev)
        bms_d, afeats_d, _ = extract_adaptive_batch([pq.tables for pq in dev_parsed], [pq.predicates for pq in dev_parsed], nested_store, threshold=tau, max_tier=mt)
        td = encode_with_adaptive_features([pq.tables for pq in dev_parsed], [pq.joins_for_encoding() for pq in dev_parsed], [pq.predicates for pq in dev_parsed], bms_d, afeats_d, sc, norm)
        cd = unnormalize_cardinality(predict_tensors(m, td, 512, dev), sc.min_val, sc.max_val)
        qd = [compute_qerror(float(c), a)[0] for c, a in zip(cd, dev_actuals)]
        ablation_eval[nm] = {
            "threshold": tau, "max_tier": mt,
            **qerror_metrics(qd),
            "empty_bitmap_p95": qerror_metrics([q for q, em in zip(qd, dev_empty_mask) if em])["p95"],
            "empty_bitmap_geo": qerror_metrics([q for q, em in zip(qd, dev_empty_mask) if em])["geo_mean"],
        }

    print("\n=== Threshold Ablation on independent_dev (seed 1) ===", flush=True)
    for nm, d in ablation_eval.items():
        print(f"  {nm:20s} | all med={d['median']:5.2f} geo={d['geo_mean']:5.2f} p95={d['p95']:7.2f} | empty geo={d['empty_bitmap_geo']:5.2f} p95={d['empty_bitmap_p95']:6.2f}", flush=True)

    # Select best threshold strictly on independent_dev (by empty-bitmap geo_mean + overall geo_mean)
    best_ab = min(ablation_specs, key=lambda spec: (ablation_eval[spec[0]]["geo_mean"], ablation_eval[spec[0]]["empty_bitmap_geo"]))
    best_name, best_tau, best_max_tier = best_ab
    print(f"\nSelected on independent_dev: {best_name} (threshold={best_tau}, max_tier={best_max_tier})", flush=True)

    # 2. Precompute train/val adaptive tensors once for selected (best_tau, best_max_tier) and train 3 seeds of attn-adaptive & mscn-adaptive
    tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
    schema = _build_schema(tables, joins, predicates, labels)
    cards = np.asarray(labels, dtype=np.float64)
    y_norm = np.clip((np.log(cards) - schema.min_val) / (schema.max_val - schema.min_val), 0.0, 1.0).astype(np.float32)
    tr, val = slice(0, TRAIN_SPLIT_SIZE), slice(TRAIN_SPLIT_SIZE, None)
    tr_bms, tr_afeats, tr_astats = extract_adaptive_batch(tables[tr], predicates[tr], nested_store, threshold=best_tau, max_tier=best_max_tier)
    va_bms, va_afeats, _ = extract_adaptive_batch(tables[val], predicates[val], nested_store, threshold=best_tau, max_tier=best_max_tier)
    norm_sel = fit_adaptive_normalizer(tr_afeats, threshold=best_tau, max_tier=best_max_tier)
    max_j = max(max(len(x) for x in joins[tr]), max(len(x) for x in joins[val]))
    max_p = max(max(len(x) for x in predicates[tr]), max(len(x) for x in predicates[val]))
    tr_in = encode_with_adaptive_features(tables[tr], joins[tr], predicates[tr], tr_bms, tr_afeats, schema, norm_sel, max_tables=max_j + 1, max_preds=max_p, max_joins=max_j)
    va_in = encode_with_adaptive_features(tables[val], joins[val], predicates[val], va_bms, va_afeats, schema, norm_sel, max_tables=max_j + 1, max_preds=max_p, max_joins=max_j)
    precomp = (schema, norm_sel, (*tr_in, torch.from_numpy(y_norm[tr])), (*va_in, torch.from_numpy(y_norm[val])), cards[val], tr_astats)

    train_adaptive_experiment("mscn-adaptive", "mscn-stable", nested_store, threshold=best_tau, max_tier=best_max_tier, seeds=seeds, models_dir=models_root, force=force_train, precomputed_train_val=precomp)
    train_adaptive_experiment("attn-adaptive", "attn-stable", nested_store, threshold=best_tau, max_tier=best_max_tier, seeds=seeds, models_dir=models_root, force=force_train, precomputed_train_val=precomp)

    # 3. Full 3-seed controlled evaluation across all non-test workloads
    estimators = ("postgres", "mscn-stable", "mscn-matched", "attn-stable", "mscn-adaptive", "attn-adaptive")
    train_sigs, val_sigs = load_train_val_signatures()
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    run_dir = RESEARCH_RUNS_DIR / BRANCH_ID
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)

    per_seed_reports: dict[int, dict[str, Any]] = {s: {} for s in seeds}
    per_seed_records: dict[int, dict[str, list[dict[str, Any]]]] = {s: {} for s in seeds}
    model_meta: dict[str, dict[str, Any]] = {"postgres": {"params": 0}}
    adaptive_workload_stats: dict[str, Any] = {}
    special_slices: dict[str, dict[str, Any]] = {}

    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        for w in EVAL_WORKLOADS:
            queries = load_workload_queries(w)
            parsed = [parse_sql(q["raw_sql"]) for q in queries]
            canons = [canonicalize_parsed(pq) for pq in parsed]
            bms_1k, afeats_w, astats_w = extract_adaptive_batch(
                [pq.tables for pq in parsed], [pq.predicates for pq in parsed],
                nested_store, threshold=best_tau, max_tier=best_max_tier,
            )
            adaptive_workload_stats[w] = astats_w

            pg_est = make_postgres_estimator(conn, name="postgres", cache_path=pg_cache_dir / f"{w}.json")
            pg_preds = np.array(
                [max(float(pg_est.predict_single(pq, bm, {"query_id": q["query_id"]})[0]), 1.0)
                 for q, pq, bm in zip(queries, parsed, bms_1k)],
                dtype=np.float64,
            )
            if pg_est.metadata and callable(pg_est.metadata.get("flush_cache")):
                pg_est.metadata["flush_cache"]()

            # Pre-encode base tensors and adaptive tensors
            base_tensors_cache = None
            for s in seeds:
                preds_map = {"postgres": pg_preds}
                for en in ("mscn-stable", "mscn-matched", "attn-stable"):
                    m, sc, meta = load_checkpoint_model(models_root / en / f"seed{s}.pt", base_store, dev)
                    if base_tensors_cache is None:
                        base_tensors_cache = encode_parsed_queries(parsed, bms_1k, sc)
                    preds_map[en] = unnormalize_cardinality(predict_tensors(m, base_tensors_cache, 512, dev), sc.min_val, sc.max_val)
                    model_meta.setdefault(en, {"params": sum(p.numel() for p in m.parameters()), "train_seconds_by_seed": {}})
                    model_meta[en]["train_seconds_by_seed"][str(s)] = meta.get("train_seconds")

                for en in ("mscn-adaptive", "attn-adaptive"):
                    m, sc, norm, meta = load_adaptive_checkpoint(models_root / en / f"seed{s}.pt", nested_store, dev)
                    t_ad = encode_with_adaptive_features(
                        [pq.tables for pq in parsed], [pq.joins_for_encoding() for pq in parsed], [pq.predicates for pq in parsed],
                        bms_1k, afeats_w, sc, norm,
                    )
                    preds_map[en] = unnormalize_cardinality(predict_tensors(m, t_ad, 512, dev), sc.min_val, sc.max_val)
                    model_meta.setdefault(en, {"params": sum(p.numel() for p in m.parameters()), "train_seconds_by_seed": {}})
                    model_meta[en]["train_seconds_by_seed"][str(s)] = meta.get("train_seconds")

                recs = []
                for i, (q, pq, cq, bm, af) in enumerate(zip(queries, parsed, canons, bms_1k, afeats_w)):
                    actual = int(q["actual"])
                    in_tr = cq.signature in train_sigs
                    in_va = cq.signature in val_sigs
                    matching = {tbl: int(bm[t_idx].sum()) for t_idx, tbl in enumerate(pq.tables)}
                    empty_tbls = [tbl for tbl, cnt in matching.items() if cnt == 0]
                    has_high_card_eq = any(p.op == "=" and p.column in HIGH_CARD_EQ_COLS for p in pq.predicates)
                    any_refined_empty = bool(np.any(af[:, 4] > 0.5))
                    preds_i, qerrs_i, sqerrs_i, sles_i, dirs_i = {}, {}, {}, {}, {}
                    for en in estimators:
                        pv = float(preds_map[en][i])
                        preds_i[en] = round(pv, 4)
                        qe, sqe = compute_qerror(pv, actual)
                        qerrs_i[en] = round(float(qe), 4) if qe is not None else None
                        sqerrs_i[en] = round(float(sqe), 4)
                        sles_i[en] = round(signed_log_error(pv, actual), 6)
                        dirs_i[en] = error_direction(pv, actual)
                    recs.append({
                        "query_id": q["query_id"], "raw_sql": q["raw_sql"], "canonical_query": cq.canonical_sql,
                        "canonical_hash": cq.query_hash, "workload": w,
                        "train_seed": {en: (None if en == "postgres" else s) for en in estimators},
                        "sample_seed": base_store.seed, "actual": actual,
                        "predictions": preds_i, "qerrors": qerrs_i, "shifted_qerrors": sqerrs_i,
                        "signed_log_errors": sles_i, "error_directions": dirs_i,
                        "num_joins": pq.num_joins, "num_tables": len(pq.tables), "num_predicates": pq.num_predicates,
                        "matching_samples": matching, "empty_bitmap_tables": empty_tbls,
                        "any_empty_bitmap": len(empty_tbls) > 0, "any_refined_empty": any_refined_empty,
                        "has_high_card_eq": has_high_card_eq, "timings_ms": {},
                        "ground_truth_method": q.get("ground_truth_method", "benchmark_csv"),
                        "timed_out": bool(q.get("direct_timed_out", False)),
                        "in_train_90k": in_tr, "in_val_10k": in_va, "in_train_or_val": in_tr or in_va,
                    })

                jp = run_dir / f"seed{s}" / f"{w}.jsonl"
                jp.parent.mkdir(parents=True, exist_ok=True)
                with open(jp, "w", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                clean_recs = [r for r in recs if not r["in_train_or_val"]]
                per_seed_reports[s][w] = {
                    "original": summarize_per_query_records(recs, estimators),
                    "leakage_filtered": summarize_per_query_records(clean_recs, estimators),
                }
                per_seed_records[s][w] = recs

            # Dedicated high-cardinality equality & empty-resolved slices (clean positive)
            if not w.endswith("_zero"):
                special_slices[w] = {}
                for slice_name, pred_fn in (
                    ("high_card_eq", lambda r: r["has_high_card_eq"]),
                    ("empty_1k_resolved_by_adaptive", lambda r: r["any_empty_bitmap"] and not r["any_refined_empty"]),
                    ("empty_1k_still_empty_at_100k", lambda r: r["any_empty_bitmap"] and r["any_refined_empty"]),
                ):
                    per_s = []
                    for s in seeds:
                        sub = [r for r in per_seed_records[s][w] if r["actual"] >= 1 and not r["in_train_or_val"] and pred_fn(r)]
                        per_s.append({en: qerror_metrics([r["qerrors"][en] for r in sub]) for en in estimators})
                    special_slices[w][slice_name] = {
                        "n": per_s[0]["postgres"]["n"],
                        "metrics": {en: aggregate_seed_dicts([d[en] for d in per_s]) for en in estimators},
                    }

    agg_workloads: dict[str, Any] = {}
    for w in EVAL_WORKLOADS:
        w_out = {}
        for mode in ("original", "leakage_filtered"):
            m_out: dict[str, Any] = {}
            m_out["overall"] = {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["overall"][en] for s in seeds]) for en in estimators}
            jkeys = list(per_seed_reports[seeds[0]][w][mode]["by_joins"].keys())
            m_out["by_joins"] = {jk: {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_joins"][jk][en] for s in seeds]) for en in estimators} for jk in jkeys}
            m_out["by_train_range"] = {rk: {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_train_range"][rk][en] for s in seeds]) for en in estimators} for rk in ("within_train_max", "beyond_train_max")}
            m_out["by_bitmap"] = {bk: {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_bitmap"][bk][en] for s in seeds]) for en in estimators} for bk in ("empty_bitmap", "non_empty_bitmap")}
            z0 = per_seed_reports[seeds[0]][w][mode]["zero_cardinality"]
            if z0["n"] > 0:
                m_out["zero_cardinality"] = {"n": z0["n"], "shifted_qerror": {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["zero_cardinality"]["shifted_qerror"][en] for s in seeds]) for en in estimators}}
            w_out[mode] = m_out
        agg_workloads[w] = w_out

    paired = {}
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        paired[w] = {}
        clean_idx = [i for i, r in enumerate(per_seed_records[seeds[0]][w]) if r["actual"] >= 1 and not r["in_train_or_val"]]
        empty_idx = [i for i in clean_idx if per_seed_records[seeds[0]][w][i]["any_empty_bitmap"]]
        for label_s, idxs in (("all_clean", clean_idx), ("empty_clean", empty_idx)):
            if not idxs:
                continue
            for a, b in (("attn-adaptive", "attn-stable"), ("mscn-adaptive", "mscn-stable")):
                qa = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][a]) for s in seeds]))) for i in idxs]
                qb = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][b]) for s in seeds]))) for i in idxs]
                paired[w][f"{label_s}__{a}__vs__{b}"] = paired_bootstrap_comparison(qa, qb, n_bootstrap=2000, seed=42)

    summary = {
        "branch_id": BRANCH_ID,
        "seeds": seeds,
        "selected_threshold": best_tau,
        "selected_max_tier": best_max_tier,
        "nested_sample_memory_mb": {str(t): round(nested_store.memory_bytes(t) / (1024 * 1024), 3) for t in ADAPTIVE_TIERS},
        "nested_sample_fingerprint": nested_store.fingerprint,
        "sampling_latency_ind_dev": lat_tradeoff,
        "threshold_dev_ablation_seed1": ablation_eval,
        "adaptive_workload_stats": adaptive_workload_stats,
        "special_slices_clean": special_slices,
        "job_light_q59_sampling": jl59_sampling,
        "job_light_q59_seed1": per_seed_records[seeds[0]]["job-light"][58],
        "models": model_meta,
        "workloads": agg_workloads,
        "paired_comparisons_clean": paired,
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_rows = [["workload", "mode", "estimator", "params", "med_mean", "geo_mean", "p95_mean", "p95_std", "empty_p95_mean"]]
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        for mode in ("original", "leakage_filtered"):
            for en in estimators:
                o = agg_workloads[w][mode]["overall"][en]
                eb = agg_workloads[w][mode]["by_bitmap"]["empty_bitmap"][en]
                csv_rows.append([w, mode, en, model_meta[en]["params"], o["median"]["mean"], o["geo_mean"]["mean"], o["p95"]["mean"], o["p95"]["std"], eb["p95"]["mean"]])
    with open(res_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)

    _plot_branch05(summary, res_dir / "figures")

    print("\n=== Branch 05 Adaptive Sampling Summary (3 seeds, leakage-filtered P95 | Empty-Bitmap P95) ===", flush=True)
    for en in estimators:
        def _p(w):
            o = agg_workloads[w]["leakage_filtered"]["overall"][en]["p95"]
            e = agg_workloads[w]["leakage_filtered"]["by_bitmap"]["empty_bitmap"][en]["p95"]
            return f"{o['mean']:.1f}({e['mean']:.1f})"
        print(f"  {en:16s} | synth={_p('synthetic'):>13s} | scale(c)={_p('scale'):>14s} | jl(c)={_p('job-light'):>15s} | ind_dev={_p('independent_dev'):>15s}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-train", action="store_true")
    add_pg_args(ap)
    args = ap.parse_args(argv)
    run_branch05(pg_config_from_args(args), seeds=args.seeds, smoke=args.smoke, force_train=args.force_train)


if __name__ == "__main__":
    main()
