"""Branch 04: Structural query/table/predicate feature training, ablations, and evaluation."""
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
from lca.data import Schema, _build_schema, _read_bitmaps, _read_csv
from lca.db import DEFAULT_DATASETS_DIR, DEFAULT_SAMPLES_DIR, PGConfig, add_pg_args, connect_pg, pg_config_from_args
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed, unnormalize_cardinality
from lca.db.dataset import SampleFingerprintMismatchError, load_checkpoint_model, schema_from_dict, schema_to_dict
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.evaluate import geo_mean, qerrors, stats
from lca.research import (
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    TRAIN_SPLIT_SIZE,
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
    git_metadata,
    make_postgres_estimator,
    predict_tensors,
    train_model_fast,
)
from lca.research.structural_features import (
    ALL_FEATURE_GROUPS,
    StructuralAttentionMSCN,
    StructuralMSCN,
    StructuralNormalizer,
    encode_with_structural_features,
    extract_raw_structural_features,
    fit_structural_normalizer,
)
from lca.research.workloads import load_workload_queries, verify_frozen_workloads

BRANCH_ID = "04-structural-features"

EVAL_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "independent_dev",
    "independent_dev_zero",
)

ABLATION_CONFIGS: dict[str, tuple[str, tuple[str, ...]]] = {
    "attn-struct-counts": ("attn-stable", ("query_counts",)),
    "attn-struct-query": ("attn-stable", ("query_counts", "query_sel")),
    "attn-struct-table": ("attn-stable", ("table_struct", "pred_struct")),
    "attn-struct": ("attn-stable", ALL_FEATURE_GROUPS),
}

MAIN_CONFIGS: dict[str, tuple[str, tuple[str, ...]]] = {
    "mscn-struct": ("mscn-stable", ALL_FEATURE_GROUPS),
    "mscn-matched-struct": ("mscn-matched", ALL_FEATURE_GROUPS),
    "attn-struct": ("attn-stable", ALL_FEATURE_GROUPS),
}


def build_structural_model(
    base_feats: tuple[int, int, int],
    normalizer: StructuralNormalizer,
    cfg: dict[str, Any],
) -> torch.nn.Module:
    s_dim = base_feats[0] + normalizer.table_dim
    p_dim = base_feats[1] + normalizer.pred_dim
    j_dim = base_feats[2]
    q_dim = normalizer.query_dim
    if cfg["model"] == "attn":
        return StructuralAttentionMSCN(s_dim, p_dim, j_dim, query_feats=q_dim, **cfg)
    return StructuralMSCN(s_dim, p_dim, j_dim, query_feats=q_dim, **cfg)


def load_structural_checkpoint(
    ckpt_path: Path,
    sample_store: SampleStore,
    device: torch.device,
) -> tuple[torch.nn.Module, Schema, StructuralNormalizer, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("sample_fingerprint") != sample_store.fingerprint:
        raise SampleFingerprintMismatchError(f"Fingerprint mismatch for {ckpt_path}.")
    schema = schema_from_dict(ckpt["schema"])
    normalizer = StructuralNormalizer.from_dict(ckpt["structural_normalizer"])
    model = build_structural_model(schema.feats, normalizer, ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, schema, normalizer, meta


def train_structural_experiment(
    exp_name: str,
    base_experiment: str,
    feature_groups: Sequence[str],
    *,
    seeds: Sequence[int] = (1, 2, 3),
    overrides: Sequence[str] = (),
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    models_dir: Path | None = None,
    force: bool = False,
    preloaded_raw: tuple | None = None,
) -> list[Path]:
    store = SampleStore.load(samples_dir)
    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    out_dir = models_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = [int(s) for s in seeds if force or not (out_dir / f"seed{s}.pt").exists()]
    if not pending:
        print(f"Skipping {exp_name}: seeds {list(seeds)} already trained in {out_dir}.", flush=True)
        return [out_dir / f"seed{s}.pt" for s in seeds]

    cfg = load_experiment(base_experiment, overrides)
    cfg["structural_groups"] = list(feature_groups)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if preloaded_raw is None:
        tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
        schema = _build_schema(tables, joins, predicates, labels)
        bitmaps = _read_bitmaps(datasets_dir / "train", tables, no_bitmaps=cfg["no_bitmaps"])
    else:
        tables, joins, predicates, labels, schema, bitmaps = preloaded_raw

    cards = np.asarray(labels, dtype=np.float64)
    y_norm = np.clip((np.log(cards) - schema.min_val) / (schema.max_val - schema.min_val), 0.0, 1.0).astype(np.float32)

    n_train = int(cfg["queries"] * 0.9)
    tr = slice(0, n_train)
    val = slice(TRAIN_SPLIT_SIZE, None) if cfg["queries"] >= 10000 else slice(n_train, cfg["queries"])

    # Fit structural normalizer STRICTLY on the training split (never val/test)!
    q_tr, t_tr, p_tr = extract_raw_structural_features(
        tables[tr], joins[tr], predicates[tr], bitmaps[tr], store, groups=feature_groups
    )
    normalizer = fit_structural_normalizer(q_tr, t_tr, p_tr, feature_groups)

    max_j = max(max(len(x) for x in joins[tr]), max(len(x) for x in joins[val]))
    max_p = max(max(len(x) for x in predicates[tr]), max(len(x) for x in predicates[val]))
    max_t = max_j + 1

    tr_inputs = encode_with_structural_features(
        tables[tr], joins[tr], predicates[tr], bitmaps[tr], schema, store, normalizer,
        max_tables=max_t, max_preds=max_p, max_joins=max_j,
    )
    va_inputs = encode_with_structural_features(
        tables[val], joins[val], predicates[val], bitmaps[val], schema, store, normalizer,
        max_tables=max_t, max_preds=max_p, max_joins=max_j,
    )
    train_tensors = (*tr_inputs, torch.from_numpy(y_norm[tr]))
    val_tensors = (*va_inputs, torch.from_numpy(y_norm[val]))
    y_val = cards[val]

    for seed in pending:
        print(f"\n=== Training {exp_name} (base={base_experiment}, groups={list(feature_groups)}) | seed {seed} ===", flush=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = build_structural_model(schema.feats, normalizer, cfg).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        losses, val_curve, best_epoch, train_sec = train_model_fast(
            model, train_tensors, val_tensors, y_val, cfg, dev, schema, seed=seed,
        )

        val_pred = predict_tensors(model, va_inputs, cfg["batch"], dev)
        val_q = qerrors(val_pred, y_val, schema.min_val, schema.max_val)
        val_stats = stats(val_q)

        ckpt_path = out_dir / f"seed{seed}.pt"
        json_path = out_dir / f"seed{seed}.json"
        torch.save(
            {
                "format_version": 2,
                "model_family": "structural",
                "experiment": exp_name,
                "base_experiment": base_experiment,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg,
                "feats": schema.feats,
                "params": n_params,
                "min_val": schema.min_val,
                "max_val": schema.max_val,
                "schema": schema_to_dict(schema),
                "structural_normalizer": normalizer.to_dict(),
                "sample_fingerprint": store.fingerprint,
                "sample_seed": store.seed,
                "n_samples": store.n_samples,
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
            "feature_groups": list(feature_groups),
            "seed": seed,
            "params": n_params,
            "train_seconds": round(train_sec, 2),
            "best_epoch": best_epoch,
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


def _predict_any_ckpt(ckpt_path: Path, parsed_list, bitmaps_list, store: SampleStore, dev: torch.device) -> tuple[np.ndarray, dict]:
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if raw_ckpt.get("model_family") == "structural":
        model, schema, normalizer, meta = load_structural_checkpoint(ckpt_path, store, dev)
        tensors = encode_with_structural_features(
            [pq.tables for pq in parsed_list],
            [pq.joins_for_encoding() for pq in parsed_list],
            [pq.predicates for pq in parsed_list],
            bitmaps_list,
            schema,
            store,
            normalizer,
        )
    else:
        model, schema, meta = load_checkpoint_model(ckpt_path, store, dev)
        tensors = encode_parsed_queries(parsed_list, bitmaps_list, schema)
    pn = predict_tensors(model, tensors, 512, dev)
    cards = unnormalize_cardinality(pn, schema.min_val, schema.max_val)
    info = {
        "params": sum(p.numel() for p in model.parameters()),
        "seed": meta.get("seed"),
        "train_seconds": meta.get("train_seconds"),
        "best_epoch": meta.get("best_epoch"),
    }
    return cards, info


def _plot_branch04(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "--", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    # Panel (a): Base vs +Structural P95 across scale(clean), job-light(clean), independent_dev
    ax = axes[0]
    models = [
        ("mscn-stable", "MSCN-stable", "#adb5bd"),
        ("mscn-struct", "MSCN+Struct", "#495057"),
        ("attn-stable", "Attn-stable", "#fdae6b"),
        ("attn-struct", "Attn+Struct", "#d94801"),
    ]
    ws = ["scale", "job-light", "independent_dev"]
    x = np.arange(len(ws))
    wb = 0.19
    for idx, (m, lbl, col) in enumerate(models):
        means = [summary["workloads"][w]["leakage_filtered"]["overall"][m]["p95"]["mean"] for w in ws]
        stds = [summary["workloads"][w]["leakage_filtered"]["overall"][m]["p95"]["std"] or 0.0 for w in ws]
        ax.bar(x + (idx - 1.5) * wb, means, wb, yerr=stds, capsize=2, label=lbl, color=col)
    ax.set_yscale("log")
    ax.set_xticks(x, ["scale (clean)", "job-light (clean)", "independent_dev"])
    ax.set(ylabel="P95 Q-error (log scale, mean ± std)", title="(a) Structural features vs baselines (3 seeds)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    # Panel (b): Feature group ablations on independent_dev (seed 1)
    ax = axes[1]
    ab = summary["dev_ablations_seed1"]
    names = ["attn-stable", "attn-struct-counts", "attn-struct-query", "attn-struct-table", "attn-struct"]
    short = ["Baseline\n(none)", "+Counts\nonly", "+Query\n(counts+sel)", "+Token\n(table+pred)", "+All\nstructural"]
    x2 = np.arange(len(names))
    p95s = [ab[n]["p95"] for n in names]
    geos = [ab[n]["geo_mean"] for n in names]
    bars = ax.bar(x2, p95s, 0.55, color=["#adb5bd", "#74c476", "#31a354", "#6baed6", "#d94801"])
    for b, v, g in zip(bars, p95s, geos):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.04, f"P95={v:.1f}\n(geo={g:.2f})", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x2, short)
    ax.set_ylim(top=max(p95s) * 1.25)
    ax.set(ylabel="independent_dev P95 Q-error", title="(b) Feature-group ablation on independent_dev (seed 1)")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig_04_structural_features.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def run_branch04(cfg: PGConfig, *, seeds: list[int] = [1, 2, 3], smoke: bool = False, force_train: bool = False) -> dict[str, Any]:
    verify_frozen_workloads()
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load training data once to reuse across all runs
    tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
    schema = _build_schema(tables, joins, predicates, labels)
    bitmaps = _read_bitmaps(DEFAULT_DATASETS_DIR / "train", tables, no_bitmaps=False)
    preloaded = (tables, joins, predicates, labels, schema, bitmaps)

    if smoke:
        print("=== Branch 04 Smoke Test (3k queries, 2 epochs) ===", flush=True)
        for nm, (base_exp, grps) in (("mscn-struct", ("mscn-stable", ALL_FEATURE_GROUPS)), ("attn-struct", ("attn-stable", ALL_FEATURE_GROUPS))):
            train_structural_experiment(
                f"_smoke_{nm}", base_exp, grps, seeds=[1], overrides=["queries=3000", "epochs=2"], force=True, preloaded_raw=preloaded
            )
        print("Branch 04 smoke test passed!", flush=True)
        return {"smoke": True}

    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"

    # 1. Train dev ablations (seed 1) for AttentionMSCN feature groups
    for nm, (base_exp, grps) in ABLATION_CONFIGS.items():
        if nm == "attn-struct":
            continue  # trained for all 3 seeds below
        train_structural_experiment(nm, base_exp, grps, seeds=[1], models_dir=models_root, force=force_train, preloaded_raw=preloaded)

    # 2. Train main structural models across all 3 seeds
    for nm, (base_exp, grps) in MAIN_CONFIGS.items():
        train_structural_experiment(nm, base_exp, grps, seeds=seeds, models_dir=models_root, force=force_train, preloaded_raw=preloaded)

    # 3. Evaluate dev ablations (seed 1) on independent_dev
    dev_queries = load_workload_queries("independent_dev")
    dev_parsed = [parse_sql(q["raw_sql"]) for q in dev_queries]
    dev_bms = [generate_bitmaps_for_parsed(pq, store) for pq in dev_parsed]
    dev_actuals = [int(q["actual"]) for q in dev_queries]
    dev_ablations = {}
    for nm in ("attn-stable", "attn-struct-counts", "attn-struct-query", "attn-struct-table", "attn-struct"):
        cards, info = _predict_any_ckpt(models_root / nm / "seed1.pt", dev_parsed, dev_bms, store, dev)
        qs = [compute_qerror(float(c), a)[0] for c, a in zip(cards, dev_actuals)]
        sles = [signed_log_error(float(c), a) for c, a in zip(cards, dev_actuals)]
        dirs = [error_direction(float(c), a) for c, a in zip(cards, dev_actuals)]
        from lca.research.metrics import qerror_metrics
        dev_ablations[nm] = {**qerror_metrics(qs, sles, dirs), "params": info["params"]}

    print("\n=== Feature-Group Ablation on independent_dev (seed 1) ===", flush=True)
    for nm, d in dev_ablations.items():
        print(f"  {nm:22s} ({d['params']:9,d} params) | med={d['median']:5.2f} geo={d['geo_mean']:5.2f} p95={d['p95']:7.2f} p99={d['p99']:8.2f}", flush=True)

    # 4. Full 3-seed controlled evaluation comparing baselines vs +structural
    estimators = ("postgres", "mscn-stable", "mscn-matched", "attn-stable", "mscn-struct", "mscn-matched-struct", "attn-struct")
    train_sigs, val_sigs = load_train_val_signatures()
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    run_dir = RESEARCH_RUNS_DIR / BRANCH_ID
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)

    per_seed_reports: dict[int, dict[str, Any]] = {s: {} for s in seeds}
    per_seed_records: dict[int, dict[str, list[dict[str, Any]]]] = {s: {} for s in seeds}
    model_meta: dict[str, dict[str, Any]] = {"postgres": {"params": 0}}

    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        for w in EVAL_WORKLOADS:
            queries = load_workload_queries(w)
            parsed = [parse_sql(q["raw_sql"]) for q in queries]
            canons = [canonicalize_parsed(pq) for pq in parsed]
            bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]

            pg_est = make_postgres_estimator(conn, name="postgres", cache_path=pg_cache_dir / f"{w}.json")
            pg_preds = np.array(
                [max(float(pg_est.predict_single(pq, bm, {"query_id": q["query_id"]})[0]), 1.0)
                 for q, pq, bm in zip(queries, parsed, bms)],
                dtype=np.float64,
            )
            if pg_est.metadata and callable(pg_est.metadata.get("flush_cache")):
                pg_est.metadata["flush_cache"]()

            for s in seeds:
                preds_map = {"postgres": pg_preds}
                for en in estimators[1:]:
                    cards, info = _predict_any_ckpt(models_root / en / f"seed{s}.pt", parsed, bms, store, dev)
                    preds_map[en] = cards
                    model_meta.setdefault(en, {"params": info["params"], "train_seconds_by_seed": {}})
                    model_meta[en]["train_seconds_by_seed"][str(s)] = info["train_seconds"]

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
                    recs.append({
                        "query_id": q["query_id"], "raw_sql": q["raw_sql"], "canonical_query": cq.canonical_sql,
                        "canonical_hash": cq.query_hash, "workload": w,
                        "train_seed": {en: (None if en == "postgres" else s) for en in estimators},
                        "sample_seed": store.seed, "actual": actual,
                        "predictions": preds_i, "qerrors": qerrs_i, "shifted_qerrors": sqerrs_i,
                        "signed_log_errors": sles_i, "error_directions": dirs_i,
                        "num_joins": pq.num_joins, "num_tables": len(pq.tables), "num_predicates": pq.num_predicates,
                        "matching_samples": matching, "empty_bitmap_tables": empty_tbls,
                        "any_empty_bitmap": len(empty_tbls) > 0, "timings_ms": {},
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
        for a, b in (("mscn-struct", "mscn-stable"), ("mscn-matched-struct", "mscn-matched"), ("attn-struct", "attn-stable"), ("attn-struct", "mscn-matched-struct")):
            qa = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][a]) for s in seeds]))) for i in clean_idx]
            qb = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][b]) for s in seeds]))) for i in clean_idx]
            paired[w][f"{a}__vs__{b}"] = paired_bootstrap_comparison(qa, qb, n_bootstrap=2000, seed=42)

    summary = {
        "branch_id": BRANCH_ID,
        "seeds": seeds,
        "models": model_meta,
        "dev_ablations_seed1": dev_ablations,
        "workloads": agg_workloads,
        "paired_comparisons_clean": paired,
        "job_light_q59_seed1": per_seed_records[seeds[0]]["job-light"][58],
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_rows = [["workload", "mode", "estimator", "params", "med_mean", "geo_mean", "p95_mean", "p95_std", "p99_mean"]]
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        for mode in ("original", "leakage_filtered"):
            for en in estimators:
                o = agg_workloads[w][mode]["overall"][en]
                csv_rows.append([w, mode, en, model_meta[en]["params"], o["median"]["mean"], o["geo_mean"]["mean"], o["p95"]["mean"], o["p95"]["std"], o["p99"]["mean"]])
    with open(res_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)

    _plot_branch04(summary, res_dir / "figures")

    print("\n=== Branch 04 Structural Features (3 seeds, leakage-filtered P95) ===", flush=True)
    for en in estimators:
        def _p(w):
            d = agg_workloads[w]["leakage_filtered"]["overall"][en]["p95"]
            return f"{d['mean']:.2f}±{d['std']:.2f}"
        print(f"  {en:22s} ({model_meta[en]['params']:9,d}) | synth={_p('synthetic'):>12s} | scale(c)={_p('scale'):>14s} | jl(c)={_p('job-light'):>14s} | ind_dev={_p('independent_dev'):>14s}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-train", action="store_true")
    add_pg_args(ap)
    args = ap.parse_args(argv)
    run_branch04(pg_config_from_args(args), seeds=args.seeds, smoke=args.smoke, force_train=args.force_train)


if __name__ == "__main__":
    main()
