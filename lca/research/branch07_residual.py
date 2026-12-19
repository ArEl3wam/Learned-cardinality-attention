"""Branch 07: Log-space residual learning over pairwise join fanout (ablations + 3-seed evaluation)."""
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
from lca.data import Schema, _build_schema, _encode, _pad, _read_bitmaps, _read_csv
from lca.db import DEFAULT_DATASETS_DIR, DEFAULT_SAMPLES_DIR, PGConfig, add_pg_args, connect_pg, pg_config_from_args
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed, unnormalize_cardinality
from lca.db.dataset import SampleFingerprintMismatchError, load_checkpoint_model, schema_from_dict, schema_to_dict
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.evaluate import geo_mean, stats
from lca.research import (
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    TRAIN_MAX_CARDINALITY,
    TRAIN_SPLIT_SIZE,
)
from lca.research.canonicalize import canonicalize_parsed, load_train_val_signatures
from lca.research.fanout import (
    JoinStatistics,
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
from lca.research.residual import (
    ResidualAttentionMSCN,
    ResidualMSCN,
    StatContextNormalizer,
    build_stat_context_features,
    compute_residual_loss,
    compute_residual_target,
    fit_stat_context_normalizer,
    invert_residual_prediction,
    residual_qerrors,
)
from lca.research.runner import (
    git_metadata,
    make_postgres_estimator,
    predict_tensors,
    train_model_fast,
)
from lca.research.workloads import load_workload_queries, verify_frozen_workloads

BRANCH_ID = "07-residual-learning"

EVAL_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "independent_dev",
    "independent_dev_zero",
)


def build_residual_model(feats: tuple[int, int, int], stat_feats: int, cfg: dict[str, Any]) -> torch.nn.Module:
    if cfg["model"] == "attn":
        return ResidualAttentionMSCN(*feats, stat_feats=stat_feats, **cfg)
    return ResidualMSCN(*feats, stat_feats=stat_feats, **cfg)


def load_residual_checkpoint(
    ckpt_path: Path,
    sample_store: SampleStore,
    device: torch.device,
) -> tuple[torch.nn.Module, Schema, StatContextNormalizer, JoinStatistics, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("sample_fingerprint") != sample_store.fingerprint:
        raise SampleFingerprintMismatchError(f"Sample fingerprint mismatch for {ckpt_path}.")
    schema = schema_from_dict(ckpt["schema"])
    stat_norm = StatContextNormalizer.from_dict(ckpt["stat_context_normalizer"])
    join_stats = JoinStatistics.from_dict(ckpt["join_statistics"])
    model = build_residual_model(schema.feats, stat_norm.dim, ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, schema, stat_norm, join_stats, meta


def train_residual_experiment(
    exp_name: str,
    base_experiment: str,
    *,
    residual_loss: str = "huber",
    stat_context_mode: str = "reliability",
    empty_alpha: float = 0.5,
    huber_delta: float = 1.0,
    seeds: Sequence[int] = (1, 2, 3),
    overrides: Sequence[str] = (),
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    models_dir: Path | None = None,
    force: bool = False,
    precomputed: dict[str, Any] | None = None,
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
    cfg["residual_loss"] = residual_loss
    cfg["huber_delta"] = huber_delta
    cfg["stat_context_mode"] = stat_context_mode
    cfg["empty_alpha"] = empty_alpha
    cfg["output_act"] = "none"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if precomputed is not None:
        schema = precomputed["schema"]
        join_stats = precomputed["join_stats"]
        tr_base6 = precomputed["tr_base6"]
        va_base6 = precomputed["va_base6"]
        tr_stat_batch = precomputed["tr_stat_batch"]
        va_stat_batch = precomputed["va_stat_batch"]
        tr_tables = precomputed["tr_tables"]
        va_tables = precomputed["va_tables"]
        y_train_cards = precomputed["y_train_cards"]
        y_val_cards = precomputed["y_val_cards"]
    else:
        tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
        schema = _build_schema(tables, joins, predicates, labels)
        bitmaps = _read_bitmaps(datasets_dir / "train", tables, no_bitmaps=False)
        join_stats = extract_join_statistics_from_training()
        stat_est = StatisticalFanoutEstimator(join_stats, mode="pairwise", empty_alpha=empty_alpha)

        n_train = int(cfg["queries"] * 0.9)
        tr = slice(0, n_train)
        val = slice(TRAIN_SPLIT_SIZE, None) if cfg["queries"] >= 10000 else slice(n_train, cfg["queries"])
        s_enc, p_enc, j_enc = _encode(tables, bitmaps, predicates, joins, schema)
        max_j = max(max(len(x) for x in j_enc[tr]), max(len(x) for x in j_enc[val]))
        max_p = max(max(len(x) for x in p_enc[tr]), max(len(x) for x in p_enc[val]))
        max_t = max_j + 1
        tr_s, tr_sm = _pad(s_enc[tr], max_t)
        tr_p, tr_pm = _pad(p_enc[tr], max_p)
        tr_j, tr_jm = _pad(j_enc[tr], max_j)
        va_s, va_sm = _pad(s_enc[val], max_t)
        va_p, va_pm = _pad(p_enc[val], max_p)
        va_j, va_jm = _pad(j_enc[val], max_j)
        tr_base6 = (tr_s, tr_p, tr_j, tr_sm, tr_pm, tr_jm)
        va_base6 = (va_s, va_p, va_j, va_sm, va_pm, va_jm)
        tr_tables, va_tables = tables[tr], tables[val]
        tr_stat_batch = stat_est.estimate_batch(tr_tables, bitmaps[tr])
        va_stat_batch = stat_est.estimate_batch(va_tables, bitmaps[val])
        cards = np.asarray(labels, dtype=np.float64)
        y_train_cards, y_val_cards = cards[tr], cards[val]

    # Build statistical context and exact log-space residual targets
    tr_ctx_raw = build_stat_context_features(tr_stat_batch, tr_tables, mode=stat_context_mode)
    va_ctx_raw = build_stat_context_features(va_stat_batch, va_tables, mode=stat_context_mode)
    stat_norm = fit_stat_context_normalizer(tr_ctx_raw, mode=stat_context_mode)
    tr_ctx = torch.from_numpy(stat_norm.transform(tr_ctx_raw))
    va_ctx = torch.from_numpy(stat_norm.transform(va_ctx_raw))

    tr_res_y = torch.from_numpy(compute_residual_target(y_train_cards, tr_stat_batch["log_cardinality"]))
    va_res_y = torch.from_numpy(compute_residual_target(y_val_cards, va_stat_batch["log_cardinality"]))
    va_log_base = va_stat_batch["log_cardinality"]

    train_tensors = (*tr_base6, tr_ctx, tr_res_y)
    val_tensors = (*va_base6, va_ctx, va_res_y)

    def _val_qerr_fn(pred_res: np.ndarray, val_cards: np.ndarray, _sc: Schema) -> np.ndarray:
        return residual_qerrors(pred_res, va_log_base, val_cards)

    for seed in pending:
        print(
            f"\n=== Training {exp_name} (base={base_experiment}, loss={residual_loss}, ctx={stat_context_mode}) | seed {seed} ===",
            flush=True,
        )
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = build_residual_model(schema.feats, stat_norm.dim, cfg).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        losses, val_curve, best_epoch, train_sec = train_model_fast(
            model,
            train_tensors,
            val_tensors,
            y_val_cards,
            cfg,
            dev,
            schema,
            seed=seed,
            loss_fn=compute_residual_loss,
            pred_to_qerrors=_val_qerr_fn,
        )
        val_pred_res = predict_tensors(model, val_tensors[:-1], cfg["batch"], dev)
        val_q = residual_qerrors(val_pred_res, va_log_base, y_val_cards)
        val_stats = stats(val_q)

        ckpt_path = out_dir / f"seed{seed}.pt"
        json_path = out_dir / f"seed{seed}.json"
        torch.save(
            {
                "format_version": 2,
                "model_family": "residual_fanout",
                "experiment": exp_name,
                "base_experiment": base_experiment,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg,
                "feats": schema.feats,
                "params": n_params,
                "min_val": schema.min_val,
                "max_val": schema.max_val,
                "schema": schema_to_dict(schema),
                "stat_context_normalizer": stat_norm.to_dict(),
                "join_statistics": join_stats.to_dict(),
                "sample_fingerprint": store.fingerprint,
                "sample_seed": store.seed,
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
            "residual_loss": residual_loss,
            "stat_context_mode": stat_context_mode,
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


def predict_residual_ckpt(
    ckpt_path: Path,
    parsed_list,
    bitmaps_list,
    store: SampleStore,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    model, schema, stat_norm, join_stats, meta = load_residual_checkpoint(ckpt_path, store, dev)
    alpha = float(meta["config"].get("empty_alpha", 0.5))
    stat_est = StatisticalFanoutEstimator(join_stats, mode="pairwise", empty_alpha=alpha)
    tables_list = [pq.tables for pq in parsed_list]
    stat_batch = stat_est.estimate_batch(tables_list, bitmaps_list)
    ctx = torch.from_numpy(stat_norm.transform(build_stat_context_features(stat_batch, tables_list, mode=stat_norm.mode)))
    base6 = encode_parsed_queries(parsed_list, bitmaps_list, schema)
    pred_res = predict_tensors(model, (*base6, ctx), 512, dev)
    pred_cards = invert_residual_prediction(pred_res, stat_batch["log_cardinality"])
    info = {
        "params": sum(p.numel() for p in model.parameters()),
        "seed": meta.get("seed"),
        "train_seconds": meta.get("train_seconds"),
        "best_epoch": meta.get("best_epoch"),
        "max_pred": float(pred_cards.max()),
        "num_preds_above_train_max": int(np.sum(pred_cards > TRAIN_MAX_CARDINALITY)),
    }
    return pred_cards, pred_res, info


def _plot_branch07(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "--", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))

    # Panel (a): Leakage-filtered P95 across synthetic, scale(c), job-light(c), ind_dev
    ax = axes[0]
    models = [
        ("postgres", "PG 16", "#2c7fb8"),
        ("attn-stable", "Attn-stable", "#fdae6b"),
        ("stat_pairwise", "Stat-Pairwise", "#9e9ac8"),
        ("stat_hybrid", "Stat-Hybrid", "#756bb1"),
        ("mscn-residual", "MSCN+Res", "#636363"),
        ("mscn-matched-residual", "MSCN-M+Res", "#252525"),
        ("attn-residual", "Attn+Res", "#1b9e77"),
    ]
    ws = ["synthetic", "scale", "job-light", "independent_dev"]
    x = np.arange(len(ws))
    wb = 0.115
    for idx, (m, lbl, col) in enumerate(models):
        ys = [summary["workloads"][w]["leakage_filtered"]["overall"][m]["p95"]["mean"] for w in ws]
        stds = [summary["workloads"][w]["leakage_filtered"]["overall"][m]["p95"]["std"] or 0.0 for w in ws]
        offset = (idx - (len(models) - 1) / 2.0) * wb
        ax.bar(x + offset, ys, wb, yerr=stds, capsize=1.5, label=lbl, color=col)
    ax.set_yscale("log")
    ax.set_xticks(x, ["synthetic", "scale (clean)", "job-light (clean)", "independent_dev"])
    ax.set(ylabel="P95 Q-error (log scale, mean ± std)", title="(a) Residual learning vs baselines & statistical estimators")
    ax.legend(loc="upper left", fontsize=7.5, ncol=2, framealpha=0.92)

    # Panel (b): P95 by join count (0..4) on independent_dev
    ax = axes[1]
    bj = summary["workloads"]["independent_dev"]["leakage_filtered"]["by_joins"]
    ks = sorted(bj.keys(), key=int)
    xs = [int(k) for k in ks]
    for m, lbl, col, mk, ls in (
        ("postgres", "PG 16", "#2c7fb8", "o", "--"),
        ("attn-stable", "Attn-stable", "#e67e22", "^", "-."),
        ("stat_hybrid", "Stat-Hybrid", "#756bb1", "D", ":"),
        ("mscn-matched-residual", "MSCN-M+Res", "#252525", "s", "--"),
        ("attn-residual", "Attn+Res", "#1b9e77", "*", "-"),
    ):
        ys = [bj[k][m]["p95"]["mean"] for k in ks]
        ax.plot(xs, ys, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.5, color=col, label=lbl)
    ax.axvline(2.5, color="#444", linestyle=":", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xticks(xs, [f"{k}" for k in ks])
    ax.set(xlabel="Number of joins", ylabel="P95 Q-error (log scale)", title="(b) independent_dev: P95 Q-error scaling across 0-4 joins")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig_07_residual_learning.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def run_branch07(cfg: PGConfig, *, seeds: list[int] = [1, 2, 3], smoke: bool = False, force_train: bool = False) -> dict[str, Any]:
    verify_frozen_workloads()
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if smoke:
        print("=== Branch 07 Smoke Test (3k queries, 2 epochs) ===", flush=True)
        for nm, base, loss_n in (
            ("_smoke_mscn-res-huber", "mscn-stable", "huber"),
            ("_smoke_attn-res-logmse", "attn-stable", "logmse"),
            ("_smoke_attn-res-qerror", "attn-stable", "qerror"),
        ):
            train_residual_experiment(nm, base, residual_loss=loss_n, stat_context_mode="reliability", seeds=[1], overrides=["queries=3000", "epochs=2"], force=True)
        print("Branch 07 smoke test passed!", flush=True)
        return {"smoke": True}

    # Precompute base 6 tensors + statistical base estimates once for all 100k train/val queries!
    tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
    schema = _build_schema(tables, joins, predicates, labels)
    bitmaps = _read_bitmaps(DEFAULT_DATASETS_DIR / "train", tables, no_bitmaps=False)
    join_stats = extract_join_statistics_from_training()
    stat_est = StatisticalFanoutEstimator(join_stats, mode="pairwise", empty_alpha=0.5)

    tr, val = slice(0, TRAIN_SPLIT_SIZE), slice(TRAIN_SPLIT_SIZE, None)
    s_enc, p_enc, j_enc = _encode(tables, bitmaps, predicates, joins, schema)
    max_j = max(max(len(x) for x in j_enc[tr]), max(len(x) for x in j_enc[val]))
    max_p = max(max(len(x) for x in p_enc[tr]), max(len(x) for x in p_enc[val]))
    max_t = max_j + 1
    tr_s, tr_sm = _pad(s_enc[tr], max_t)
    tr_p, tr_pm = _pad(p_enc[tr], max_p)
    tr_j, tr_jm = _pad(j_enc[tr], max_j)
    va_s, va_sm = _pad(s_enc[val], max_t)
    va_p, va_pm = _pad(p_enc[val], max_p)
    va_j, va_jm = _pad(j_enc[val], max_j)
    cards = np.asarray(labels, dtype=np.float64)

    precomp = {
        "schema": schema,
        "join_stats": join_stats,
        "tr_base6": (tr_s, tr_p, tr_j, tr_sm, tr_pm, tr_jm),
        "va_base6": (va_s, va_p, va_j, va_sm, va_pm, va_jm),
        "tr_stat_batch": stat_est.estimate_batch(tables[tr], bitmaps[tr]),
        "va_stat_batch": stat_est.estimate_batch(tables[val], bitmaps[val]),
        "tr_tables": tables[tr],
        "va_tables": tables[val],
        "y_train_cards": cards[tr],
        "y_val_cards": cards[val],
    }

    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"

    # 1. Loss & stat-context ablation on independent_dev (seed 1)
    ablation_specs = [
        ("attn-res-logmse-rel", "logmse", "reliability"),
        ("attn-res-huber-rel", "huber", "reliability"),
        ("attn-res-qerror-rel", "qerror", "reliability"),
        ("attn-res-logmse-full", "logmse", "full"),
        ("attn-res-huber-full", "huber", "full"),
    ]
    for nm, loss_n, ctx_m in ablation_specs:
        train_residual_experiment(
            nm, "attn-stable", residual_loss=loss_n, stat_context_mode=ctx_m,
            seeds=[1], models_dir=models_root, force=force_train, precomputed=precomp,
        )

    dev_queries = load_workload_queries("independent_dev")
    dev_parsed = [parse_sql(q["raw_sql"]) for q in dev_queries]
    dev_bms = [generate_bitmaps_for_parsed(pq, store) for pq in dev_parsed]
    dev_actuals = [int(q["actual"]) for q in dev_queries]

    ablation_dev: dict[str, Any] = {}
    for nm, loss_n, ctx_m in ablation_specs:
        pc, pr, info = predict_residual_ckpt(models_root / nm / "seed1.pt", dev_parsed, dev_bms, store, dev)
        qs = [compute_qerror(float(c), a)[0] for c, a in zip(pc, dev_actuals)]
        sles = [signed_log_error(float(c), a) for c, a in zip(pc, dev_actuals)]
        dirs = [error_direction(float(c), a) for c, a in zip(pc, dev_actuals)]
        ablation_dev[nm] = {
            "residual_loss": loss_n,
            "stat_context_mode": ctx_m,
            **qerror_metrics(qs, sles, dirs),
            "num_preds_above_train_max": info["num_preds_above_train_max"],
            "max_pred": info["max_pred"],
        }

    print("\n=== Residual Loss & Context Ablation on independent_dev (seed 1) ===", flush=True)
    for nm, d in ablation_dev.items():
        print(
            f"  {nm:22s} | med={d['median']:5.2f} geo={d['geo_mean']:5.2f} p95={d['p95']:6.2f} p99={d['p99']:7.2f} | "
            f">460.5M preds={d['num_preds_above_train_max']:2d} (max={d['max_pred']:,.0f})",
            flush=True,
        )

    # Select best (loss, context) strictly on independent_dev (balanced geo_mean & p95!)
    best_ab = min(ablation_specs, key=lambda s: (ablation_dev[s[0]]["geo_mean"] * (ablation_dev[s[0]]["p95"] ** 0.25)))
    best_nm, best_loss, best_ctx = best_ab
    print(f"\nSelected on independent_dev: {best_nm} (loss={best_loss}, stat_context={best_ctx})", flush=True)

    # 2. Train 3-seed controlled MSCN, MSCN-matched, and AttentionMSCN residual models with identical statistical context
    for nm, base_e in (
        ("mscn-residual", "mscn-stable"),
        ("mscn-matched-residual", "mscn-matched"),
        ("attn-residual", "attn-stable"),
    ):
        train_residual_experiment(
            nm, base_e, residual_loss=best_loss, stat_context_mode=best_ctx,
            seeds=seeds, models_dir=models_root, force=force_train, precomputed=precomp,
        )

    # 3. Full 3-seed evaluation
    estimators = (
        "postgres",
        "mscn-matched",
        "attn-stable",
        "stat_pairwise",
        "stat_hybrid",
        "mscn-residual",
        "mscn-matched-residual",
        "attn-residual",
    )
    train_sigs, val_sigs = load_train_val_signatures()
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    run_dir = RESEARCH_RUNS_DIR / BRANCH_ID
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)

    per_seed_reports: dict[int, dict[str, Any]] = {s: {} for s in seeds}
    per_seed_records: dict[int, dict[str, list[dict[str, Any]]]] = {s: {} for s in seeds}
    model_meta: dict[str, dict[str, Any]] = {"postgres": {"params": 0}, "stat_pairwise": {"params": 0}, "stat_hybrid": {"params": 1_185_537}}
    extrap_stats: dict[str, dict[str, Any]] = {}

    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        for w in EVAL_WORKLOADS:
            queries = load_workload_queries(w)
            parsed = [parse_sql(q["raw_sql"]) for q in queries]
            canons = [canonicalize_parsed(pq) for pq in parsed]
            bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]
            tables_list = [pq.tables for pq in parsed]
            n_joins = np.array([pq.num_joins for pq in parsed])

            pg_est = make_postgres_estimator(conn, name="postgres", cache_path=pg_cache_dir / f"{w}.json")
            pg_preds = np.array(
                [max(float(pg_est.predict_single(pq, bm, {"query_id": q["query_id"]})[0]), 1.0)
                 for q, pq, bm in zip(queries, parsed, bms)],
                dtype=np.float64,
            )
            if pg_est.metadata and callable(pg_est.metadata.get("flush_cache")):
                pg_est.metadata["flush_cache"]()

            stat_batch = stat_est.estimate_batch(tables_list, bms)
            base6 = encode_parsed_queries(parsed, bms, schema)

            for s in seeds:
                preds_map = {"postgres": pg_preds, "stat_pairwise": stat_batch["cardinality"]}
                for en in ("mscn-matched", "attn-stable"):
                    m, sc, meta = load_checkpoint_model(models_root / en / f"seed{s}.pt", store, dev)
                    preds_map[en] = unnormalize_cardinality(predict_tensors(m, base6, 512, dev), sc.min_val, sc.max_val)
                    model_meta.setdefault(en, {"params": sum(p.numel() for p in m.parameters()), "train_seconds_by_seed": {}})
                    model_meta[en]["train_seconds_by_seed"][str(s)] = meta.get("train_seconds")

                hyb_cards, _ = hybrid_combine(stat_batch["cardinality"], preds_map["attn-stable"], n_joins, stat_batch["used_empty_fallback"])
                preds_map["stat_hybrid"] = hyb_cards

                res_raw_map = {}
                for en in ("mscn-residual", "mscn-matched-residual", "attn-residual"):
                    pc, pr, info = predict_residual_ckpt(models_root / en / f"seed{s}.pt", parsed, bms, store, dev)
                    preds_map[en] = pc
                    res_raw_map[en] = pr
                    model_meta.setdefault(en, {"params": info["params"], "train_seconds_by_seed": {}})
                    model_meta[en]["train_seconds_by_seed"][str(s)] = info["train_seconds"]
                    extrap_stats.setdefault(w, {}).setdefault(en, {})[str(s)] = {
                        "max_pred": info["max_pred"],
                        "num_preds_above_train_max": info["num_preds_above_train_max"],
                    }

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
                        "train_seed": {en: (None if en in ("postgres", "stat_pairwise") else s) for en in estimators},
                        "sample_seed": store.seed, "actual": actual,
                        "predictions": preds_i, "qerrors": qerrs_i, "shifted_qerrors": sqerrs_i,
                        "signed_log_errors": sles_i, "error_directions": dirs_i,
                        "predicted_residuals_log": {en: round(float(res_raw_map[en][i]), 5) for en in res_raw_map},
                        "log_c_base": round(float(stat_batch["log_cardinality"][i]), 5),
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
        for a, b in (
            ("attn-residual", "attn-stable"),
            ("attn-residual", "stat_hybrid"),
            ("attn-residual", "stat_pairwise"),
            ("attn-residual", "mscn-matched-residual"),
            ("mscn-residual", "mscn-matched"),
            ("mscn-matched-residual", "mscn-matched"),
            ("attn-residual", "postgres"),
        ):
            qa = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][a]) for s in seeds]))) for i in clean_idx]
            qb = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][b]) for s in seeds]))) for i in clean_idx]
            paired[w][f"{a}__vs__{b}"] = paired_bootstrap_comparison(qa, qb, n_bootstrap=2000, seed=42)

    summary = {
        "branch_id": BRANCH_ID,
        "seeds": seeds,
        "selected_loss": best_loss,
        "selected_stat_context": best_ctx,
        "loss_context_dev_ablation_seed1": ablation_dev,
        "models": model_meta,
        "extrapolation_above_train_max": extrap_stats,
        "job_light_q59_seed1": per_seed_records[seeds[0]]["job-light"][58],
        "workloads": agg_workloads,
        "paired_comparisons_clean": paired,
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_rows = [["workload", "mode", "estimator", "params", "med_mean", "geo_mean", "p95_mean", "p95_std", "p99_mean", "under_rate"]]
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        for mode in ("original", "leakage_filtered"):
            for en in estimators:
                o = agg_workloads[w][mode]["overall"][en]
                csv_rows.append([w, mode, en, model_meta[en]["params"], o["median"]["mean"], o["geo_mean"]["mean"], o["p95"]["mean"], o["p95"]["std"], o["p99"]["mean"], o["under_rate"]["mean"]])
    with open(res_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)

    _plot_branch07(summary, res_dir / "figures")

    print("\n=== Branch 07 Residual Learning Summary (3 seeds, leakage-filtered Med / Geo / P95) ===", flush=True)
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        print(f"\n[{w}]", flush=True)
        for en in estimators:
            o = agg_workloads[w]["leakage_filtered"]["overall"][en]
            print(f"  {en:22s} | med={o['median']['mean']:5.2f} | geo={o['geo_mean']['mean']:5.2f} | p95={o['p95']['mean']:7.2f}±{o['p95']['std']:5.2f} | p99={o['p99']['mean']:8.2f}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-train", action="store_true")
    add_pg_args(ap)
    args = ap.parse_args(argv)
    run_branch07(pg_config_from_args(args), seeds=args.seeds, smoke=args.smoke, force_train=args.force_train)


if __name__ == "__main__":
    main()
