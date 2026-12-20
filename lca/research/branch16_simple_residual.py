"""Branch 16: Simple Residual Attention exploratory experiment (train + evaluate + export)."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lca.config import ROOT, load_experiment
from lca.data import _build_schema, _encode, _pad, _read_bitmaps, _read_csv
from lca.db import DEFAULT_DATASETS_DIR, DEFAULT_SAMPLES_DIR
from lca.db.bitmaps import generate_bitmaps_batch, generate_bitmaps_for_parsed, write_bitmaps
from lca.db.dataset import SampleFingerprintMismatchError, schema_to_dict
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
from lca.research.metrics import (
    compute_qerror,
    error_direction,
    paired_bootstrap_comparison,
    signed_log_error,
    summarize_per_query_records,
)
from lca.research.residual import (
    compute_residual_loss,
    compute_residual_target,
    fit_stat_context_normalizer,
    residual_qerrors,
)
from lca.research.runner import git_metadata, predict_tensors, train_model_fast
from lca.research.simple_residual import (
    ESTIMATOR_NAME,
    MODEL_FAMILY,
    build_simple_residual_model,
    build_simple_stat_context,
    estimate_simple_stat_batch,
    load_table_sizes,
    predict_simple_residual_ckpt,
)
from lca.research.workloads import load_workload_queries, verify_frozen_workloads

BRANCH_ID = "16-simple-residual-attention"
EXPERIMENT_NAME = "attn-simple-residual"

EVAL_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "independent_dev",
    "independent_dev_zero",
)

ESTIMATORS: tuple[str, ...] = (
    "E3_attn_stable",
    "E11_attn_residual",
    "simple_stat",
    "attn_simple_residual",
)

ARCHIVED_PREDICTIONS_DIR = ROOT / "research_artifacts" / "predictions"
ARCHIVED_MODELS_META_PATH = ROOT / "research_artifacts" / "metadata" / "models_metadata.json"


def _load_verified_train_bitmaps(
    tables: list[list[str]],
    predicates: list[list[list[str]]],
    store: SampleStore,
    datasets_dir: Path,
) -> list[np.ndarray]:
    """Load seed42 training bitmaps, regenerating from `store` if missing; never substitute main bitmaps."""
    bm_path = datasets_dir / "train.bitmaps"
    meta_path = datasets_dir / "metadata.json"
    if bm_path.exists():
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing dataset metadata alongside {bm_path}: {meta_path}")
        ds_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if ds_meta.get("sample_fingerprint") != store.fingerprint:
            raise SampleFingerprintMismatchError(
                f"Dataset fingerprint ({ds_meta.get('sample_fingerprint')}) != sample store ({store.fingerprint})."
            )
        return _read_bitmaps(datasets_dir / "train", tables, no_bitmaps=False)

    print(f"Regenerating missing seed{store.seed} train bitmaps into {bm_path}...", flush=True)
    bitmaps = generate_bitmaps_batch(tables, predicates, store)
    write_bitmaps(bm_path, bitmaps)
    return bitmaps


def train_simple_residual(
    *,
    exp_name: str = EXPERIMENT_NAME,
    seed: int = 1,
    overrides: Sequence[str] = (),
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    models_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """Train ONE full attn-simple-residual model (seed 1, 90k/10k split, 100 epochs)."""
    store = SampleStore.load(samples_dir)
    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    out_dir = models_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"seed{seed}.pt"
    json_path = out_dir / f"seed{seed}.json"

    if ckpt_path.exists() and not force:
        print(f"Checkpoint already exists at {ckpt_path} (use --force-train to retrain).", flush=True)
        return ckpt_path

    cfg = load_experiment("attn-stable", overrides)
    cfg["residual_loss"] = "huber"
    cfg["huber_delta"] = 1.0
    cfg["stat_context_mode"] = "full"
    cfg["output_act"] = "none"
    cfg["estimator"] = ESTIMATOR_NAME

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
    schema = _build_schema(tables, joins, predicates, labels)
    bitmaps = _load_verified_train_bitmaps(tables, predicates, store, datasets_dir)
    table_sizes = load_table_sizes()

    n_train = int(cfg["queries"] * 0.9)
    tr = slice(0, n_train)
    val = slice(TRAIN_SPLIT_SIZE, None) if cfg["queries"] >= 10_000 else slice(n_train, cfg["queries"])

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

    tr_tables, va_tables = tables[tr], tables[val]
    tr_stat_batch = estimate_simple_stat_batch(tr_tables, bitmaps[tr], table_sizes)
    va_stat_batch = estimate_simple_stat_batch(va_tables, bitmaps[val], table_sizes)

    # 5-dim statistical context standardized strictly on training split
    tr_ctx_raw = build_simple_stat_context(tr_stat_batch, tr_tables)
    va_ctx_raw = build_simple_stat_context(va_stat_batch, va_tables)
    stat_norm = fit_stat_context_normalizer(tr_ctx_raw, mode="full")
    tr_ctx = torch.from_numpy(stat_norm.transform(tr_ctx_raw))
    va_ctx = torch.from_numpy(stat_norm.transform(va_ctx_raw))

    cards = np.asarray(labels, dtype=np.float64)
    y_train_cards, y_val_cards = cards[tr], cards[val]
    tr_res_y = torch.from_numpy(compute_residual_target(y_train_cards, tr_stat_batch["log_cardinality"]))
    va_res_y = torch.from_numpy(compute_residual_target(y_val_cards, va_stat_batch["log_cardinality"]))
    va_log_base = va_stat_batch["log_cardinality"]

    train_tensors = (tr_s, tr_p, tr_j, tr_sm, tr_pm, tr_jm, tr_ctx, tr_res_y)
    val_tensors = (va_s, va_p, va_j, va_sm, va_pm, va_jm, va_ctx, va_res_y)

    def _val_qerr_fn(pred_res: np.ndarray, val_cards: np.ndarray, _sc: Any) -> np.ndarray:
        return residual_qerrors(pred_res, va_log_base, val_cards)

    print(
        f"\n=== Training {exp_name} (estimator={ESTIMATOR_NAME}, loss=huber, delta=1.0, ctx=5d) "
        f"| seed={seed} | device={dev} ===",
        flush=True,
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = build_simple_residual_model(schema.feats, stat_norm.dim, cfg).to(dev)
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
    val_gmean = round(float(geo_mean(val_q)), 5)

    torch.save(
        {
            "format_version": 2,
            "model_family": MODEL_FAMILY,
            "estimator": ESTIMATOR_NAME,
            "experiment": exp_name,
            "base_experiment": "attn-stable",
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": cfg,
            "feats": schema.feats,
            "params": n_params,
            "min_val": schema.min_val,
            "max_val": schema.max_val,
            "schema": schema_to_dict(schema),
            "stat_context_normalizer": stat_norm.to_dict(),
            "table_sizes": table_sizes,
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
        "model_family": MODEL_FAMILY,
        "estimator": ESTIMATOR_NAME,
        "seed": seed,
        "sample_seed": store.seed,
        "sample_fingerprint": store.fingerprint,
        "params": n_params,
        "train_seconds": round(train_sec, 2),
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "best_epoch": best_epoch,
        "val_geo_mean": val_gmean,
        "validation_overall": val_stats,
        "stat_context_normalizer": stat_norm.to_dict(),
        "table_sizes": table_sizes,
        "config": cfg,
        "val_geo_qerror": val_curve,
        "loss": losses,
        "git": git_metadata(),
    }
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  Done {exp_name} seed={seed} ({n_params:,} params, {train_sec:.2f}s, best_epoch={best_epoch}) | "
        f"val med={val_stats['median']:.3f} p95={val_stats['p95']:.2f} gmean={val_gmean:.4f}",
        flush=True,
    )
    return ckpt_path


def _load_archived_predictions(
    workload: str,
    model_ids: Sequence[str],
    seed: int = 1,
) -> dict[str, dict[str, tuple[int, float]]]:
    """Load archived per-query (actual, predicted) from `research_artifacts/predictions/{workload}.csv.gz`."""
    path = ARCHIVED_PREDICTIONS_DIR / f"{workload}.csv.gz"
    target_models = set(model_ids)
    out: dict[str, dict[str, tuple[int, float]]] = {m: {} for m in model_ids}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mid = row["model_id"]
            if mid not in target_models:
                continue
            if row["train_seed"] not in (str(seed), "deterministic"):
                continue
            out[mid][row["query_id"]] = (int(row["actual"]), float(row["predicted"]))
    return out


def _build_diagnostic_entry(
    rec: dict[str, Any],
    *,
    raw_log_j: float,
    raw_log_c_base: float,
    raw_pred_res: float,
    e4_pairwise_pred: float,
) -> dict[str, Any]:
    """Construct detailed walkthrough numbers for a single diagnostic query."""
    actual = int(rec["actual"])
    c_base = math.exp(min(raw_log_c_base, 40.0))
    mult = math.exp(raw_pred_res)
    pred_simple_res = float(rec["predictions"]["attn_simple_residual"])
    q_simple_stat = float(rec["qerrors"]["simple_stat"])
    q_simple_res = float(rec["qerrors"]["attn_simple_residual"])

    e3_pred = float(rec["predictions"]["E3_attn_stable"])
    e3_q = float(rec["qerrors"]["E3_attn_stable"])
    e11_pred = float(rec["predictions"]["E11_attn_residual"])
    e11_q = float(rec["qerrors"]["E11_attn_residual"])
    e11_log_base = max(math.log(max(e4_pairwise_pred, 1.0)), 0.0)
    e11_implied_res = math.log(max(e11_pred, 1.0)) - e11_log_base

    return {
        "query_id": rec["query_id"],
        "workload": rec["workload"],
        "raw_sql": rec["raw_sql"],
        "actual": actual,
        "num_joins": rec["num_joins"],
        "matching_samples": rec["matching_samples"],
        "empty_bitmap_tables": rec["empty_bitmap_tables"],
        "simple_unfiltered_estimate": round(math.exp(raw_log_j), 4),
        "simple_log_J": round(raw_log_j, 6),
        "simple_stat_estimate": round(c_base, 4),
        "simple_log_C_base": round(raw_log_c_base, 6),
        "simple_stat_qerror": round(q_simple_stat, 4),
        "attn_simple_residual_log_residual": round(raw_pred_res, 6),
        "attn_simple_residual_multiplier": round(mult, 6),
        "attn_simple_residual_prediction": round(pred_simple_res, 4),
        "attn_simple_residual_qerror": round(q_simple_res, 4),
        "E3_attn_stable_prediction": round(e3_pred, 4),
        "E3_attn_stable_qerror": round(e3_q, 4),
        "E11_pairwise_stat_estimate": round(e4_pairwise_pred, 4),
        "E11_implied_log_residual": round(e11_implied_res, 6),
        "E11_implied_multiplier": round(math.exp(e11_implied_res), 6),
        "E11_attn_residual_prediction": round(e11_pred, 4),
        "E11_attn_residual_qerror": round(e11_q, 4),
    }


def _plot_branch16(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    # Panel (a): Geo-mean and P95 across clean evaluation workloads
    ax = axes[0]
    models = [
        ("E3_attn_stable", "E3: Attn-Stable", "#fdae6b"),
        ("simple_stat", "Simple Stat Alone", "#9e9ac8"),
        ("attn_simple_residual", "Simple Residual Attn", "#2b8cbe"),
        ("E11_attn_residual", "E11: Pairwise Residual Attn", "#1b9e77"),
    ]
    ws = [
        ("synthetic", "original", "synthetic"),
        ("scale", "leakage_filtered", "scale (clean)"),
        ("job-light", "leakage_filtered", "job-light (clean)"),
        ("independent_dev", "original", "independent_dev"),
    ]
    x = np.arange(len(ws))
    wb = 0.19
    for idx, (m, lbl, col) in enumerate(models):
        ys = [summary["workloads"][w][mode]["overall"][m]["p95"] for w, mode, _ in ws]
        offset = (idx - (len(models) - 1) / 2.0) * wb
        ax.bar(x + offset, ys, wb, label=lbl, color=col)
    ax.set_yscale("log")
    ax.set_xticks(x, [lbl for _, _, lbl in ws])
    ax.set(
        ylabel="P95 Q-error (log scale, seed 1)",
        title="(a) P95 Q-error across evaluation workloads (seed 1)",
    )
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    # Panel (b): P95 Q-error by join count (0..4) on independent_dev
    ax = axes[1]
    bj = summary["workloads"]["independent_dev"]["original"]["by_joins"]
    ks = sorted(bj.keys(), key=int)
    xs = [int(k) for k in ks]
    for m, lbl, col, mk, ls in (
        ("E3_attn_stable", "E3: Attn-Stable", "#e67e22", "^", "-."),
        ("simple_stat", "Simple Stat Alone", "#756bb1", "D", ":"),
        ("attn_simple_residual", "Simple Residual Attn", "#2b8cbe", "o", "-"),
        ("E11_attn_residual", "E11: Pairwise Residual Attn", "#1b9e77", "*", "--"),
    ):
        ys = [bj[k][m]["p95"] for k in ks]
        ax.plot(xs, ys, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.5, color=col, label=lbl)
    ax.axvline(2.5, color="#444", linestyle=":", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xticks(xs, [str(k) for k in ks])
    ax.set(
        xlabel="Number of joins",
        ylabel="P95 Q-error (log scale, seed 1)",
        title="(b) independent_dev: P95 Q-error by join count (0–4 joins)",
    )
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig_16_simple_residual.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def evaluate_simple_residual(
    *,
    exp_name: str = EXPERIMENT_NAME,
    seed: int = 1,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate simple_stat and attn-simple-residual against archived E3 and E11 (seed 1)."""
    verify_frozen_workloads()
    store = SampleStore.load(samples_dir)
    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    ckpt_path = models_dir / exp_name / f"seed{seed}.pt"
    ckpt_json_path = models_dir / exp_name / f"seed{seed}.json"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {ckpt_path}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_sigs, val_sigs = load_train_val_signatures()
    archived_meta = json.loads(ARCHIVED_MODELS_META_PATH.read_text(encoding="utf-8"))
    simple_meta = json.loads(ckpt_json_path.read_text(encoding="utf-8")) if ckpt_json_path.exists() else {}

    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    run_dir = RESEARCH_RUNS_DIR / BRANCH_ID / f"seed{seed}"
    res_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    workload_summaries: dict[str, Any] = {}
    paired_comparisons: dict[str, Any] = {}
    all_pred_rows: list[list[Any]] = []
    diagnostics: dict[str, Any] = {}
    extrapolation_summary: dict[str, Any] = {}
    info_last: dict[str, Any] = {}

    for w in EVAL_WORKLOADS:
        queries = load_workload_queries(w)
        parsed = [parse_sql(q["raw_sql"]) for q in queries]
        canons = [canonicalize_parsed(pq) for pq in parsed]
        bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]

        pred_cards, pred_res, stat_batch, info = predict_simple_residual_ckpt(
            ckpt_path, parsed, bms, store, dev
        )
        info_last = info

        archived = _load_archived_predictions(
            w, ("E3_attn_stable", "E11_attn_residual", "E4_stat_pairwise"), seed=seed
        )
        e3_arr = np.empty(len(queries), dtype=np.float64)
        e11_arr = np.empty(len(queries), dtype=np.float64)
        e4_arr = np.empty(len(queries), dtype=np.float64)
        for i, q in enumerate(queries):
            qid = q["query_id"]
            actual = int(q["actual"])
            for mid, arr in (
                ("E3_attn_stable", e3_arr),
                ("E11_attn_residual", e11_arr),
                ("E4_stat_pairwise", e4_arr),
            ):
                arch_act, arch_pred = archived[mid][qid]
                if arch_act != actual:
                    raise RuntimeError(
                        f"Actual cardinality mismatch for {w}/{qid}/{mid}: {arch_act} != {actual}"
                    )
                arr[i] = arch_pred

        preds_map = {
            "E3_attn_stable": e3_arr,
            "E11_attn_residual": e11_arr,
            "simple_stat": stat_batch["cardinality"],
            "attn_simple_residual": pred_cards,
        }

        recs: list[dict[str, Any]] = []
        for i, (q, pq, cq, bm) in enumerate(zip(queries, parsed, canons, bms)):
            actual = int(q["actual"])
            in_tr = cq.signature in train_sigs
            in_va = cq.signature in val_sigs
            matching = {tbl: int(bm[t_idx].sum()) for t_idx, tbl in enumerate(pq.tables)}
            empty_tbls = [tbl for tbl, cnt in matching.items() if cnt == 0]
            any_empty = len(empty_tbls) > 0

            preds_i: dict[str, float] = {}
            qerrs_i: dict[str, float | None] = {}
            sqerrs_i: dict[str, float] = {}
            sles_i: dict[str, float] = {}
            dirs_i: dict[str, str] = {}
            for en in ESTIMATORS:
                pv = float(preds_map[en][i])
                preds_i[en] = round(pv, 4)
                qe, sqe = compute_qerror(pv, actual)
                qerrs_i[en] = round(float(qe), 4) if qe is not None else None
                sqerrs_i[en] = round(float(sqe), 4)
                sles_i[en] = round(signed_log_error(pv, actual), 6)
                dirs_i[en] = error_direction(pv, actual)

            rec = {
                "query_id": q["query_id"],
                "raw_sql": q["raw_sql"],
                "canonical_query": cq.canonical_sql,
                "canonical_hash": cq.query_hash,
                "workload": w,
                "train_seed": seed,
                "sample_seed": store.seed,
                "actual": actual,
                "predictions": preds_i,
                "qerrors": qerrs_i,
                "shifted_qerrors": sqerrs_i,
                "signed_log_errors": sles_i,
                "error_directions": dirs_i,
                "simple_log_J": round(float(stat_batch["log_unfiltered_join"][i]), 6),
                "simple_log_C_base": round(float(stat_batch["log_cardinality"][i]), 6),
                "simple_pred_residual": round(float(pred_res[i]), 6),
                "num_joins": pq.num_joins,
                "num_tables": len(pq.tables),
                "num_predicates": pq.num_predicates,
                "matching_samples": matching,
                "empty_bitmap_tables": empty_tbls,
                "any_empty_bitmap": any_empty,
                "in_train_90k": in_tr,
                "in_val_10k": in_va,
                "in_train_or_val": in_tr or in_va,
            }
            recs.append(rec)

            # Compact per-query compressed export rows for new estimators
            for en in ("simple_stat", "attn_simple_residual"):
                all_pred_rows.append([
                    w,
                    q["query_id"],
                    en,
                    "deterministic" if en == "simple_stat" else str(seed),
                    str(store.seed),
                    actual,
                    round(float(preds_map[en][i]), 4),
                    round(float(stat_batch["log_unfiltered_join"][i]), 6),
                    round(float(stat_batch["log_cardinality"][i]), 6),
                    "" if en == "simple_stat" else round(float(pred_res[i]), 6),
                    "" if qerrs_i[en] is None else qerrs_i[en],
                    sqerrs_i[en],
                    pq.num_joins,
                    int(any_empty),
                    int(in_tr or in_va),
                ])

            if w == "scale" and q["query_id"] == "scale_0054":
                diagnostics["scale_q54"] = _build_diagnostic_entry(
                    rec,
                    raw_log_j=float(stat_batch["log_unfiltered_join"][i]),
                    raw_log_c_base=float(stat_batch["log_cardinality"][i]),
                    raw_pred_res=float(pred_res[i]),
                    e4_pairwise_pred=float(e4_arr[i]),
                )
            if w == "job-light" and q["query_id"] == "job-light_0059":
                diagnostics["job_light_q59"] = _build_diagnostic_entry(
                    rec,
                    raw_log_j=float(stat_batch["log_unfiltered_join"][i]),
                    raw_log_c_base=float(stat_batch["log_cardinality"][i]),
                    raw_pred_res=float(pred_res[i]),
                    e4_pairwise_pred=float(e4_arr[i]),
                )

        # Save local full JSONL (git-ignored)
        with open(run_dir / f"{w}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

        clean_recs = [r for r in recs if not r["in_train_or_val"]]
        workload_summaries[w] = {
            "total_queries": len(recs),
            "overlap_train_or_val": len(recs) - len(clean_recs),
            "clean_queries": len(clean_recs),
            "original": summarize_per_query_records(recs, ESTIMATORS),
            "leakage_filtered": summarize_per_query_records(clean_recs, ESTIMATORS),
        }

        extrapolation_summary[w] = {
            en: {
                "max_pred": round(float(preds_map[en].max()), 2),
                "num_preds_above_train_max": int(np.sum(preds_map[en] > TRAIN_MAX_CARDINALITY)),
            }
            for en in ESTIMATORS
        }

        if w != "independent_dev_zero":
            clean_pos = [r for r in clean_recs if r["actual"] >= 1]
            paired_comparisons[w] = {}
            for a, b in (
                ("attn_simple_residual", "E3_attn_stable"),
                ("attn_simple_residual", "E11_attn_residual"),
                ("attn_simple_residual", "simple_stat"),
            ):
                qa = [float(r["qerrors"][a]) for r in clean_pos]
                qb = [float(r["qerrors"][b]) for r in clean_pos]
                paired_comparisons[w][f"{a}__vs__{b}"] = paired_bootstrap_comparison(
                    qa, qb, n_bootstrap=10_000, n_permutations=10_000, seed=42
                )

    # Save compressed per-query predictions CSV
    pred_gz_path = res_dir / "predictions.csv.gz"
    with gzip.open(pred_gz_path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "workload",
            "query_id",
            "model_id",
            "train_seed",
            "sample_seed",
            "actual",
            "predicted",
            "log_J",
            "log_C_base",
            "pred_residual",
            "qerror",
            "shifted_qerror",
            "num_joins",
            "any_empty_bitmap",
            "in_train_or_val",
        ])
        writer.writerows(all_pred_rows)

    models_info = {
        "E3_attn_stable": {
            "label": "E3: Attention Stable",
            "params": int(archived_meta["E3_attn_stable"]["params"]),
            "train_seconds_seed1": float(archived_meta["E3_attn_stable"]["seeds"]["1"]["train_seconds"]),
            "best_epoch_seed1": int(archived_meta["E3_attn_stable"]["seeds"]["1"]["best_epoch"]),
            "source": "research_artifacts/predictions (seed 1)",
        },
        "E11_attn_residual": {
            "label": "E11: Pairwise Residual Attention",
            "params": int(archived_meta["E11_attn_residual"]["params"]),
            "train_seconds_seed1": float(archived_meta["E11_attn_residual"]["seeds"]["1"]["train_seconds"]),
            "best_epoch_seed1": int(archived_meta["E11_attn_residual"]["seeds"]["1"]["best_epoch"]),
            "source": "research_artifacts/predictions (seed 1)",
        },
        "simple_stat": {
            "label": "Simplified Statistical Estimator",
            "params": 0,
            "train_seconds_seed1": 0.0,
            "best_epoch_seed1": None,
            "source": "lca.research.simple_residual",
        },
        "attn_simple_residual": {
            "label": "Simple Residual Attention",
            "experiment": exp_name,
            "params": int(simple_meta.get("params", info_last.get("params", 0))),
            "train_seconds_seed1": float(simple_meta.get("train_seconds", info_last.get("train_seconds", 0.0))),
            "best_epoch_seed1": int(simple_meta.get("best_epoch", info_last.get("best_epoch", -1))),
            "val_geo_mean": simple_meta.get("val_geo_mean"),
            "validation_overall": simple_meta.get("validation_overall"),
            "stat_context_normalizer": simple_meta.get("stat_context_normalizer"),
            "gpu": simple_meta.get("gpu"),
            "source": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        },
    }

    summary = {
        "branch_id": BRANCH_ID,
        "experiment": exp_name,
        "train_seed": seed,
        "sample_seed": store.seed,
        "sample_fingerprint": store.fingerprint,
        "train_max_cardinality": TRAIN_MAX_CARDINALITY,
        "models": models_info,
        "workloads": workload_summaries,
        "extrapolation_above_train_max": extrapolation_summary,
        "paired_comparisons_clean": paired_comparisons,
        "diagnostics": diagnostics,
        "git": git_metadata(),
    }

    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact summary CSV
    csv_rows: list[list[Any]] = [[
        "workload", "mode", "subset", "estimator", "n",
        "median", "geo_mean", "p95", "p99", "max", "params", "train_seconds",
    ]]
    for w in EVAL_WORKLOADS:
        modes = ("original", "leakage_filtered") if w in ("scale", "job-light") else ("original",)
        for mode in modes:
            rep = workload_summaries[w][mode]
            if w == "independent_dev_zero":
                z = rep["zero_cardinality"]["shifted_qerror"]
                for en in ESTIMATORS:
                    m = z[en]
                    csv_rows.append([
                        w, mode, "zero_shifted", en, m["n"],
                        m["median"], m["geo_mean"], m["p95"], m["p99"], m["max"],
                        models_info[en]["params"], models_info[en]["train_seconds_seed1"],
                    ])
                continue
            for en in ESTIMATORS:
                m = rep["overall"][en]
                csv_rows.append([
                    w, mode, "overall", en, m["n"],
                    m["median"], m["geo_mean"], m["p95"], m["p99"], m["max"],
                    models_info[en]["params"], models_info[en]["train_seconds_seed1"],
                ])
            for jk, jd in rep["by_joins"].items():
                for en in ESTIMATORS:
                    m = jd[en]
                    csv_rows.append([
                        w, mode, f"joins_{jk}", en, m["n"],
                        m["median"], m["geo_mean"], m["p95"], m["p99"], m["max"],
                        models_info[en]["params"], models_info[en]["train_seconds_seed1"],
                    ])
            for rk in ("within_train_max", "beyond_train_max"):
                for en in ESTIMATORS:
                    m = rep["by_train_range"][rk][en]
                    if m["n"] > 0:
                        csv_rows.append([
                            w, mode, rk, en, m["n"],
                            m["median"], m["geo_mean"], m["p95"], m["p99"], m["max"],
                            models_info[en]["params"], models_info[en]["train_seconds_seed1"],
                        ])
            for bk in ("empty_bitmap", "non_empty_bitmap"):
                for en in ESTIMATORS:
                    m = rep["by_bitmap"][bk][en]
                    if m["n"] > 0:
                        csv_rows.append([
                            w, mode, bk, en, m["n"],
                            m["median"], m["geo_mean"], m["p95"], m["p99"], m["max"],
                            models_info[en]["params"], models_info[en]["train_seconds_seed1"],
                        ])

    with open(res_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)

    _plot_branch16(summary, res_dir / "figures")

    print("\n=== Branch 16 Simple Residual Attention Summary (Seed 1) ===", flush=True)
    for w in EVAL_WORKLOADS:
        modes = ("original", "leakage_filtered") if w in ("scale", "job-light") else ("original",)
        for mode in modes:
            print(f"\n[{w} | {mode}]", flush=True)
            rep = workload_summaries[w][mode]
            tbl = rep["zero_cardinality"]["shifted_qerror"] if w == "independent_dev_zero" else rep["overall"]
            for en in ESTIMATORS:
                m = tbl[en]
                print(
                    f"  {en:22s} | med={m['median']:6.2f} | geo={m['geo_mean']:6.2f} | "
                    f"p95={m['p95']:8.2f} | p99={m['p99']:9.2f} | max={m['max']:10.2f}",
                    flush=True,
                )

    print("\n=== Diagnostic Queries ===", flush=True)
    for dk, dv in diagnostics.items():
        print(
            f"  {dk}: actual={dv['actual']:,} | simple_stat={dv['simple_stat_estimate']:,.2f} (q={dv['simple_stat_qerror']:.2f}) | "
            f"res={dv['attn_simple_residual_log_residual']:+.4f} (x{dv['attn_simple_residual_multiplier']:.3f}) | "
            f"pred={dv['attn_simple_residual_prediction']:,.0f} (q={dv['attn_simple_residual_qerror']:.2f}) | "
            f"E3={dv['E3_attn_stable_prediction']:,.0f} (q={dv['E3_attn_stable_qerror']:.2f}) | "
            f"E11={dv['E11_attn_residual_prediction']:,.0f} (q={dv['E11_attn_residual_qerror']:.2f})",
            flush=True,
        )

    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--force-train", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.eval_only:
        train_simple_residual(seed=args.seed, force=args.force_train)
    evaluate_simple_residual(seed=args.seed)


if __name__ == "__main__":
    main()
