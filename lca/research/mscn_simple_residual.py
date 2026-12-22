"""Branch 17: Learned residual correction with plain MSCN (no attention).

Reuses the simplified statistical estimator, 5-dim statistical context, log-residual
target, Huber loss (delta=1.0), and training recipe of Branch 16, replacing only
`ResidualAttentionMSCN` with `ResidualMSCN` (`hid=256` and capacity-matched `hid=368`).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from lca.config import ROOT, load_experiment
from lca.data import Schema, _build_schema, _encode, _pad, _read_csv
from lca.db import DEFAULT_DATASETS_DIR, DEFAULT_SAMPLES_DIR
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed
from lca.db.dataset import SampleFingerprintMismatchError, schema_from_dict, schema_to_dict
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.evaluate import geo_mean, stats
from lca.research import (
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    TRAIN_MAX_CARDINALITY,
    TRAIN_SPLIT_SIZE,
)
from lca.research.branch16_simple_residual import _load_verified_train_bitmaps
from lca.research.residual import (
    ResidualAttentionMSCN,
    ResidualMSCN,
    StatContextNormalizer,
    compute_residual_loss,
    compute_residual_target,
    fit_stat_context_normalizer,
    invert_residual_prediction,
    residual_qerrors,
)
from lca.research.runner import git_metadata, predict_tensors, train_model_fast
from lca.research.simple_residual import (
    ESTIMATOR_NAME,
    MODEL_FAMILY as ATTN_MODEL_FAMILY,
    build_simple_stat_context,
    estimate_simple_stat_batch,
    load_table_sizes,
)
from lca.research.workloads import load_workload_queries, verify_frozen_workloads

BRANCH_ID = "17-mscn-simple-correction"
MODEL_FAMILY = "simple_residual_mscn"

EVAL_WORKLOADS: tuple[str, ...] = ("synthetic", "scale", "job-light")
DEFAULT_SEEDS: tuple[int, ...] = (1, 2, 3)

BRANCH16_PREDICTIONS_PATH = (
    RESEARCH_RESULTS_DIR / "16-simple-residual-attention" / "predictions.csv.gz"
)
RESULTS_DIR = RESEARCH_RESULTS_DIR / BRANCH_ID

MODEL_SPECS: dict[str, dict[str, int]] = {
    "mscn-simple-residual": {"hid": 256, "expected_params": 667_105},
    "mscn-matched-simple-residual": {"hid": 368, "expected_params": 1_205_713},
}


def build_mscn_config(hid: int, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Load `mscn-stable` config and apply Branch 16's exact residual keys."""
    cfg = load_experiment("mscn-stable", (f"hid={hid}", *overrides))
    cfg["residual_loss"] = "huber"
    cfg["huber_delta"] = 1.0
    cfg["stat_context_mode"] = "full"
    cfg["output_act"] = "none"
    cfg["estimator"] = ESTIMATOR_NAME
    return cfg


def build_mscn_simple_residual_model(
    feats: tuple[int, int, int],
    stat_feats: int,
    cfg: dict[str, Any],
) -> ResidualMSCN:
    """Instantiate ResidualMSCN with the same signature convention as Branch 16."""
    return ResidualMSCN(*feats, stat_feats=stat_feats, **cfg)


def prepare_train_data(
    *,
    queries: int = 100_000,
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
) -> dict[str, Any]:
    """Load training/validation tensors and 5-dim statistical context identically to Branch 16."""
    store = SampleStore.load(samples_dir)
    tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
    schema = _build_schema(tables, joins, predicates, labels)
    bitmaps = _load_verified_train_bitmaps(tables, predicates, store, datasets_dir)
    table_sizes = load_table_sizes()

    n_train = int(queries * 0.9)
    tr = slice(0, n_train)
    val = slice(TRAIN_SPLIT_SIZE, None) if queries >= 10_000 else slice(n_train, queries)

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

    return {
        "store": store,
        "schema": schema,
        "table_sizes": table_sizes,
        "stat_norm": stat_norm,
        "train_tensors": (tr_s, tr_p, tr_j, tr_sm, tr_pm, tr_jm, tr_ctx, tr_res_y),
        "val_tensors": (va_s, va_p, va_j, va_sm, va_pm, va_jm, va_ctx, va_res_y),
        "y_val_cards": y_val_cards,
        "va_log_base": va_log_base,
    }


def train_mscn_simple_residual(
    model_name: str,
    seed: int,
    *,
    overrides: Sequence[str] = (),
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    models_dir: Path | None = None,
    prepared: dict[str, Any] | None = None,
) -> Path:
    """Train one ResidualMSCN model for the given model specification and seed."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model {model_name!r}; expected one of {tuple(MODEL_SPECS)}.")
    spec = MODEL_SPECS[model_name]
    cfg = build_mscn_config(spec["hid"], overrides)

    if prepared is None:
        prepared = prepare_train_data(
            queries=int(cfg["queries"]),
            datasets_dir=datasets_dir,
            samples_dir=samples_dir,
        )

    store: SampleStore = prepared["store"]
    schema: Schema = prepared["schema"]
    table_sizes: dict[str, int] = prepared["table_sizes"]
    stat_norm: StatContextNormalizer = prepared["stat_norm"]
    train_tensors = prepared["train_tensors"]
    val_tensors = prepared["val_tensors"]
    y_val_cards: np.ndarray = prepared["y_val_cards"]
    va_log_base: np.ndarray = prepared["va_log_base"]

    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    out_dir = models_dir / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"seed{seed}.pt"
    json_path = out_dir / f"seed{seed}.json"

    if ckpt_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoint: {ckpt_path}"
        )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        raise RuntimeError("CUDA is not available; refusing to train on CPU.")

    def _val_qerr_fn(pred_res: np.ndarray, val_cards: np.ndarray, _sc: Any) -> np.ndarray:
        return residual_qerrors(pred_res, va_log_base, val_cards)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = build_mscn_simple_residual_model(schema.feats, stat_norm.dim, cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != spec["expected_params"]:
        raise ValueError(
            f"Parameter count mismatch for {model_name} (hid={spec['hid']}): "
            f"got {n_params:,}, expected {spec['expected_params']:,}."
        )

    print(
        f"\n=== Training {model_name} (hid={spec['hid']}, params={n_params:,}, "
        f"estimator={ESTIMATOR_NAME}, loss=huber, delta=1.0, ctx=5d) "
        f"| seed={seed} | device={dev} ===",
        flush=True,
    )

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
            "experiment": model_name,
            "base_experiment": "mscn-stable",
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
            "val_geo_mean": val_gmean,
            "train_seconds": round(train_sec, 2),
            "git": git_metadata(),
        },
        ckpt_path,
    )
    meta = {
        "experiment": model_name,
        "model_family": MODEL_FAMILY,
        "estimator": ESTIMATOR_NAME,
        "seed": seed,
        "sample_seed": store.seed,
        "sample_fingerprint": store.fingerprint,
        "params": n_params,
        "train_seconds": round(train_sec, 2),
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(0),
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
        f"  Done {model_name} seed={seed} ({n_params:,} params, {train_sec:.2f}s, best_epoch={best_epoch}) | "
        f"val med={val_stats['median']:.3f} p95={val_stats['p95']:.2f} gmean={val_gmean:.5f}",
        flush=True,
    )
    return ckpt_path


def load_residual_checkpoint(
    ckpt_path: Path,
    sample_store: SampleStore,
    device: torch.device,
    *,
    model_cls: type[nn.Module] | None = None,
) -> tuple[nn.Module, Schema, StatContextNormalizer, dict[str, int], dict[str, Any]]:
    """Load a fingerprint-verified simple-residual checkpoint (MSCN or Attention)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("sample_fingerprint") != sample_store.fingerprint:
        raise SampleFingerprintMismatchError(f"Sample fingerprint mismatch for {ckpt_path}.")

    family = ckpt.get("model_family")
    if model_cls is None:
        if family == MODEL_FAMILY:
            model_cls = ResidualMSCN
        elif family == ATTN_MODEL_FAMILY:
            model_cls = ResidualAttentionMSCN
        else:
            raise ValueError(f"Unsupported model_family={family!r} in {ckpt_path}.")

    schema = schema_from_dict(ckpt["schema"])
    stat_norm = StatContextNormalizer.from_dict(ckpt["stat_context_normalizer"])
    table_sizes = {str(k): int(v) for k, v in ckpt["table_sizes"].items()}
    model = model_cls(*schema.feats, stat_feats=stat_norm.dim, **ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, schema, stat_norm, table_sizes, meta


def load_eval_workloads(
    workloads: Sequence[str] = EVAL_WORKLOADS,
    *,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
) -> tuple[SampleStore, dict[str, dict[str, Any]]]:
    """Load frozen workloads and generate sample bitmaps identically to Branch 16."""
    verify_frozen_workloads()
    store = SampleStore.load(samples_dir)
    data: dict[str, dict[str, Any]] = {}
    for w in workloads:
        queries = load_workload_queries(w)
        parsed = [parse_sql(q["raw_sql"]) for q in queries]
        bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]
        data[w] = {"queries": queries, "parsed": parsed, "bitmaps": bms}
    return store, data


def load_branch16_overlaps(
    branch16_path: Path = BRANCH16_PREDICTIONS_PATH,
) -> dict[str, int]:
    """Read `in_train_or_val` overlap flags keyed by `query_id` from Branch 16 predictions."""
    overlaps: dict[str, int] = {}
    with gzip.open(branch16_path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            qid = row["query_id"]
            flag = int(row["in_train_or_val"])
            if qid in overlaps and overlaps[qid] != flag:
                raise ValueError(
                    f"Inconsistent in_train_or_val for {qid} in {branch16_path}: {overlaps[qid]} vs {flag}"
                )
            overlaps[qid] = flag
    return overlaps


def evaluate_checkpoint(
    ckpt_path: Path,
    workload_data: dict[str, dict[str, Any]],
    store: SampleStore,
    dev: torch.device,
    overlaps: dict[str, int],
    *,
    model_name: str,
    train_seed: int,
    model_cls: type[nn.Module] | None = None,
    batch_size: int = 512,
) -> tuple[list[list[Any]], dict[str, Any]]:
    """Evaluate one checkpoint across workloads and return prediction rows + checkpoint metadata."""
    model, schema, stat_norm, table_sizes, meta = load_residual_checkpoint(
        ckpt_path, store, dev, model_cls=model_cls
    )
    rows: list[list[Any]] = []
    for w, wd in workload_data.items():
        queries = wd["queries"]
        parsed = wd["parsed"]
        bms = wd["bitmaps"]
        tables_list = [pq.tables for pq in parsed]

        stat_batch = estimate_simple_stat_batch(tables_list, bms, table_sizes)
        ctx_raw = build_simple_stat_context(stat_batch, tables_list)
        ctx = torch.from_numpy(stat_norm.transform(ctx_raw))
        base6 = encode_parsed_queries(parsed, bms, schema)
        pred_res = predict_tensors(model, (*base6, ctx), batch_size, dev)
        pred_cards = invert_residual_prediction(pred_res, stat_batch["log_cardinality"])

        for i, q in enumerate(queries):
            qid = q["query_id"]
            if qid not in overlaps:
                raise KeyError(f"Missing overlap flag for query_id={qid!r} in Branch 16 predictions.")
            rows.append([
                w,
                qid,
                model_name,
                train_seed,
                int(q["actual"]),
                round(float(pred_cards[i]), 4),
                int(overlaps[qid]),
            ])
    return rows, meta


def verify_eval_on_branch16(
    *,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    models_dir: Path | None = None,
    branch16_path: Path = BRANCH16_PREDICTIONS_PATH,
) -> None:
    """Step 3 check: run new evaluation on attn-simple-residual/seed1.pt and verify exact match."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store, workload_data = load_eval_workloads(EVAL_WORKLOADS, samples_dir=samples_dir)
    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    ckpt_path = models_dir / "attn-simple-residual" / "seed1.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Branch 16 checkpoint not found: {ckpt_path}")

    overlaps = load_branch16_overlaps(branch16_path)
    rows, _ = evaluate_checkpoint(
        ckpt_path,
        workload_data,
        store,
        dev,
        overlaps,
        model_name="attn_simple_residual",
        train_seed=1,
        model_cls=ResidualAttentionMSCN,
    )

    ref: dict[tuple[str, str], tuple[int, float, int]] = {}
    with gzip.open(branch16_path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["model_id"] == "attn_simple_residual" and r["workload"] in EVAL_WORKLOADS:
                ref[(r["workload"], r["query_id"])] = (
                    int(r["actual"]),
                    float(r["predicted"]),
                    int(r["in_train_or_val"]),
                )

    if len(rows) != len(ref):
        raise RuntimeError(f"Row count mismatch: evaluated {len(rows)} vs reference {len(ref)}.")

    mismatches = 0
    max_abs_diff = 0.0
    for w, qid, _m, _s, actual, pred, ov in rows:
        ref_act, ref_pred, ref_ov = ref[(w, qid)]
        diff = abs(float(pred) - ref_pred)
        if diff > max_abs_diff:
            max_abs_diff = diff
        if actual != ref_act or ov != ref_ov or pred != ref_pred:
            mismatches += 1
            if mismatches <= 5:
                print(
                    f"  MISMATCH {w}/{qid}: got (actual={actual}, pred={pred}, ov={ov}) "
                    f"vs ref ({ref_act}, {ref_pred}, {ref_ov})",
                    flush=True,
                )

    expected_p95 = {"synthetic": 6.34, "scale": 109.56, "job-light": 145.77}
    print("=== Step 3 Verification on attn-simple-residual/seed1.pt ===", flush=True)
    print(f"  Compared {len(rows)} predictions: mismatches={mismatches}, max_abs_diff={max_abs_diff}", flush=True)
    p95_mismatch = False
    for w in EVAL_WORKLOADS:
        clean = [r for r in rows if r[0] == w and r[6] == 0]
        actuals = np.array([r[4] for r in clean], dtype=np.float64)
        preds = np.array([r[5] for r in clean], dtype=np.float64)
        qs = np.maximum(preds / actuals, actuals / preds)
        p95 = float(np.percentile(qs, 95))
        p95_r = round(p95, 2)
        ok = p95_r == expected_p95[w]
        if not ok:
            p95_mismatch = True
        print(
            f"  {w:10s}: n_clean={len(clean):4d}  P95={p95:.4f} (rounded={p95_r:.2f}, expected={expected_p95[w]:.2f})  ok={ok}",
            flush=True,
        )

    if mismatches > 0 or p95_mismatch:
        raise RuntimeError(
            f"Verification FAILED (mismatches={mismatches}, p95_mismatch={p95_mismatch})."
        )
    print("  VERIFICATION PASSED: exact prediction match and exact expected P95.", flush=True)


def evaluate_and_save_all(
    *,
    models: Sequence[str] = tuple(MODEL_SPECS),
    seeds: Sequence[int] = DEFAULT_SEEDS,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    models_dir: Path | None = None,
    out_dir: Path = RESULTS_DIR,
    branch16_path: Path = BRANCH16_PREDICTIONS_PATH,
) -> tuple[Path, Path]:
    """Step 5: Evaluate trained MSCN checkpoints and save predictions.csv.gz and meta.json."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store, workload_data = load_eval_workloads(EVAL_WORKLOADS, samples_dir=samples_dir)
    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    overlaps = load_branch16_overlaps(branch16_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.csv.gz"
    meta_path = out_dir / "meta.json"
    if pred_path.exists() or meta_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing results in {out_dir}."
        )

    all_rows: list[list[Any]] = []
    models_meta: dict[str, Any] = {}
    runs_meta: list[dict[str, Any]] = []

    for model_name in models:
        spec = MODEL_SPECS[model_name]
        models_meta[model_name] = {
            "hid": spec["hid"],
            "params": spec["expected_params"],
            "seeds": {},
        }
        for seed in seeds:
            ckpt_path = models_dir / model_name / f"seed{seed}.pt"
            ckpt_json_path = models_dir / model_name / f"seed{seed}.json"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Trained checkpoint not found: {ckpt_path}")

            rows, ckpt_meta = evaluate_checkpoint(
                ckpt_path,
                workload_data,
                store,
                dev,
                overlaps,
                model_name=model_name,
                train_seed=seed,
                model_cls=ResidualMSCN,
            )
            all_rows.extend(rows)

            json_meta = (
                json.loads(ckpt_json_path.read_text(encoding="utf-8"))
                if ckpt_json_path.exists()
                else {}
            )
            n_params = int(json_meta.get("params", ckpt_meta["params"]))
            if n_params != spec["expected_params"]:
                raise ValueError(
                    f"Checkpoint {ckpt_path} has {n_params} params, expected {spec['expected_params']}."
                )
            run_entry = {
                "model": model_name,
                "train_seed": int(seed),
                "hid": spec["hid"],
                "params": n_params,
                "best_epoch": int(json_meta.get("best_epoch", ckpt_meta["best_epoch"])),
                "val_geo_mean": float(json_meta.get("val_geo_mean", ckpt_meta["val_geo_mean"])),
                "train_seconds": float(json_meta.get("train_seconds", ckpt_meta["train_seconds"])),
            }
            models_meta[model_name]["seeds"][str(seed)] = {
                "params": run_entry["params"],
                "best_epoch": run_entry["best_epoch"],
                "val_geo_mean": run_entry["val_geo_mean"],
                "train_seconds": run_entry["train_seconds"],
            }
            runs_meta.append(run_entry)

    expected_rows = len(models) * len(seeds) * sum(len(workload_data[w]["queries"]) for w in EVAL_WORKLOADS)
    if len(all_rows) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} prediction rows, got {len(all_rows)}.")

    with gzip.open(pred_path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["workload", "query_id", "model", "train_seed", "actual", "predicted", "overlap"])
        writer.writerows(all_rows)

    meta_payload = {
        "branch_id": BRANCH_ID,
        "estimator": ESTIMATOR_NAME,
        "model_family": MODEL_FAMILY,
        "sample_seed": store.seed,
        "sample_fingerprint": store.fingerprint,
        "workloads": list(EVAL_WORKLOADS),
        "num_rows": len(all_rows),
        "models": models_meta,
        "runs": runs_meta,
        "git": git_metadata(),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    print(f"Saved {len(all_rows):,} rows to {pred_path}", flush=True)
    print(f"Saved metadata to {meta_path}", flush=True)
    return pred_path, meta_path


def _qerror_summary(actuals: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    qs = np.maximum(preds / actuals, actuals / preds)
    p50, p90, p95, p99 = np.percentile(qs, [50, 90, 95, 99])
    return {
        "mean": float(qs.mean()),
        "median": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(qs.max()),
    }


def print_summary_tables(
    *,
    pred_path: Path = RESULTS_DIR / "predictions.csv.gz",
    models: Sequence[str] = tuple(MODEL_SPECS),
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> None:
    """Step 6: Print the three requested evaluation tables (overlaps excluded, no pooling)."""
    rows: list[dict[str, Any]] = []
    with gzip.open(pred_path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "workload": r["workload"],
                "query_id": r["query_id"],
                "model": r["model"],
                "train_seed": int(r["train_seed"]),
                "actual": int(r["actual"]),
                "predicted": float(r["predicted"]),
                "overlap": int(r["overlap"]),
            })

    scale_joins: dict[str, int] = {}
    for q in load_workload_queries("scale"):
        scale_joins[q["query_id"]] = parse_sql(q["raw_sql"]).num_joins

    clean = [r for r in rows if r["overlap"] == 0]

    print("\n=== TABLE 1: Q-error summary per model and workload (overlaps excluded) ===")
    metrics = ("mean", "median", "p90", "p95", "p99", "max")
    for model_name in models:
        print(f"\nModel: {model_name} (params={MODEL_SPECS[model_name]['expected_params']:,})")
        header = f"{'Workload':10s} {'Seed':6s} {'Mean':>10s} {'Median':>8s} {'P90':>8s} {'P95':>10s} {'P99':>10s} {'Max':>12s}"
        print(header)
        print("-" * len(header))
        for w in EVAL_WORKLOADS:
            seed_stats: list[dict[str, float]] = []
            for s in seeds:
                sub = [r for r in clean if r["model"] == model_name and r["workload"] == w and r["train_seed"] == s]
                a = np.array([r["actual"] for r in sub], dtype=np.float64)
                p = np.array([r["predicted"] for r in sub], dtype=np.float64)
                st = _qerror_summary(a, p)
                seed_stats.append(st)
                print(
                    f"{w:10s} {str(s):6s} "
                    f"{st['mean']:10.2f} {st['median']:8.2f} {st['p90']:8.2f} "
                    f"{st['p95']:10.2f} {st['p99']:10.2f} {st['max']:12.2f}"
                )
            avg = {k: float(np.mean([st[k] for st in seed_stats])) for k in metrics}
            print(
                f"{w:10s} {'Mean':6s} "
                f"{avg['mean']:10.2f} {avg['median']:8.2f} {avg['p90']:8.2f} "
                f"{avg['p95']:10.2f} {avg['p99']:10.2f} {avg['max']:12.2f}"
            )

    print("\n=== TABLE 2: P95 on scale by number of joins (0 to 4, overlaps excluded) ===")
    header2 = f"{'Model':30s} {'Joins':>5s} {'n':>4s} {'Seed 1':>10s} {'Seed 2':>10s} {'Seed 3':>10s} {'Mean':>10s}"
    print(header2)
    print("-" * len(header2))
    for model_name in models:
        for j in range(5):
            vals = []
            n_q = 0
            for s in seeds:
                sub = [
                    r for r in clean
                    if r["model"] == model_name
                    and r["workload"] == "scale"
                    and r["train_seed"] == s
                    and scale_joins[r["query_id"]] == j
                ]
                n_q = len(sub)
                a = np.array([r["actual"] for r in sub], dtype=np.float64)
                p = np.array([r["predicted"] for r in sub], dtype=np.float64)
                qs = np.maximum(p / a, a / p)
                vals.append(float(np.percentile(qs, 95)))
            print(
                f"{model_name:30s} {j:5d} {n_q:4d} "
                f"{vals[0]:10.2f} {vals[1]:10.2f} {vals[2]:10.2f} {float(np.mean(vals)):10.2f}"
            )

    print(f"\n=== TABLE 3: Queries with actual > {TRAIN_MAX_CARDINALITY} predicted > {TRAIN_MAX_CARDINALITY} ===")
    header3 = f"{'Model':30s} {'Workload':10s} {'Total':>5s} {'Seed 1':>8s} {'Seed 2':>8s} {'Seed 3':>8s} {'Mean':>8s}"
    print(header3)
    print("-" * len(header3))
    for model_name in models:
        for w in ("scale", "job-light"):
            counts = []
            total = 0
            for s in seeds:
                sub = [
                    r for r in clean
                    if r["model"] == model_name
                    and r["workload"] == w
                    and r["train_seed"] == s
                    and r["actual"] > TRAIN_MAX_CARDINALITY
                ]
                total = len(sub)
                hits = sum(1 for r in sub if r["predicted"] > TRAIN_MAX_CARDINALITY)
                counts.append(hits)
            print(
                f"{model_name:30s} {w:10s} {total:5d} "
                f"{counts[0]:8d} {counts[1]:8d} {counts[2]:8d} {float(np.mean(counts)):8.2f}"
            )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-eval", action="store_true", help="Run Step 3 verification on Branch 16 checkpoint.")
    ap.add_argument("--train", action="store_true", help="Train both MSCN models on seeds 1, 2, 3.")
    ap.add_argument("--eval", action="store_true", help="Evaluate trained MSCN checkpoints and save outputs.")
    ap.add_argument("--tables", action="store_true", help="Print Step 6 summary tables from saved predictions.")
    ap.add_argument("--models", nargs="+", default=list(MODEL_SPECS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    args = ap.parse_args(argv)

    if args.verify_eval:
        verify_eval_on_branch16()

    if args.train:
        prepared = prepare_train_data()
        for model_name in args.models:
            for seed in args.seeds:
                train_mscn_simple_residual(model_name, seed, prepared=prepared)

    if args.eval:
        evaluate_and_save_all(models=args.models, seeds=args.seeds)

    if args.tables:
        print_summary_tables(models=args.models, seeds=args.seeds)


if __name__ == "__main__":
    main()
