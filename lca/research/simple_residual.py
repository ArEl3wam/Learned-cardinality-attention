"""Simplified log-space statistical estimator and residual attention wrapper (Branch 16).

Uses ONLY:
  - Base table cardinalities from `data/column_min_max_vals.csv`
  - Original fixed 1,000-row sample bitmaps
  - Query table identities and number of joins

Mathematical formulation (single consistent log-space path, uniform Jeffreys smoothing):
    s_i        = (matched_rows + 0.5) / (sample_size + 1)
    log_J      = sum(log(N_i)) - (len(tables) - 1) * log(N_title)
    log_C_base = max(log_J + sum(log(s_i)), 0.0)

Excludes pairwise join statistics, training-label join extraction, adaptive sampling,
rule-based estimator switching, and conditional empty-bitmap fallback.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from lca.config import ROOT
from lca.data import Schema
from lca.db import ALIAS_TO_TABLE, TABLE_TO_ALIAS
from lca.db.bitmaps import encode_parsed_queries
from lca.db.dataset import SampleFingerprintMismatchError, schema_from_dict
from lca.db.samples import SampleStore
from lca.research import TRAIN_MAX_CARDINALITY
from lca.research.residual import (
    ResidualAttentionMSCN,
    StatContextNormalizer,
    invert_residual_prediction,
)
from lca.research.runner import predict_tensors

MODEL_FAMILY = "simple_residual_attention"
ESTIMATOR_NAME = "simple_independence_jeffreys"


def canonical_table_name(name: str) -> str:
    """Normalize 'title t', 'title', or 't' to base table name 'title'."""
    s = name.strip().lower()
    if " " in s:
        s = s.split(" ", 1)[0]
    if s in TABLE_TO_ALIAS:
        return s
    if s in ALIAS_TO_TABLE:
        return ALIAS_TO_TABLE[s]
    raise KeyError(f"Unknown IMDb table identifier: {name!r}")


def load_table_sizes(col_mm_path: Path = ROOT / "data" / "column_min_max_vals.csv") -> dict[str, int]:
    """Load base table cardinalities exclusively from `data/column_min_max_vals.csv`."""
    table_sizes: dict[str, int] = {}
    with open(col_mm_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            alias = row["name"].split(".", 1)[0]
            tbl = ALIAS_TO_TABLE[alias]
            card = int(row["cardinality"])
            if tbl in table_sizes and table_sizes[tbl] != card:
                raise ValueError(f"Inconsistent cardinality for {tbl}: {table_sizes[tbl]} vs {card}")
            table_sizes[tbl] = card
    return table_sizes


def statistical_estimate_components(
    tables: Sequence[str],
    bitmaps: Sequence[np.ndarray],
    table_sizes: dict[str, int],
) -> tuple[float, float, float, int]:
    """Compute (log_C_base, log_J, log_sel_sum, num_empty) in a single log-space path."""
    if len(tables) == 0 or len(tables) != len(bitmaps):
        raise ValueError("tables and bitmaps must be non-empty and have equal length.")
    log_j = 0.0
    log_sel = 0.0
    num_empty = 0
    for table, bitmap in zip(tables, bitmaps):
        sample_size = len(bitmap)
        if sample_size <= 0:
            raise ValueError("Sample bitmap must be non-empty.")
        matches = int(np.sum(bitmap))
        if matches == 0:
            num_empty += 1
        selectivity = (matches + 0.5) / (sample_size + 1)
        log_j += math.log(table_sizes[canonical_table_name(table)])
        log_sel += math.log(selectivity)
    num_joins = len(tables) - 1
    log_j -= num_joins * math.log(table_sizes["title"])
    log_c_base = max(log_j + log_sel, 0.0)
    return log_c_base, log_j, log_sel, num_empty


def statistical_estimate(
    tables: Sequence[str],
    bitmaps: Sequence[np.ndarray],
    table_sizes: dict[str, int],
) -> float:
    """Return log_C_base for one query using the simplified statistical estimator."""
    log_c_base, _, _, _ = statistical_estimate_components(tables, bitmaps, table_sizes)
    return log_c_base


def estimate_simple_stat_batch(
    tables_list: Sequence[Sequence[str]],
    bitmaps_list: Sequence[np.ndarray],
    table_sizes: dict[str, int],
) -> dict[str, np.ndarray]:
    """Evaluate the simplified statistical estimator over a batch of queries."""
    n = len(tables_list)
    log_cards = np.empty(n, dtype=np.float64)
    log_j_arr = np.empty(n, dtype=np.float64)
    log_sel_arr = np.empty(n, dtype=np.float64)
    empty_cnt_arr = np.empty(n, dtype=np.int32)
    any_empty_arr = np.empty(n, dtype=np.bool_)

    for i, (qt, bm) in enumerate(zip(tables_list, bitmaps_list)):
        log_c, log_j, log_sel, n_empty = statistical_estimate_components(qt, bm, table_sizes)
        log_cards[i] = log_c
        log_j_arr[i] = log_j
        log_sel_arr[i] = log_sel
        empty_cnt_arr[i] = n_empty
        any_empty_arr[i] = n_empty > 0

    cards = np.exp(np.minimum(log_cards, 40.0))
    return {
        "cardinality": cards,
        "log_cardinality": log_cards,
        "log_unfiltered_join": log_j_arr,
        "log_selectivity_product": log_sel_arr,
        "num_empty_bitmaps": empty_cnt_arr,
        "any_empty_bitmap": any_empty_arr,
    }


def build_simple_stat_context(
    stat_batch: dict[str, np.ndarray],
    tables_list: Sequence[Sequence[str]],
) -> np.ndarray:
    """Build 5-dim neural statistical context from the simplified estimator:
      1. Whether any bitmap is empty (informational boolean feature only)
      2. Fraction of empty bitmaps
      3. Mean log selectivity across participating tables
      4. log_C_base
      5. log_J (unfiltered independence estimate)
    """
    n_tables = np.array([max(len(qt), 1) for qt in tables_list], dtype=np.float64)
    any_empty = stat_batch["any_empty_bitmap"].astype(np.float64)
    frac_empty = stat_batch["num_empty_bitmaps"].astype(np.float64) / n_tables
    mean_log_sel = stat_batch["log_selectivity_product"].astype(np.float64) / n_tables
    log_c_base = stat_batch["log_cardinality"].astype(np.float64)
    log_j = stat_batch["log_unfiltered_join"].astype(np.float64)
    return np.stack([any_empty, frac_empty, mean_log_sel, log_c_base, log_j], axis=1).astype(np.float32)


def build_simple_residual_model(
    feats: tuple[int, int, int],
    stat_feats: int,
    cfg: dict[str, Any],
) -> ResidualAttentionMSCN:
    """Instantiate ResidualAttentionMSCN reusing Branch 07's architecture."""
    return ResidualAttentionMSCN(*feats, stat_feats=stat_feats, **cfg)


def load_simple_residual_checkpoint(
    ckpt_path: Path,
    sample_store: SampleStore,
    device: torch.device,
) -> tuple[ResidualAttentionMSCN, Schema, StatContextNormalizer, dict[str, int], dict[str, Any]]:
    """Load a fingerprint-verified Simple Residual Attention checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("model_family") != MODEL_FAMILY:
        raise ValueError(
            f"Expected model_family={MODEL_FAMILY!r} in {ckpt_path}, got {ckpt.get('model_family')!r}."
        )
    if ckpt.get("sample_fingerprint") != sample_store.fingerprint:
        raise SampleFingerprintMismatchError(f"Sample fingerprint mismatch for {ckpt_path}.")
    schema = schema_from_dict(ckpt["schema"])
    stat_norm = StatContextNormalizer.from_dict(ckpt["stat_context_normalizer"])
    table_sizes = {str(k): int(v) for k, v in ckpt["table_sizes"].items()}
    model = build_simple_residual_model(schema.feats, stat_norm.dim, ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, schema, stat_norm, table_sizes, meta


def predict_simple_residual_ckpt(
    ckpt_path: Path,
    parsed_list: Sequence[Any],
    bitmaps_list: Sequence[np.ndarray],
    store: SampleStore,
    dev: torch.device,
    *,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Run inference using strictly the simplified statistical estimator + residual network."""
    model, schema, stat_norm, table_sizes, meta = load_simple_residual_checkpoint(ckpt_path, store, dev)
    tables_list = [pq.tables for pq in parsed_list]
    stat_batch = estimate_simple_stat_batch(tables_list, bitmaps_list, table_sizes)
    ctx_raw = build_simple_stat_context(stat_batch, tables_list)
    ctx = torch.from_numpy(stat_norm.transform(ctx_raw))
    base6 = encode_parsed_queries(parsed_list, bitmaps_list, schema)
    pred_res = predict_tensors(model, (*base6, ctx), batch_size, dev)
    pred_cards = invert_residual_prediction(pred_res, stat_batch["log_cardinality"])
    info = {
        "params": sum(p.numel() for p in model.parameters()),
        "seed": meta.get("seed"),
        "train_seconds": meta.get("train_seconds"),
        "best_epoch": meta.get("best_epoch"),
        "max_pred": float(pred_cards.max()),
        "num_preds_above_train_max": int(np.sum(pred_cards > TRAIN_MAX_CARDINALITY)),
    }
    return pred_cards, pred_res, stat_batch, info
