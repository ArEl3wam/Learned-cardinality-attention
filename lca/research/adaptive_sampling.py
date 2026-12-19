"""Reproducible nested materialized samples (1k / 10k / 100k) and adaptive refinement (Branch 05).

Preserves the exact original 1,000-row sample (`db_artifacts/samples/seed42`) as the
prefix [0:1000] of the 10,000-row tier [0:10000] and the 100,000-row tier [0:100000].

During both training and inference (identical rules):
  1. Always evaluate the 1,000-row bitmap first and keep the 1,000-bit input vector unchanged.
  2. If a table's combined filter matches <= `threshold` rows in the 1k sample, refine on
     the nested 10k tier; if still <= `threshold`, refine on the nested 100k tier.
  3. Append 8 compact scalar adaptive selectivity & reliability features per table token
     (never expanding the 1,000-bit bitmap to 100,000 dimensions).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from lca.config import N_SAMPLES
from lca.data import Schema, _encode, _pad
from lca.db import (
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLES_DIR,
    IMDB_TABLES,
    PGConfig,
    SAMPLED_COLUMNS,
    TABLE_TO_ALIAS,
    connect_pg,
)
from lca.db.parser import Predicate
from lca.db.samples import ColumnSample, SampleStore, TableSample
from lca.models.attention import AttentionPool
from lca.models.mscn import masked_mean, mlp
from lca.research import ADAPTIVE_SAMPLES_DIR, MANIFESTS_DIR

ADAPTIVE_TIERS: tuple[int, ...] = (1_000, 10_000, 100_000)
ADAPTIVE_TABLE_FEAT_DIM: int = 8
ADAPTIVE_FEAT_NAMES: tuple[str, ...] = (
    "refined_sel",
    "log_refined_sel",
    "log_sample_size_used",
    "base_empty_indicator",
    "refined_empty_indicator",
    "log_match_count",
    "min_indiv_refined_log_sel",
    "sampling_rel_se",
)


def _nested_table_seed(global_seed: int, table: str) -> int:
    digest = hashlib.sha256(f"lca-nested-v1:{global_seed}:{table}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _compute_nested_fingerprint(tables: dict[str, TableSample], tiers: tuple[int, ...], base_fp: str) -> str:
    h = hashlib.sha256()
    h.update(f"lca-nested-samples-v1:{tiers}:{base_fp}:".encode("utf-8"))
    for table in sorted(tables):
        ts = tables[table]
        h.update(table.encode("utf-8"))
        h.update(b"\x00")
        for col in sorted(ts.columns):
            cs = ts.columns[col]
            h.update(col.encode("utf-8"))
            h.update(cs.values.astype("<i8").tobytes())
            h.update(cs.is_null.astype(np.uint8).tobytes())
    return h.hexdigest()


class NestedSampleStore:
    """In-memory nested materialized samples (1k subset of 10k subset of 100k) per IMDb table."""

    def __init__(
        self,
        tables: dict[str, TableSample],
        *,
        tiers: tuple[int, ...] = ADAPTIVE_TIERS,
        seed: int = DEFAULT_SAMPLE_SEED,
        base_1k_fingerprint: str,
        fingerprint: str | None = None,
    ) -> None:
        self.tables = dict(tables)
        self.tiers = tuple(sorted(int(t) for t in tiers))
        self.seed = int(seed)
        self.base_1k_fingerprint = base_1k_fingerprint
        self.by_alias: dict[str, TableSample] = {ts.alias: ts for ts in self.tables.values()}
        self.by_canonical: dict[str, TableSample] = {f"{ts.table} {ts.alias}": ts for ts in self.tables.values()}
        computed = _compute_nested_fingerprint(self.tables, self.tiers, self.base_1k_fingerprint)
        if fingerprint is not None and fingerprint != computed:
            raise ValueError(f"Nested sample fingerprint mismatch: manifest={fingerprint}, computed={computed}.")
        self.fingerprint = computed

    def get_table(self, key: str) -> TableSample:
        if key in self.tables:
            return self.tables[key]
        if key in self.by_alias:
            return self.by_alias[key]
        if key in self.by_canonical:
            return self.by_canonical[key]
        raise KeyError(f"Table '{key}' not found in nested sample store.")

    def memory_bytes(self, max_tier: int | None = None) -> int:
        total = 0
        for ts in self.tables.values():
            n = ts.n_samples if max_tier is None else min(ts.n_samples, max_tier)
            total += n * 8  # sample_ids
            for cs in ts.columns.values():
                total += n * (cs.values.dtype.itemsize + cs.is_null.dtype.itemsize)
        return total

    def verify_nesting_against(self, base_store: SampleStore) -> None:
        """Strictly verify that prefix [0:1000] equals `base_store` bit-for-bit and all IDs are unique."""
        if self.base_1k_fingerprint != base_store.fingerprint:
            raise ValueError("base_1k_fingerprint does not match base_store.fingerprint.")
        n0 = base_store.n_samples
        for table in IMDB_TABLES:
            b_ts = base_store.tables[table]
            n_ts = self.tables[table]
            if n_ts.n_samples < max(self.tiers):
                raise ValueError(f"{table} has {n_ts.n_samples} rows < max tier {max(self.tiers)}")
            ids = n_ts.columns["id"].values
            if len(np.unique(ids)) != len(ids):
                raise ValueError(f"{table} contains duplicate primary key IDs in nested sample!")
            for col in b_ts.columns:
                assert np.array_equal(n_ts.columns[col].values[:n0], b_ts.columns[col].values), (
                    f"Nesting violated on {table}.{col} values!"
                )
                assert np.array_equal(n_ts.columns[col].is_null[:n0], b_ts.columns[col].is_null), (
                    f"Nesting violated on {table}.{col} is_null!"
                )

    def save(self, out_dir: Path, *, tracked_manifest_path: Path | None = None) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_payload: dict[str, np.ndarray] = {}
        table_meta: dict[str, dict[str, Any]] = {}
        for table in sorted(self.tables):
            ts = self.tables[table]
            npz_payload[f"{table}__sample_id"] = ts.sample_ids.astype(np.int64)
            col_names = list(ts.columns.keys())
            for col, cs in ts.columns.items():
                npz_payload[f"{table}__{col}__val"] = cs.values.astype(np.int64)
                npz_payload[f"{table}__{col}__null"] = cs.is_null.astype(np.bool_)
            table_meta[table] = {
                "alias": ts.alias,
                "n_samples": ts.n_samples,
                "columns": col_names,
                "null_counts_by_tier": {
                    str(tier): {c: int(ts.columns[c].is_null[:tier].sum()) for c in col_names}
                    for tier in self.tiers
                },
            }

        npz_path = out_dir / "nested_samples.npz"
        np.savez_compressed(npz_path, **npz_payload)
        manifest = {
            "format_version": 1,
            "seed": self.seed,
            "tiers": list(self.tiers),
            "base_1k_fingerprint": self.base_1k_fingerprint,
            "fingerprint": self.fingerprint,
            "memory_mb_by_tier": {
                str(tier): round(self.memory_bytes(tier) / (1024 * 1024), 3) for tier in self.tiers
            },
            "disk_npz_mb": round(npz_path.stat().st_size / (1024 * 1024), 3),
            "tables": table_meta,
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if tracked_manifest_path is not None:
            tracked_manifest_path.parent.mkdir(parents=True, exist_ok=True)
            tracked_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, samples_dir: Path | None = None, *, base_store: SampleStore | None = None) -> "NestedSampleStore":
        if samples_dir is None:
            samples_dir = ADAPTIVE_SAMPLES_DIR / f"seed{DEFAULT_SAMPLE_SEED}"
        manifest_path = samples_dir / "manifest.json"
        npz_path = samples_dir / "nested_samples.npz"
        if not manifest_path.exists() or not npz_path.exists():
            raise FileNotFoundError(f"Nested samples not found in {samples_dir}.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data = np.load(npz_path)
        tables: dict[str, TableSample] = {}
        for table, meta in manifest["tables"].items():
            sample_ids = np.asarray(data[f"{table}__sample_id"], dtype=np.int64)
            cols = {
                col: ColumnSample(
                    values=np.asarray(data[f"{table}__{col}__val"], dtype=np.int64),
                    is_null=np.asarray(data[f"{table}__{col}__null"], dtype=np.bool_),
                )
                for col in meta["columns"]
            }
            tables[table] = TableSample(table=table, alias=meta["alias"], sample_ids=sample_ids, columns=cols)
        store = cls(
            tables,
            tiers=tuple(manifest["tiers"]),
            seed=manifest["seed"],
            base_1k_fingerprint=manifest["base_1k_fingerprint"],
            fingerprint=manifest["fingerprint"],
        )
        if base_store is not None:
            store.verify_nesting_against(base_store)
        return store


def generate_nested_samples(
    cfg: PGConfig,
    *,
    base_samples_dir: Path = DEFAULT_SAMPLES_DIR,
    out_dir: Path | None = None,
    tiers: tuple[int, ...] = ADAPTIVE_TIERS,
    tracked_manifest_path: Path = MANIFESTS_DIR / "adaptive_samples_manifest.json",
    force: bool = False,
) -> NestedSampleStore:
    """Build deterministic nested 1k subset 10k subset 100k samples preserving base 1k unchanged."""
    base_store = SampleStore.load(base_samples_dir)
    tiers = tuple(sorted(int(t) for t in tiers))
    assert tiers[0] == base_store.n_samples, f"First tier must equal base sample size {base_store.n_samples}"
    if out_dir is None:
        out_dir = ADAPTIVE_SAMPLES_DIR / f"seed{base_store.seed}"

    if not force and (out_dir / "manifest.json").exists() and (out_dir / "nested_samples.npz").exists():
        existing = NestedSampleStore.load(out_dir, base_store=base_store)
        if existing.tiers == tiers:
            print(f"Loaded and verified existing nested samples in {out_dir} (fp={existing.fingerprint[:16]}...).", flush=True)
            return existing

    max_tier = tiers[-1]
    tables: dict[str, TableSample] = {}
    t_all = time.time()
    with connect_pg(cfg, readonly=True, timeout_ms=60_000) as conn:
        for table in IMDB_TABLES:
            t0 = time.perf_counter()
            base_ts = base_store.tables[table]
            base_ids = base_ts.columns["id"].values.astype(np.int64)
            base_id_set = set(int(x) for x in base_ids)
            cols = SAMPLED_COLUMNS[table]
            col_sql = ", ".join(cols)

            with conn.cursor() as cur:
                cur.execute(f"SELECT MIN(id), MAX(id), COUNT(*) FROM {table};")
                min_id, max_id, total_rows = (int(x) for x in cur.fetchone())
                assert min_id == 1 and max_id == total_rows and total_rows >= max_tier

                # Sample extra IDs strictly disjoint from base_ids in nested tier increments
                rng = np.random.default_rng(_nested_table_seed(base_store.seed, table))
                chosen_extra: list[np.ndarray] = []
                excluded = set(base_id_set)
                prev_n = tiers[0]
                for tier in tiers[1:]:
                    need = tier - prev_n
                    picked: list[int] = []
                    # Over-draw uniformly from 1..total_rows and reject already chosen IDs -> exact uniform w/o replacement
                    while len(picked) < need:
                        batch_draw = rng.integers(1, total_rows + 1, size=max(int((need - len(picked)) * 1.25), 2048))
                        for cid in batch_draw.tolist():
                            if cid not in excluded:
                                excluded.add(cid)
                                picked.append(cid)
                                if len(picked) == need:
                                    break
                    chosen_extra.append(np.sort(np.asarray(picked, dtype=np.int64)))
                    prev_n = tier

                # Fetch extra rows in chunks of 25,000 by PK index
                extra_col_vals: dict[str, list[np.ndarray]] = {c: [base_ts.columns[c].values] for c in cols}
                extra_col_nulls: dict[str, list[np.ndarray]] = {c: [base_ts.columns[c].is_null] for c in cols}

                for tier_ids in chosen_extra:
                    rows_all = []
                    for start in range(0, len(tier_ids), 25_000):
                        chunk = tier_ids[start:start + 25_000].tolist()
                        cur.execute(f"SELECT {col_sql} FROM {table} WHERE id = ANY(%s) ORDER BY id;", (chunk,))
                        rows_all.extend(cur.fetchall())
                    assert len(rows_all) == len(tier_ids)
                    for ci, col_name in enumerate(cols):
                        is_null = np.array([r[ci] is None for r in rows_all], dtype=np.bool_)
                        vals = np.array([0 if r[ci] is None else int(r[ci]) for r in rows_all], dtype=np.int64)
                        extra_col_vals[col_name].append(vals)
                        extra_col_nulls[col_name].append(is_null)

            col_samples = {
                c: ColumnSample(
                    values=np.concatenate(extra_col_vals[c], axis=0),
                    is_null=np.concatenate(extra_col_nulls[c], axis=0),
                )
                for c in cols
            }
            tables[table] = TableSample(
                table=table,
                alias=TABLE_TO_ALIAS[table],
                sample_ids=np.arange(max_tier, dtype=np.int64),
                columns=col_samples,
            )
            print(
                f"  Nested-sampled {table:16s} ({tiers}) in {(time.perf_counter() - t0):.2f}s",
                flush=True,
            )

    nested = NestedSampleStore(
        tables,
        tiers=tiers,
        seed=base_store.seed,
        base_1k_fingerprint=base_store.fingerprint,
    )
    nested.verify_nesting_against(base_store)
    nested.save(out_dir, tracked_manifest_path=tracked_manifest_path)
    print(
        f"Saved nested samples to {out_dir} in {time.time() - t_all:.1f}s | "
        f"RAM 1k={nested.memory_bytes(1000)/1e6:.2f}MB, 10k={nested.memory_bytes(10000)/1e6:.2f}MB, "
        f"100k={nested.memory_bytes(100000)/1e6:.2f}MB | fp={nested.fingerprint[:16]}...",
        flush=True,
    )
    return nested


def _eval_pred_slice(
    nested_store: NestedSampleStore,
    col: str,
    op: str,
    val: float,
    start: int,
    end: int,
    cache: dict[tuple[str, str, float, int, int], np.ndarray] | None = None,
) -> np.ndarray:
    """Evaluate a single local predicate on rows [start:end] with exact SQL NULL semantics."""
    key = (col, op, float(val), start, end)
    if cache is not None and key in cache:
        return cache[key]
    alias, col_name = col.split(".", 1)
    cs = nested_store.by_alias[alias].columns[col_name]
    vals = cs.values[start:end]
    valid = ~cs.is_null[start:end]
    if op == "=":
        cmp = (vals == int(val)) if float(val).is_integer() else (vals.astype(np.float64) == float(val))
    elif op == "<":
        cmp = vals < val
    elif op == ">":
        cmp = vals > val
    else:
        raise ValueError(f"Unsupported op: {op!r}")
    out = valid & cmp
    if cache is not None:
        cache[key] = out
    return out


@dataclass
class AdaptiveQueryEvaluation:
    """Result of adaptive nested sampling for one query."""

    base_bitmaps: np.ndarray            # shape (n_tables, 1000), uint8 — EXACT original 1k bitmaps!
    table_features: np.ndarray          # shape (n_tables, 8), float32 — unnormalized adaptive features
    refined_counts: list[int]
    sample_sizes_used: list[int]
    base_counts: list[int]
    refined_selectivities: list[float]


def evaluate_adaptive_query(
    tables: Sequence[str],
    predicates: Sequence[Predicate | Sequence[str]],
    nested_store: NestedSampleStore,
    *,
    threshold: int = 0,
    max_tier: int = 100_000,
    slice_cache: dict[tuple[str, str, float, int, int], np.ndarray] | None = None,
) -> AdaptiveQueryEvaluation:
    """Evaluate base 1k bitmaps and incrementally refine on nested 10k/100k tiers when matches <= threshold.

    Identical rules are used during training and inference.
    """
    tiers = [t for t in nested_store.tiers if t <= max_tier]
    t0_size = tiers[0]  # 1,000
    n_tables = len(tables)

    # Group predicates by canonical table alias
    preds_by_alias: dict[str, list[tuple[str, str, float]]] = {}
    for p in predicates:
        if isinstance(p, Predicate):
            col, op, val = p.column, p.op, float(p.value)
        elif len(p) == 3:
            col, op, val = str(p[0]), str(p[1]), float(p[2])
        else:
            continue
        preds_by_alias.setdefault(col.split(".", 1)[0], []).append((col, op, val))

    base_bms = np.ones((n_tables, t0_size), dtype=np.uint8)
    t_feats = np.zeros((n_tables, ADAPTIVE_TABLE_FEAT_DIM), dtype=np.float32)
    base_counts: list[int] = []
    ref_counts: list[int] = []
    sizes_used: list[int] = []
    ref_sels: list[float] = []

    for idx, tbl_str in enumerate(tables):
        ts = nested_store.get_table(tbl_str)
        local_preds = preds_by_alias.get(ts.alias, [])

        if not local_preds:
            # Unfiltered table: all 1,000 base bits match, no refinement needed
            base_counts.append(t0_size)
            ref_counts.append(t0_size)
            sizes_used.append(t0_size)
            ref_sels.append(1.0)
            t_feats[idx] = np.array([
                1.0,
                0.0,
                math.log(float(t0_size)),
                0.0,
                0.0,
                math.log(float(t0_size + 1)),
                0.0,
                1.0 / math.sqrt(float(t0_size) + 0.5),
            ], dtype=np.float32)
            continue

        # Tier 0 (1,000 rows)
        mask_0 = np.ones(t0_size, dtype=np.bool_)
        indiv_counts = [0] * len(local_preds)
        for pi, (col, op, val) in enumerate(local_preds):
            pm = _eval_pred_slice(nested_store, col, op, val, 0, t0_size, slice_cache)
            indiv_counts[pi] = int(pm.sum())
            mask_0 &= pm

        base_bms[idx] = mask_0.astype(np.uint8)
        c0 = int(mask_0.sum())
        total_match = c0
        used_n = t0_size
        prev_end = t0_size

        # Incremental refinement across nested larger tiers ONLY if matches <= threshold
        for tier in tiers[1:]:
            if total_match > threshold:
                break
            seg_len = tier - prev_end
            seg_mask = np.ones(seg_len, dtype=np.bool_)
            for pi, (col, op, val) in enumerate(local_preds):
                pm = _eval_pred_slice(nested_store, col, op, val, prev_end, tier, slice_cache)
                indiv_counts[pi] += int(pm.sum())
                seg_mask &= pm
            total_match += int(seg_mask.sum())
            used_n = tier
            prev_end = tier

        sel_ref = float(total_match) / float(used_n)
        sel_floor = 0.5 / float(used_n)
        min_indiv_sel = min(float(ic) / float(used_n) for ic in indiv_counts)

        base_counts.append(c0)
        ref_counts.append(total_match)
        sizes_used.append(used_n)
        ref_sels.append(sel_ref)
        t_feats[idx] = np.array([
            sel_ref,
            math.log(max(sel_ref, sel_floor)),
            math.log(float(used_n)),
            1.0 if c0 == 0 else 0.0,
            1.0 if total_match == 0 else 0.0,
            math.log(float(total_match) + 1.0),
            math.log(max(min_indiv_sel, sel_floor)),
            1.0 / math.sqrt(float(total_match) + 0.5),
        ], dtype=np.float32)

    return AdaptiveQueryEvaluation(
        base_bitmaps=base_bms,
        table_features=t_feats,
        refined_counts=ref_counts,
        sample_sizes_used=sizes_used,
        base_counts=base_counts,
        refined_selectivities=ref_sels,
    )


@dataclass
class AdaptiveNormalizer:
    """Train-split-only z-score normalizer for the 8 per-table adaptive sampling features."""

    threshold: int
    max_tier: int
    mean: np.ndarray
    std: np.ndarray

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": int(self.threshold),
            "max_tier": int(self.max_tier),
            "mean": self.mean.astype(np.float64).tolist(),
            "std": self.std.astype(np.float64).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AdaptiveNormalizer":
        return cls(
            threshold=int(d["threshold"]),
            max_tier=int(d["max_tier"]),
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
        )


def extract_adaptive_batch(
    tables_list: Sequence[Sequence[str]],
    preds_list: Sequence[Sequence[Predicate | Sequence[str]]],
    nested_store: NestedSampleStore,
    *,
    threshold: int = 0,
    max_tier: int = 100_000,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Batch-evaluate adaptive sampling with shared slice cache."""
    slice_cache: dict[tuple[str, str, float, int, int], np.ndarray] = {}
    bms: list[np.ndarray] = []
    feats: list[np.ndarray] = []
    tier_counts = {t: 0 for t in nested_store.tiers if t <= max_tier}
    base_empty_tables = 0
    resolved_empty_tables = 0
    still_empty_tables = 0

    for qt, qp in zip(tables_list, preds_list):
        ev = evaluate_adaptive_query(
            qt, qp, nested_store, threshold=threshold, max_tier=max_tier, slice_cache=slice_cache
        )
        bms.append(ev.base_bitmaps)
        feats.append(ev.table_features)
        for c0, cr, n_u in zip(ev.base_counts, ev.refined_counts, ev.sample_sizes_used):
            tier_counts[n_u] = tier_counts.get(n_u, 0) + 1
            if c0 == 0:
                base_empty_tables += 1
                if cr > 0:
                    resolved_empty_tables += 1
                else:
                    still_empty_tables += 1

    stats_out = {
        "threshold": threshold,
        "max_tier": max_tier,
        "tier_usage_table_instances": {str(k): v for k, v in sorted(tier_counts.items())},
        "base_empty_table_instances": base_empty_tables,
        "resolved_empty_table_instances": resolved_empty_tables,
        "still_empty_table_instances": still_empty_tables,
        "empty_resolution_rate": round(resolved_empty_tables / max(1, base_empty_tables), 4),
    }
    return bms, feats, stats_out


def fit_adaptive_normalizer(
    table_feats_train: Sequence[np.ndarray],
    *,
    threshold: int,
    max_tier: int,
) -> AdaptiveNormalizer:
    stacked = np.vstack(table_feats_train)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = np.maximum(stacked.std(axis=0), 1e-6).astype(np.float32)
    return AdaptiveNormalizer(threshold=threshold, max_tier=max_tier, mean=mean, std=std)


def encode_with_adaptive_features(
    tables_list: Sequence[Sequence[str]],
    joins_list: Sequence[Sequence[str]],
    preds_list: Sequence[Sequence[Predicate | Sequence[str]]],
    bitmaps_list: Sequence[np.ndarray],
    adaptive_table_feats: Sequence[np.ndarray],
    schema: Schema,
    normalizer: AdaptiveNormalizer,
    *,
    max_tables: int | None = None,
    max_preds: int | None = None,
    max_joins: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode queries with normalized adaptive table features appended to each 1006-dim table token."""
    j_for_enc = [list(qj) if (len(qj) > 0 and list(qj) != [""]) else [""] for qj in joins_list]
    p_for_enc = []
    for qp in preds_list:
        trips = []
        for p in qp:
            if isinstance(p, Predicate):
                trips.append(p.as_triplet())
            elif len(p) == 3:
                trips.append(list(p))
        p_for_enc.append(trips if trips else [[""]])

    s_enc, p_enc, j_enc = _encode(tables_list, bitmaps_list, p_for_enc, j_for_enc, schema)
    s_aug = []
    for s_q, af_q in zip(s_enc, adaptive_table_feats):
        af_norm = (af_q - normalizer.mean) / normalizer.std
        s_aug.append([np.hstack((sv, av)) for sv, av in zip(s_q, af_norm)])

    mt = max_tables if max_tables is not None else max(len(x) for x in s_aug)
    mp = max_preds if max_preds is not None else max(len(x) for x in p_enc)
    mj = max_joins if max_joins is not None else max(len(x) for x in j_enc)

    s_t, s_m = _pad(s_aug, mt)
    p_t, p_m = _pad(p_enc, mp)
    j_t, j_m = _pad(j_enc, mj)
    return s_t, p_t, j_t, s_m, p_m, j_m
