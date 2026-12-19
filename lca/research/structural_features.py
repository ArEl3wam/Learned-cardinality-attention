"""Explicit query-level, table-level, and predicate-level structural features (Branch 04).

Independent from pairwise join fanout statistics: uses only query syntax,
base-table catalog cardinalities (from data/column_min_max_vals.csv), and
1,000-row sample bitmap statistics. Never uses actual query cardinalities.

Feature groups (independently toggleable for ablations):
  - `query_counts`:  num_tables, num_joins, num_predicates, pred_to_table_ratio,
                     num_filtered_tables, num_empty_bitmaps (6 dims)
  - `query_sel`:     min_sample_sel, max_sample_sel, mean_sample_sel,
                     log_prod_sample_sel (4 dims)
  - `table_struct`:  log_table_card, table_num_preds, table_combined_sel,
                     table_log_combined_sel, table_min_indiv_pred_sel,
                     table_empty_bitmap (6 dims per table token)
  - `pred_struct`:   pred_indiv_sel, pred_log_indiv_sel (2 dims per predicate token)
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from lca.config import N_SAMPLES, ROOT
from lca.data import Schema, _encode, _pad
from lca.db import ALIAS_TO_TABLE, TABLE_TO_ALIAS
from lca.db.bitmaps import _eval_predicate_mask
from lca.db.parser import ParsedQuery, Predicate
from lca.db.samples import SampleStore
from lca.models.attention import AttentionPool
from lca.models.mscn import masked_mean, mlp

ALL_FEATURE_GROUPS: tuple[str, ...] = ("query_counts", "query_sel", "table_struct", "pred_struct")


def load_base_table_log_cards(col_mm_path: Path = ROOT / "data" / "column_min_max_vals.csv") -> dict[str, float]:
    """Load log(N_T) for each base table from the schema catalog (no join stats)."""
    out: dict[str, float] = {}
    with open(col_mm_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            alias = row["name"].split(".", 1)[0]
            tbl = ALIAS_TO_TABLE[alias]
            card = float(row["cardinality"])
            out[tbl] = math.log(card)
            out[alias] = math.log(card)
            out[f"{tbl} {alias}"] = math.log(card)
    return out


@dataclass
class StructuralNormalizer:
    """Train-split-only z-score normalizer for structural feature groups."""

    groups: tuple[str, ...]
    query_mean: np.ndarray | None
    query_std: np.ndarray | None
    table_mean: np.ndarray | None
    table_std: np.ndarray | None
    pred_mean: np.ndarray | None
    pred_std: np.ndarray | None

    @property
    def query_dim(self) -> int:
        return int(self.query_mean.shape[0]) if self.query_mean is not None else 0

    @property
    def table_dim(self) -> int:
        return int(self.table_mean.shape[0]) if self.table_mean is not None else 0

    @property
    def pred_dim(self) -> int:
        return int(self.pred_mean.shape[0]) if self.pred_mean is not None else 0

    def to_dict(self) -> dict[str, Any]:
        def _ser(x: np.ndarray | None) -> list[float] | None:
            return x.astype(np.float64).tolist() if x is not None else None
        return {
            "groups": list(self.groups),
            "query_mean": _ser(self.query_mean),
            "query_std": _ser(self.query_std),
            "table_mean": _ser(self.table_mean),
            "table_std": _ser(self.table_std),
            "pred_mean": _ser(self.pred_mean),
            "pred_std": _ser(self.pred_std),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StructuralNormalizer":
        def _des(v: list[float] | None) -> np.ndarray | None:
            return np.asarray(v, dtype=np.float32) if v is not None else None
        return cls(
            groups=tuple(d["groups"]),
            query_mean=_des(d["query_mean"]),
            query_std=_des(d["query_std"]),
            table_mean=_des(d["table_mean"]),
            table_std=_des(d["table_std"]),
            pred_mean=_des(d["pred_mean"]),
            pred_std=_des(d["pred_std"]),
        )


def _pred_selectivity(
    col: str,
    op: str,
    val: float,
    store: SampleStore,
    cache: dict[tuple[str, str, float], float],
) -> float:
    key = (col, op, float(val))
    sel = cache.get(key)
    if sel is None:
        mask = _eval_predicate_mask(store, col, op, val)
        sel = float(mask.sum()) / float(store.n_samples)
        cache[key] = sel
    return sel


def extract_raw_structural_features(
    tables_list: Sequence[Sequence[str]],
    joins_list: Sequence[Sequence[str]],
    preds_list: Sequence[Sequence[Predicate | Sequence[str]]],
    bitmaps_list: Sequence[np.ndarray],
    store: SampleStore,
    *,
    groups: Sequence[str] = ALL_FEATURE_GROUPS,
    table_log_cards: dict[str, float] | None = None,
    empty_eps_count: float = 0.5,
) -> tuple[np.ndarray | None, list[np.ndarray] | None, list[np.ndarray] | None]:
    """Compute unnormalized query-, table-, and predicate-level structural features."""
    gset = set(groups)
    unknown = gset - set(ALL_FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature group(s): {unknown}. Valid: {ALL_FEATURE_GROUPS}.")

    if table_log_cards is None:
        table_log_cards = load_base_table_log_cards()

    use_q_counts = "query_counts" in gset
    use_q_sel = "query_sel" in gset
    use_t_struct = "table_struct" in gset
    use_p_struct = "pred_struct" in gset

    n = len(tables_list)
    n_samples = float(store.n_samples)
    min_sel_floor = empty_eps_count / n_samples
    pred_sel_cache: dict[tuple[str, str, float], float] = {}

    q_dim = (6 if use_q_counts else 0) + (4 if use_q_sel else 0)
    q_feats = np.zeros((n, q_dim), dtype=np.float32) if q_dim > 0 else None
    t_feats: list[np.ndarray] | None = [] if use_t_struct else None
    p_feats: list[np.ndarray] | None = [] if use_p_struct else None

    for i in range(n):
        qt = tables_list[i]
        qj = joins_list[i]
        qp = preds_list[i]
        bm = bitmaps_list[i]

        n_tables = len(qt)
        n_joins = 0 if (len(qj) == 0 or list(qj) == [""]) else len(qj)

        # Normalize predicate tuples
        valid_preds: list[tuple[str, str, float]] = []
        for p in qp:
            if isinstance(p, Predicate):
                valid_preds.append((p.column, p.op, float(p.value)))
            elif len(p) == 3:
                valid_preds.append((str(p[0]), str(p[1]), float(p[2])))
        n_preds = len(valid_preds)

        # Per-table bitmap selectivities
        counts = bm.sum(axis=1).astype(np.float64)
        sels = counts / float(bm.shape[1])
        empty_flags = (counts == 0).astype(np.float64)
        n_empty = float(empty_flags.sum())

        # Group predicates by table alias
        preds_by_alias: dict[str, list[tuple[str, str, float]]] = {}
        for col, op, val in valid_preds:
            alias = col.split(".", 1)[0]
            preds_by_alias.setdefault(alias, []).append((col, op, val))

        n_filtered_tables = float(len(preds_by_alias))

        if q_feats is not None:
            offset = 0
            if use_q_counts:
                q_feats[i, 0] = float(n_tables)
                q_feats[i, 1] = float(n_joins)
                q_feats[i, 2] = float(n_preds)
                q_feats[i, 3] = float(n_preds) / max(float(n_tables), 1.0)
                q_feats[i, 4] = n_filtered_tables
                q_feats[i, 5] = n_empty
                offset = 6
            if use_q_sel:
                q_feats[i, offset + 0] = float(sels.min())
                q_feats[i, offset + 1] = float(sels.max())
                q_feats[i, offset + 2] = float(sels.mean())
                q_feats[i, offset + 3] = float(np.sum(np.log(np.maximum(sels, min_sel_floor))))

        if t_feats is not None:
            tf = np.zeros((n_tables, 6), dtype=np.float32)
            for ti, tbl_str in enumerate(qt):
                ts = store.get_table(tbl_str)
                alias = ts.alias
                t_preds = preds_by_alias.get(alias, [])
                comb_sel = float(sels[ti])
                if t_preds:
                    indiv = [_pred_selectivity(c, o, v, store, pred_sel_cache) for c, o, v in t_preds]
                    min_indiv = min(indiv)
                else:
                    min_indiv = 1.0
                tf[ti, 0] = table_log_cards[ts.table]
                tf[ti, 1] = float(len(t_preds))
                tf[ti, 2] = comb_sel
                tf[ti, 3] = math.log(max(comb_sel, min_sel_floor))
                tf[ti, 4] = float(min_indiv)
                tf[ti, 5] = float(empty_flags[ti])
            t_feats.append(tf)

        if p_feats is not None:
            if n_preds == 0:
                # Matches dummy zero predicate slot [['']] in lca.data._encode
                pf = np.zeros((1, 2), dtype=np.float32)
            else:
                pf = np.zeros((n_preds, 2), dtype=np.float32)
                for pi, (col, op, val) in enumerate(valid_preds):
                    ps = _pred_selectivity(col, op, val, store, pred_sel_cache)
                    pf[pi, 0] = float(ps)
                    pf[pi, 1] = math.log(max(ps, min_sel_floor))
            p_feats.append(pf)

    return q_feats, t_feats, p_feats


def fit_structural_normalizer(
    q_feats: np.ndarray | None,
    t_feats: list[np.ndarray] | None,
    p_feats: list[np.ndarray] | None,
    groups: Sequence[str],
) -> StructuralNormalizer:
    """Fit mean/std strictly on the training split (never on padded zeros)."""
    def _fit_2d(arr: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray | None]:
        if arr is None:
            return None, None
        mean = arr.mean(axis=0).astype(np.float32)
        std = np.maximum(arr.std(axis=0), 1e-6).astype(np.float32)
        return mean, std

    def _fit_list(lst: list[np.ndarray] | None) -> tuple[np.ndarray | None, np.ndarray | None]:
        if lst is None:
            return None, None
        stacked = np.vstack(lst)
        return _fit_2d(stacked)

    qm, qs = _fit_2d(q_feats)
    tm, ts = _fit_list(t_feats)
    pm, ps = _fit_list(p_feats)
    return StructuralNormalizer(
        groups=tuple(groups),
        query_mean=qm,
        query_std=qs,
        table_mean=tm,
        table_std=ts,
        pred_mean=pm,
        pred_std=ps,
    )


def encode_with_structural_features(
    tables_list: Sequence[Sequence[str]],
    joins_list: Sequence[Sequence[str]],
    preds_list: Sequence[Sequence[Predicate | Sequence[str]]],
    bitmaps_list: Sequence[np.ndarray],
    schema: Schema,
    store: SampleStore,
    normalizer: StructuralNormalizer,
    *,
    max_tables: int | None = None,
    max_preds: int | None = None,
    max_joins: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Encode queries with normalized structural features appended cleanly.

    Returns:
      - If normalizer.query_dim > 0: (s_t, p_t, j_t, s_m, p_m, j_m, q_t)
      - Else:                        (s_t, p_t, j_t, s_m, p_m, j_m)
    """
    # Convert Predicate objects to lca.data list-of-triplets format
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
    q_raw, t_raw, p_raw = extract_raw_structural_features(
        tables_list, j_for_enc, preds_list, bitmaps_list, store, groups=normalizer.groups
    )

    if t_raw is not None and normalizer.table_mean is not None:
        s_aug = []
        for s_q, t_q in zip(s_enc, t_raw):
            t_norm = (t_q - normalizer.table_mean) / normalizer.table_std
            s_aug.append([np.hstack((sv, tv)) for sv, tv in zip(s_q, t_norm)])
        s_enc = s_aug

    if p_raw is not None and normalizer.pred_mean is not None:
        p_aug = []
        for p_q, pr_q, raw_trips in zip(p_enc, p_raw, p_for_enc):
            if raw_trips == [[""]]:
                # Keep dummy zero-predicate slot strictly zero!
                z = np.zeros(normalizer.pred_dim, dtype=np.float32)
                p_aug.append([np.hstack((pv, z)) for pv in p_q])
            else:
                p_norm = (pr_q - normalizer.pred_mean) / normalizer.pred_std
                p_aug.append([np.hstack((pv, rv)) for pv, rv in zip(p_q, p_norm)])
        p_enc = p_aug

    mt = max_tables if max_tables is not None else max(len(x) for x in s_enc)
    mp = max_preds if max_preds is not None else max(len(x) for x in p_enc)
    mj = max_joins if max_joins is not None else max(len(x) for x in j_enc)

    s_t, s_m = _pad(s_enc, mt)
    p_t, p_m = _pad(p_enc, mp)
    j_t, j_m = _pad(j_enc, mj)

    if q_raw is not None and normalizer.query_mean is not None:
        q_norm = ((q_raw - normalizer.query_mean) / normalizer.query_std).astype(np.float32)
        return s_t, p_t, j_t, s_m, p_m, j_m, torch.from_numpy(q_norm)
    return s_t, p_t, j_t, s_m, p_m, j_m


class StructuralMSCN(nn.Module):
    """MSCN augmented with optional table-, predicate-, and query-level structural features.

    When `query_feats == 0` and table/pred dims equal base dims, identical to MSCN.
    """

    def __init__(
        self,
        sample_feats: int,
        predicate_feats: int,
        join_feats: int,
        *,
        query_feats: int = 0,
        hid: int = 256,
        query_hid: int = 64,
        dropout: float = 0.1,
        output_act: str = "sigmoid",
        **_,
    ) -> None:
        super().__init__()
        self.output_act = output_act
        self.query_feats = int(query_feats)
        self.sample_mlp = mlp(sample_feats, hid, dropout)
        self.predicate_mlp = mlp(predicate_feats, hid, dropout)
        self.join_mlp = mlp(join_feats, hid, dropout)
        out_in = hid * 3
        if self.query_feats > 0:
            self.query_mlp = nn.Sequential(
                nn.Linear(self.query_feats, query_hid),
                nn.ReLU(),
                nn.Linear(query_hid, query_hid),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            out_in += query_hid
        else:
            self.query_mlp = None
        self.out = nn.Sequential(nn.Linear(out_in, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask, query_feats=None):
        parts = [
            masked_mean(self.sample_mlp(samples), sample_mask),
            masked_mean(self.predicate_mlp(predicates), predicate_mask),
            masked_mean(self.join_mlp(joins), join_mask),
        ]
        if self.query_mlp is not None:
            if query_feats is None:
                raise ValueError("StructuralMSCN configured with query_feats > 0 requires query_feats tensor.")
            parts.append(self.query_mlp(query_feats))
        out = self.out(torch.cat(parts, 1))
        return torch.sigmoid(out) if self.output_act == "sigmoid" else out


class StructuralAttentionMSCN(nn.Module):
    """AttentionMSCN augmented with optional table-, predicate-, and query-level structural features."""

    def __init__(
        self,
        sample_feats: int,
        predicate_feats: int,
        join_feats: int,
        *,
        query_feats: int = 0,
        hid: int = 256,
        query_hid: int = 64,
        layers: int = 1,
        heads: int = 4,
        dropout: float = 0.1,
        scope: str = "all",
        pool: str = "mean",
        output_act: str = "sigmoid",
        **_,
    ) -> None:
        super().__init__()
        self.scope = scope
        self.pool = pool
        self.output_act = output_act
        self.query_feats = int(query_feats)
        self.sample_mlp = mlp(sample_feats, hid)
        self.predicate_mlp = mlp(predicate_feats, hid)
        self.join_mlp = mlp(join_feats, hid)
        self.type_emb = nn.Embedding(3, hid)
        layer = nn.TransformerEncoderLayer(
            hid, heads, dim_feedforward=hid * 2, dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        if pool == "attn":
            self.sample_pool = AttentionPool(hid, heads, dropout)
            self.predicate_pool = AttentionPool(hid, heads, dropout)
            self.join_pool = AttentionPool(hid, heads, dropout)
        out_in = hid * 3
        if self.query_feats > 0:
            self.query_mlp = nn.Sequential(
                nn.Linear(self.query_feats, query_hid),
                nn.ReLU(),
                nn.Linear(query_hid, query_hid),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            out_in += query_hid
        else:
            self.query_mlp = None
        self.out = nn.Sequential(nn.Linear(out_in, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))

    def _encode_tokens(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        hs = self.sample_mlp(samples) + self.type_emb.weight[0]
        hp = self.predicate_mlp(predicates) + self.type_emb.weight[1]
        hj = self.join_mlp(joins) + self.type_emb.weight[2]
        if self.scope == "predicates":
            return (hs, hp, hj), hp, (predicate_mask.squeeze(-1) == 0)
        x = torch.cat((hs, hp, hj), 1)
        mask = torch.cat((sample_mask, predicate_mask, join_mask), 1)
        return (hs, hp, hj), x, (mask.squeeze(-1) == 0)

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask, query_feats=None):
        (hs, hp, hj), x, pad_mask = self._encode_tokens(
            samples, predicates, joins, sample_mask, predicate_mask, join_mask
        )
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        if self.scope == "predicates":
            hp = x
        else:
            ns, np_ = hs.shape[1], hp.shape[1]
            hs, hp, hj = x[:, :ns], x[:, ns:ns + np_], x[:, ns + np_:]

        pools = (self.sample_pool, self.predicate_pool, self.join_pool) if self.pool == "attn" else (masked_mean,) * 3
        parts = [fn(h, m) for fn, h, m in zip(pools, (hs, hp, hj), (sample_mask, predicate_mask, join_mask))]
        if self.query_mlp is not None:
            if query_feats is None:
                raise ValueError("StructuralAttentionMSCN configured with query_feats > 0 requires query_feats tensor.")
            parts.append(self.query_mlp(query_feats))
        out = self.out(torch.cat(parts, 1))
        return torch.sigmoid(out) if self.output_act == "sigmoid" else out
