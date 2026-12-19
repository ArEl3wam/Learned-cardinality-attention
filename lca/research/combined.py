"""Unified, independently configurable combined architecture (Branch 08).

Integrates all five research enhancements cleanly into a single modular system:
  1. Structural features (`use_structural_features`, Branch 04)
  2. Pairwise statistical join fanout (`use_pairwise_fanout`, Branch 03)
  3. Log-space residual learning (`use_residual_learning`, Branch 07)
  4. Nested adaptive sampling (`use_adaptive_sampling`, Branch 05)
  5. Relational SQL self-attention (`use_relational_attention`, Branch 06)

Key properties:
  - Every enhancement is independently toggleable via `CombinedConfig`.
  - Disabling all enhancements restores exact baseline `MSCN` / `AttentionMSCN`
    architecture, parameter count, parameter names, and forward behavior.
  - When BOTH `use_adaptive_sampling` and `use_residual_learning` (or
    `use_pairwise_fanout`) are enabled, the statistical estimator C_base uses the
    adaptively refined per-table match counts and sample sizes (1k / 10k / 100k),
    eliminating false empty-bitmap fallbacks on resolved rare predicates.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from lca.data import Schema, _encode, _pad
from lca.db.bitmaps import generate_bitmaps_for_parsed, unnormalize_cardinality
from lca.db.dataset import SampleFingerprintMismatchError, schema_from_dict, schema_to_dict
from lca.db.parser import ParsedQuery, Predicate, parse_sql
from lca.db.samples import SampleStore
from lca.models.attention import AttentionPool
from lca.models.mscn import masked_mean, mlp
from lca.research.adaptive_sampling import (
    ADAPTIVE_TABLE_FEAT_DIM,
    AdaptiveNormalizer,
    NestedSampleStore,
    evaluate_adaptive_query,
    fit_adaptive_normalizer,
)
from lca.research.fanout import JoinStatistics, StatisticalFanoutEstimator
from lca.research.relational_attention import (
    NUM_RELATIONS,
    RelationalTransformerLayer,
    build_relation_batch,
)
from lca.research.residual import (
    StatContextNormalizer,
    build_stat_context_features,
    compute_residual_loss,
    compute_residual_target,
    fit_stat_context_normalizer,
    invert_residual_prediction,
    residual_qerrors,
)
from lca.research.structural_features import (
    ALL_FEATURE_GROUPS,
    StructuralNormalizer,
    extract_raw_structural_features,
    fit_structural_normalizer,
)

TOKEN_STRUCT_GROUPS: tuple[str, ...] = ("table_struct", "pred_struct")


@dataclass(frozen=True)
class CombinedConfig:
    """Explicit boolean toggles and sub-options for all five research enhancements."""

    model: str = "attn"                              # "attn" | "mscn"
    base_experiment: str = "attn-stable"             # "attn-stable" | "mscn-stable" | "mscn-matched"
    use_structural_features: bool = False
    structural_groups: tuple[str, ...] = TOKEN_STRUCT_GROUPS
    use_pairwise_fanout: bool = False
    use_residual_learning: bool = False
    residual_loss: str = "huber"                     # "huber" | "logmse" | "qerror" | "l1"
    huber_delta: float = 1.0
    stat_context_mode: str = "full"                  # "full" | "reliability" | "none"
    use_adaptive_sampling: bool = False
    adaptive_threshold: int = 0
    adaptive_max_tier: int = 100_000
    use_relational_attention: bool = False
    rel_mode: str = "bias"                           # "none" | "bias" | "hard_mask" | "hard_mask_bias"
    empty_alpha: float = 0.5

    def __post_init__(self) -> None:
        if self.model not in ("attn", "mscn"):
            raise ValueError(f"Unsupported model backbone: {self.model!r}")
        if self.model == "mscn" and self.use_relational_attention:
            raise ValueError("use_relational_attention=True is only valid for model='attn'.")
        if self.rel_mode not in ("none", "bias", "hard_mask", "hard_mask_bias"):
            raise ValueError(f"Unsupported rel_mode: {self.rel_mode!r}")
        if self.stat_context_mode not in ("full", "reliability", "none"):
            raise ValueError(f"Unsupported stat_context_mode: {self.stat_context_mode!r}")
        if self.residual_loss not in ("huber", "logmse", "qerror", "l1"):
            raise ValueError(f"Unsupported residual_loss: {self.residual_loss!r}")
        unknown = set(self.structural_groups) - set(ALL_FEATURE_GROUPS)
        if unknown:
            raise ValueError(f"Unknown structural_groups: {unknown}")

    @property
    def effective_rel_mode(self) -> str:
        if self.use_relational_attention and self.model == "attn":
            return self.rel_mode
        return "none"

    @property
    def needs_stat_estimator(self) -> bool:
        return bool(self.use_residual_learning or self.use_pairwise_fanout)

    @property
    def effective_stat_mode(self) -> str:
        return "pairwise" if self.use_pairwise_fanout else "independence"

    @property
    def effective_stat_context_mode(self) -> str:
        if not self.needs_stat_estimator:
            return "none"
        return self.stat_context_mode

    @property
    def effective_structural_groups(self) -> tuple[str, ...]:
        if not self.use_structural_features:
            return ()
        return tuple(self.structural_groups)

    @property
    def is_pure_baseline(self) -> bool:
        return not (
            self.use_structural_features
            or self.use_pairwise_fanout
            or self.use_residual_learning
            or self.use_adaptive_sampling
            or self.use_relational_attention
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["structural_groups"] = list(self.structural_groups)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CombinedConfig":
        dd = dict(d)
        if "structural_groups" in dd:
            dd["structural_groups"] = tuple(dd["structural_groups"])
        return cls(**dd)


def extract_adaptive_detailed(
    tables_list: Sequence[Sequence[str]],
    preds_list: Sequence[Sequence[Predicate | Sequence[str]]],
    nested_store: NestedSampleStore,
    *,
    threshold: int = 0,
    max_tier: int = 100_000,
) -> tuple[list[np.ndarray], list[np.ndarray], list[list[int]], list[list[int]], dict[str, Any]]:
    """Run nested adaptive sampling returning 1k bitmaps, 8-dim table features, refined counts, and sizes used."""
    slice_cache: dict[tuple[str, str, float, int, int], np.ndarray] = {}
    bms: list[np.ndarray] = []
    feats: list[np.ndarray] = []
    ref_counts_all: list[list[int]] = []
    sizes_used_all: list[list[int]] = []

    tier_counts = {t: 0 for t in nested_store.tiers if t <= max_tier}
    base_empty = 0
    resolved_empty = 0
    still_empty = 0

    for qt, qp in zip(tables_list, preds_list):
        ev = evaluate_adaptive_query(
            qt, qp, nested_store, threshold=threshold, max_tier=max_tier, slice_cache=slice_cache
        )
        bms.append(ev.base_bitmaps)
        feats.append(ev.table_features)
        ref_counts_all.append(ev.refined_counts)
        sizes_used_all.append(ev.sample_sizes_used)
        for c0, cr, n_u in zip(ev.base_counts, ev.refined_counts, ev.sample_sizes_used):
            tier_counts[n_u] = tier_counts.get(n_u, 0) + 1
            if c0 == 0:
                base_empty += 1
                if cr > 0:
                    resolved_empty += 1
                else:
                    still_empty += 1

    stats_out = {
        "threshold": int(threshold),
        "max_tier": int(max_tier),
        "tier_usage_table_instances": {str(k): v for k, v in sorted(tier_counts.items())},
        "base_empty_table_instances": base_empty,
        "resolved_empty_table_instances": resolved_empty,
        "still_empty_table_instances": still_empty,
        "empty_resolution_rate": round(resolved_empty / max(1, base_empty), 4),
    }
    return bms, feats, ref_counts_all, sizes_used_all, stats_out


def estimate_stat_batch_flexible(
    stat_est: StatisticalFanoutEstimator,
    tables_list: Sequence[Sequence[str]],
    bitmaps_list: Sequence[np.ndarray],
    *,
    refined_counts_list: Sequence[Sequence[int]] | None = None,
    sample_sizes_list: Sequence[Sequence[int]] | None = None,
) -> dict[str, np.ndarray]:
    """Compute statistical fanout estimates using either base 1k bitmaps or adaptively refined counts."""
    if refined_counts_list is None or sample_sizes_list is None:
        return stat_est.estimate_batch(tables_list, bitmaps_list)

    n = len(tables_list)
    cards = np.empty(n, dtype=np.float64)
    log_cards = np.empty(n, dtype=np.float64)
    log_j_arr = np.empty(n, dtype=np.float64)
    log_sel_arr = np.empty(n, dtype=np.float64)
    empty_cnt_arr = np.empty(n, dtype=np.int32)
    has_empty_arr = np.empty(n, dtype=np.bool_)

    for i, (qt, rc, ss) in enumerate(zip(tables_list, refined_counts_list, sample_sizes_list)):
        est = stat_est.estimate_from_counts(qt, rc, sample_sizes=ss)
        cards[i] = est.cardinality
        log_cards[i] = est.log_cardinality
        log_j_arr[i] = est.log_unfiltered_join
        log_sel_arr[i] = est.log_selectivity_product
        empty_cnt_arr[i] = est.num_empty_bitmaps
        has_empty_arr[i] = est.used_empty_fallback

    return {
        "cardinality": cards,
        "log_cardinality": log_cards,
        "log_unfiltered_join": log_j_arr,
        "log_selectivity_product": log_sel_arr,
        "num_empty_bitmaps": empty_cnt_arr,
        "used_empty_fallback": has_empty_arr,
    }


def _normalize_pred_join_inputs(
    joins_list: Sequence[Sequence[str]],
    preds_list: Sequence[Sequence[Predicate | Sequence[str]]],
) -> tuple[list[list[str]], list[list[list[str]]]]:
    j_for_enc = [list(qj) if (len(qj) > 0 and list(qj) != [""]) else [""] for qj in joins_list]
    p_for_enc: list[list[list[str]]] = []
    for qp in preds_list:
        trips = []
        for p in qp:
            if isinstance(p, Predicate):
                trips.append(p.as_triplet())
            elif len(p) == 3 and p[0]:
                trips.append([str(p[0]), str(p[1]), str(p[2])])
        p_for_enc.append(trips if trips else [[""]])
    return j_for_enc, p_for_enc


class CombinedMSCN(nn.Module):
    """Configurable MSCN supporting structural features, adaptive sampling, and residual fanout.

    When `query_feats == 0`, `stat_feats == 0`, and base feature dims are used, this module has
    exact layer structure, parameter names, and numerical behavior identical to `lca.models.MSCN`.
    """

    def __init__(
        self,
        sample_feats: int,
        predicate_feats: int,
        join_feats: int,
        *,
        query_feats: int = 0,
        stat_feats: int = 0,
        hid: int = 256,
        query_hid: int = 64,
        stat_hid: int = 32,
        dropout: float = 0.1,
        output_act: str = "sigmoid",
        zero_init_out: bool = False,
        **_,
    ) -> None:
        super().__init__()
        self.output_act = output_act
        self.query_feats = int(query_feats)
        self.stat_feats = int(stat_feats)
        self.rel_mode = "none"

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

        if self.stat_feats > 0:
            self.stat_mlp = nn.Sequential(
                nn.Linear(self.stat_feats, stat_hid),
                nn.ReLU(),
                nn.Linear(stat_hid, stat_hid),
                nn.ReLU(),
            )
            out_in += stat_hid
        else:
            self.stat_mlp = None

        self.out = nn.Sequential(nn.Linear(out_in, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))
        if zero_init_out:
            nn.init.zeros_(self.out[-1].bias)

    def _unpack_extras(
        self,
        extras: tuple[torch.Tensor, ...],
        query_feats: torch.Tensor | None,
        stat_ctx: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        idx = 0
        if self.query_mlp is not None and query_feats is None:
            if idx >= len(extras):
                raise ValueError("CombinedMSCN requires query_feats tensor.")
            query_feats = extras[idx]
            idx += 1
        if self.stat_mlp is not None and stat_ctx is None:
            if idx >= len(extras):
                raise ValueError("CombinedMSCN requires stat_ctx tensor.")
            stat_ctx = extras[idx]
            idx += 1
        return query_feats, stat_ctx

    def forward(
        self,
        samples: torch.Tensor,
        predicates: torch.Tensor,
        joins: torch.Tensor,
        sample_mask: torch.Tensor,
        predicate_mask: torch.Tensor,
        join_mask: torch.Tensor,
        *extras: torch.Tensor,
        query_feats: torch.Tensor | None = None,
        stat_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query_feats, stat_ctx = self._unpack_extras(extras, query_feats, stat_ctx)
        parts = [
            masked_mean(self.sample_mlp(samples), sample_mask),
            masked_mean(self.predicate_mlp(predicates), predicate_mask),
            masked_mean(self.join_mlp(joins), join_mask),
        ]
        if self.query_mlp is not None:
            parts.append(self.query_mlp(query_feats))
        if self.stat_mlp is not None:
            parts.append(self.stat_mlp(stat_ctx))
        out = self.out(torch.cat(parts, 1))
        return torch.sigmoid(out) if self.output_act == "sigmoid" else out


class CombinedAttentionMSCN(nn.Module):
    """Configurable AttentionMSCN supporting all five enhancements independently.

    When `rel_mode == 'none'`, `query_feats == 0`, `stat_feats == 0`, and base feature dims
    are used, this module has exact layer structure, parameter names, and bit-for-bit forward
    compatibility with `lca.models.AttentionMSCN`.
    """

    def __init__(
        self,
        sample_feats: int,
        predicate_feats: int,
        join_feats: int,
        *,
        query_feats: int = 0,
        stat_feats: int = 0,
        hid: int = 256,
        query_hid: int = 64,
        stat_hid: int = 32,
        layers: int = 1,
        heads: int = 4,
        dropout: float = 0.1,
        scope: str = "all",
        pool: str = "mean",
        output_act: str = "sigmoid",
        rel_mode: str = "none",
        num_relations: int = NUM_RELATIONS,
        zero_init_out: bool = False,
        **_,
    ) -> None:
        super().__init__()
        self.scope = scope
        self.pool = pool
        self.output_act = output_act
        self.query_feats = int(query_feats)
        self.stat_feats = int(stat_feats)
        self.rel_mode = rel_mode

        self.sample_mlp = mlp(sample_feats, hid)
        self.predicate_mlp = mlp(predicate_feats, hid)
        self.join_mlp = mlp(join_feats, hid)
        self.type_emb = nn.Embedding(3, hid)

        if rel_mode == "none":
            layer = nn.TransformerEncoderLayer(
                hid, heads, dim_feedforward=hid * 2, dropout=dropout, batch_first=True, norm_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
            self.rel_layers = None
        else:
            self.encoder = None
            self.rel_layers = nn.ModuleList([
                RelationalTransformerLayer(
                    hid, heads, dropout=dropout, num_relations=num_relations, rel_mode=rel_mode
                )
                for _ in range(layers)
            ])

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

        if self.stat_feats > 0:
            self.stat_mlp = nn.Sequential(
                nn.Linear(self.stat_feats, stat_hid),
                nn.ReLU(),
                nn.Linear(stat_hid, stat_hid),
                nn.ReLU(),
            )
            out_in += stat_hid
        else:
            self.stat_mlp = None

        self.out = nn.Sequential(nn.Linear(out_in, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))
        if zero_init_out:
            nn.init.zeros_(self.out[-1].bias)

    def _encode_tokens(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        hs = self.sample_mlp(samples) + self.type_emb.weight[0]
        hp = self.predicate_mlp(predicates) + self.type_emb.weight[1]
        hj = self.join_mlp(joins) + self.type_emb.weight[2]
        if self.scope == "predicates" and self.rel_mode == "none":
            return (hs, hp, hj), hp, (predicate_mask.squeeze(-1) == 0)
        x = torch.cat((hs, hp, hj), 1)
        mask = torch.cat((sample_mask, predicate_mask, join_mask), 1)
        return (hs, hp, hj), x, (mask.squeeze(-1) == 0)

    def _unpack_extras(
        self,
        extras: tuple[torch.Tensor, ...],
        query_feats: torch.Tensor | None,
        stat_ctx: torch.Tensor | None,
        rel_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        idx = 0
        if self.query_mlp is not None and query_feats is None:
            if idx >= len(extras):
                raise ValueError("CombinedAttentionMSCN requires query_feats tensor.")
            query_feats = extras[idx]
            idx += 1
        if self.stat_mlp is not None and stat_ctx is None:
            if idx >= len(extras):
                raise ValueError("CombinedAttentionMSCN requires stat_ctx tensor.")
            stat_ctx = extras[idx]
            idx += 1
        if self.rel_mode != "none" and rel_ids is None:
            if idx >= len(extras):
                raise ValueError("CombinedAttentionMSCN requires rel_ids tensor when rel_mode != 'none'.")
            rel_ids = extras[idx]
            idx += 1
        return query_feats, stat_ctx, rel_ids

    def forward(
        self,
        samples: torch.Tensor,
        predicates: torch.Tensor,
        joins: torch.Tensor,
        sample_mask: torch.Tensor,
        predicate_mask: torch.Tensor,
        join_mask: torch.Tensor,
        *extras: torch.Tensor,
        query_feats: torch.Tensor | None = None,
        stat_ctx: torch.Tensor | None = None,
        rel_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query_feats, stat_ctx, rel_ids = self._unpack_extras(extras, query_feats, stat_ctx, rel_ids)
        (hs, hp, hj), x, pad_mask = self._encode_tokens(
            samples, predicates, joins, sample_mask, predicate_mask, join_mask
        )
        if self.encoder is not None:
            x = self.encoder(x, src_key_padding_mask=pad_mask)
        else:
            for layer in self.rel_layers:
                x, _ = layer(x, pad_mask, rel_ids, return_weights=False)

        if self.scope == "predicates" and self.rel_mode == "none":
            hp = x
        else:
            ns, np_ = hs.shape[1], hp.shape[1]
            hs, hp, hj = x[:, :ns], x[:, ns:ns + np_], x[:, ns + np_:]

        pools = (self.sample_pool, self.predicate_pool, self.join_pool) if self.pool == "attn" else (masked_mean,) * 3
        parts = [fn(h, m) for fn, h, m in zip(pools, (hs, hp, hj), (sample_mask, predicate_mask, join_mask))]
        if self.query_mlp is not None:
            parts.append(self.query_mlp(query_feats))
        if self.stat_mlp is not None:
            parts.append(self.stat_mlp(stat_ctx))
        out = self.out(torch.cat(parts, 1))
        return torch.sigmoid(out) if self.output_act == "sigmoid" else out

    @torch.no_grad()
    def extract_attention(
        self,
        samples: torch.Tensor,
        predicates: torch.Tensor,
        joins: torch.Tensor,
        sample_mask: torch.Tensor,
        predicate_mask: torch.Tensor,
        join_mask: torch.Tensor,
        rel_ids: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Extract per-layer attention maps [B, heads, L, L] for both standard and relational encoders."""
        _, x, pad_mask = self._encode_tokens(
            samples, predicates, joins, sample_mask, predicate_mask, join_mask
        )
        weights: list[torch.Tensor] = []
        if self.rel_layers is not None:
            for layer in self.rel_layers:
                x, w = layer(x, pad_mask, rel_ids, return_weights=True)
                weights.append(w.cpu())
            return weights

        for layer in self.encoder.layers:
            xn = layer.norm1(x)
            attn_out, w = layer.self_attn(
                xn, xn, xn,
                key_padding_mask=pad_mask,
                need_weights=True,
                average_attn_weights=False,
            )
            weights.append(w.detach().cpu())
            x = x + layer.dropout1(attn_out)
            x = x + layer._ff_block(layer.norm2(x))
        return weights


def build_combined_model(
    base_feats: tuple[int, int, int],
    comb_cfg: CombinedConfig,
    base_cfg: dict[str, Any],
    *,
    struct_norm: StructuralNormalizer | None = None,
    adapt_norm: AdaptiveNormalizer | None = None,
    stat_norm: StatContextNormalizer | None = None,
) -> nn.Module:
    """Instantiate CombinedMSCN or CombinedAttentionMSCN matching the active toggles."""
    s_dim, p_dim, j_dim = base_feats
    if comb_cfg.use_structural_features and struct_norm is not None:
        s_dim += struct_norm.table_dim
        p_dim += struct_norm.pred_dim
    if comb_cfg.use_adaptive_sampling:
        s_dim += adapt_norm.dim if adapt_norm is not None else ADAPTIVE_TABLE_FEAT_DIM

    q_dim = struct_norm.query_dim if (comb_cfg.use_structural_features and struct_norm is not None) else 0
    st_dim = stat_norm.dim if (comb_cfg.effective_stat_context_mode != "none" and stat_norm is not None) else 0

    output_act = "none" if comb_cfg.use_residual_learning else str(base_cfg.get("output_act", "sigmoid"))
    zero_init = bool(comb_cfg.use_residual_learning)

    kwargs = dict(base_cfg)
    kwargs["output_act"] = output_act

    if comb_cfg.model == "attn":
        return CombinedAttentionMSCN(
            s_dim,
            p_dim,
            j_dim,
            query_feats=q_dim,
            stat_feats=st_dim,
            rel_mode=comb_cfg.effective_rel_mode,
            zero_init_out=zero_init,
            **kwargs,
        )
    return CombinedMSCN(
        s_dim,
        p_dim,
        j_dim,
        query_feats=q_dim,
        stat_feats=st_dim,
        zero_init_out=zero_init,
        **kwargs,
    )


def encode_combined_batch(
    tables_list: Sequence[Sequence[str]],
    joins_list: Sequence[Sequence[str]],
    preds_list: Sequence[Sequence[Predicate | Sequence[str]]],
    schema: Schema,
    sample_store: SampleStore,
    comb_cfg: CombinedConfig,
    *,
    nested_store: NestedSampleStore | None = None,
    struct_norm: StructuralNormalizer | None = None,
    adapt_norm: AdaptiveNormalizer | None = None,
    stat_norm: StatContextNormalizer | None = None,
    join_stats: JoinStatistics | None = None,
    bitmaps_list: Sequence[np.ndarray] | None = None,
    pre_adaptive: tuple[list[np.ndarray], list[list[int]], list[list[int]]] | None = None,
    pre_struct_raw: tuple[np.ndarray | None, list[np.ndarray] | None, list[np.ndarray] | None] | None = None,
    pre_stat_batch: dict[str, np.ndarray] | None = None,
    max_tables: int | None = None,
    max_preds: int | None = None,
    max_joins: int | None = None,
) -> tuple[tuple[torch.Tensor, ...], dict[str, Any]]:
    """Build exact input tensor tuple for a `CombinedConfig` plus auxiliary statistical & timing info."""
    timings_ms: dict[str, float] = {}

    # 1. Base 1k bitmaps + optional adaptive refinement
    t0 = time.perf_counter()
    adapt_feats: list[np.ndarray] | None = None
    ref_counts_list: list[list[int]] | None = None
    sizes_used_list: list[list[int]] | None = None
    adaptive_stats: dict[str, Any] | None = None

    if comb_cfg.use_adaptive_sampling:
        if pre_adaptive is not None:
            adapt_feats, ref_counts_list, sizes_used_list = pre_adaptive
            if bitmaps_list is None:
                raise ValueError("bitmaps_list must be provided when pre_adaptive is passed.")
        else:
            if nested_store is None:
                raise ValueError("nested_store is required when use_adaptive_sampling=True.")
            bms_a, adapt_feats, ref_counts_list, sizes_used_list, adaptive_stats = extract_adaptive_detailed(
                tables_list,
                preds_list,
                nested_store,
                threshold=comb_cfg.adaptive_threshold,
                max_tier=comb_cfg.adaptive_max_tier,
            )
            if bitmaps_list is None:
                bitmaps_list = bms_a
    else:
        if bitmaps_list is None:
            raise ValueError("bitmaps_list is required when use_adaptive_sampling=False.")
    timings_ms["adaptive"] = (time.perf_counter() - t0) * 1000.0

    # 2. Structural features (on 1k base bitmaps, orthogonal to adaptive refinement)
    t1 = time.perf_counter()
    q_raw, t_raw, p_raw = None, None, None
    j_for_enc, p_for_enc = _normalize_pred_join_inputs(joins_list, preds_list)
    if comb_cfg.use_structural_features:
        if pre_struct_raw is not None:
            q_raw, t_raw, p_raw = pre_struct_raw
        else:
            q_raw, t_raw, p_raw = extract_raw_structural_features(
                tables_list,
                j_for_enc,
                preds_list,
                bitmaps_list,
                sample_store,
                groups=comb_cfg.effective_structural_groups,
            )
    timings_ms["struct"] = (time.perf_counter() - t1) * 1000.0

    # 3. Statistical join fanout (uses refined adaptive counts when adaptive sampling is active!)
    t2 = time.perf_counter()
    stat_batch: dict[str, np.ndarray] | None = None
    if comb_cfg.needs_stat_estimator:
        if pre_stat_batch is not None:
            stat_batch = pre_stat_batch
        else:
            if join_stats is None:
                raise ValueError("join_stats is required when residual learning or pairwise fanout is enabled.")
            stat_est = StatisticalFanoutEstimator(
                join_stats, mode=comb_cfg.effective_stat_mode, empty_alpha=comb_cfg.empty_alpha
            )
            stat_batch = estimate_stat_batch_flexible(
                stat_est,
                tables_list,
                bitmaps_list,
                refined_counts_list=ref_counts_list,
                sample_sizes_list=sizes_used_list,
            )
    timings_ms["stat"] = (time.perf_counter() - t2) * 1000.0

    # 4. Base token encoding + clean concatenation of active token augmentations
    t3 = time.perf_counter()
    s_enc, p_enc, j_enc = _encode(tables_list, bitmaps_list, p_for_enc, j_for_enc, schema)

    if comb_cfg.use_structural_features and t_raw is not None and struct_norm is not None and struct_norm.table_mean is not None:
        s_enc = [
            [np.hstack((sv, tv)) for sv, tv in zip(s_q, (t_q - struct_norm.table_mean) / struct_norm.table_std)]
            for s_q, t_q in zip(s_enc, t_raw)
        ]

    if comb_cfg.use_adaptive_sampling and adapt_feats is not None and adapt_norm is not None:
        s_enc = [
            [np.hstack((sv, av)) for sv, av in zip(s_q, (af_q - adapt_norm.mean) / adapt_norm.std)]
            for s_q, af_q in zip(s_enc, adapt_feats)
        ]

    if comb_cfg.use_structural_features and p_raw is not None and struct_norm is not None and struct_norm.pred_mean is not None:
        p_aug = []
        z = np.zeros(struct_norm.pred_dim, dtype=np.float32)
        for p_q, pr_q, raw_trips in zip(p_enc, p_raw, p_for_enc):
            if raw_trips == [[""]]:
                p_aug.append([np.hstack((pv, z)) for pv in p_q])
            else:
                p_norm = (pr_q - struct_norm.pred_mean) / struct_norm.pred_std
                p_aug.append([np.hstack((pv, rv)) for pv, rv in zip(p_q, p_norm)])
        p_enc = p_aug

    mt = max_tables if max_tables is not None else max(len(x) for x in s_enc)
    mp = max_preds if max_preds is not None else max(len(x) for x in p_enc)
    mj = max_joins if max_joins is not None else max(len(x) for x in j_enc)

    s_t, s_m = _pad(s_enc, mt)
    p_t, p_m = _pad(p_enc, mp)
    j_t, j_m = _pad(j_enc, mj)

    tensors: list[torch.Tensor] = [s_t, p_t, j_t, s_m, p_m, j_m]

    if comb_cfg.use_structural_features and q_raw is not None and struct_norm is not None and struct_norm.query_mean is not None:
        q_norm = ((q_raw - struct_norm.query_mean) / struct_norm.query_std).astype(np.float32)
        tensors.append(torch.from_numpy(q_norm))

    if comb_cfg.effective_stat_context_mode != "none" and stat_batch is not None and stat_norm is not None:
        st_raw = build_stat_context_features(stat_batch, tables_list, mode=comb_cfg.effective_stat_context_mode)
        tensors.append(torch.from_numpy(stat_norm.transform(st_raw)))

    timings_ms["encode"] = (time.perf_counter() - t3) * 1000.0

    # 5. Optional relational attention matrix
    t4 = time.perf_counter()
    if comb_cfg.effective_rel_mode != "none":
        rel_t = build_relation_batch(tables_list, preds_list, joins_list, mt, mp, mj)
        tensors.append(rel_t)
    timings_ms["rel"] = (time.perf_counter() - t4) * 1000.0

    aux = {
        "stat_batch": stat_batch,
        "log_c_base": stat_batch["log_cardinality"] if stat_batch is not None else None,
        "adaptive_stats": adaptive_stats,
        "base_bitmaps": bitmaps_list,
        "timings_ms": timings_ms,
        "max_dims": (mt, mp, mj),
    }
    return tuple(tensors), aux


def load_combined_checkpoint(
    ckpt_path: Path,
    sample_store: SampleStore,
    device: torch.device,
    *,
    nested_store: NestedSampleStore | None = None,
) -> dict[str, Any]:
    """Load and fingerprint-verify a saved combined-architecture checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("sample_fingerprint") != sample_store.fingerprint:
        raise SampleFingerprintMismatchError(f"Base sample fingerprint mismatch for {ckpt_path}.")

    comb_cfg = CombinedConfig.from_dict(ckpt["combined_config"])
    if comb_cfg.use_adaptive_sampling and nested_store is not None:
        if ckpt.get("nested_sample_fingerprint") != nested_store.fingerprint:
            raise SampleFingerprintMismatchError(f"Nested sample fingerprint mismatch for {ckpt_path}.")

    schema = schema_from_dict(ckpt["schema"])
    struct_norm = (
        StructuralNormalizer.from_dict(ckpt["structural_normalizer"])
        if ckpt.get("structural_normalizer") is not None
        else None
    )
    adapt_norm = (
        AdaptiveNormalizer.from_dict(ckpt["adaptive_normalizer"])
        if ckpt.get("adaptive_normalizer") is not None
        else None
    )
    stat_norm = (
        StatContextNormalizer.from_dict(ckpt["stat_context_normalizer"])
        if ckpt.get("stat_context_normalizer") is not None
        else None
    )
    join_stats = (
        JoinStatistics.from_dict(ckpt["join_statistics"])
        if ckpt.get("join_statistics") is not None
        else None
    )

    model = build_combined_model(
        schema.feats,
        comb_cfg,
        ckpt["config"],
        struct_norm=struct_norm,
        adapt_norm=adapt_norm,
        stat_norm=stat_norm,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    return {
        "model": model,
        "schema": schema,
        "combined_config": comb_cfg,
        "config": ckpt["config"],
        "struct_norm": struct_norm,
        "adapt_norm": adapt_norm,
        "stat_norm": stat_norm,
        "join_stats": join_stats,
        "meta": {k: v for k, v in ckpt.items() if k != "model_state"},
    }


@torch.no_grad()
def predict_combined_loaded(
    bundle: dict[str, Any],
    parsed_list: Sequence[ParsedQuery],
    sample_store: SampleStore,
    device: torch.device,
    *,
    nested_store: NestedSampleStore | None = None,
    bitmaps_list: Sequence[np.ndarray] | None = None,
    batch_size: int = 512,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run batched inference for a loaded combined model bundle on parsed SQL queries."""
    comb_cfg: CombinedConfig = bundle["combined_config"]
    schema: Schema = bundle["schema"]
    model: nn.Module = bundle["model"]

    tables_list = [pq.tables for pq in parsed_list]
    joins_list = [pq.joins for pq in parsed_list]
    preds_list = [pq.predicates for pq in parsed_list]

    if bitmaps_list is None and not comb_cfg.use_adaptive_sampling:
        bitmaps_list = [generate_bitmaps_for_parsed(pq, sample_store) for pq in parsed_list]

    tensors_cpu, aux = encode_combined_batch(
        tables_list,
        joins_list,
        preds_list,
        schema,
        sample_store,
        comb_cfg,
        nested_store=nested_store,
        struct_norm=bundle["struct_norm"],
        adapt_norm=bundle["adapt_norm"],
        stat_norm=bundle["stat_norm"],
        join_stats=bundle["join_stats"],
        bitmaps_list=bitmaps_list,
    )

    t_inf = time.perf_counter()
    model.eval()
    n = tensors_cpu[0].size(0)
    outs = []
    for start in range(0, n, batch_size):
        end = start + batch_size
        batch = tuple(t[start:end].to(device) for t in tensors_cpu)
        outs.append(model(*batch).view(-1).cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()
    raw_out = torch.cat(outs).numpy()
    aux["timings_ms"]["infer"] = (time.perf_counter() - t_inf) * 1000.0
    aux["raw_output"] = raw_out

    if comb_cfg.use_residual_learning:
        pred_cards = invert_residual_prediction(raw_out, aux["log_c_base"])
    else:
        pred_cards = unnormalize_cardinality(raw_out, schema.min_val, schema.max_val)

    return pred_cards, aux


def predict_combined_sql(
    sql: str,
    bundle: dict[str, Any],
    sample_store: SampleStore,
    device: torch.device,
    *,
    nested_store: NestedSampleStore | None = None,
) -> tuple[float, dict[str, Any]]:
    """End-to-end single-SQL cardinality prediction using a loaded combined checkpoint bundle."""
    t_parse = time.perf_counter()
    pq = parse_sql(sql)
    parse_ms = (time.perf_counter() - t_parse) * 1000.0
    cards, aux = predict_combined_loaded(
        bundle, [pq], sample_store, device, nested_store=nested_store, batch_size=1
    )
    aux["timings_ms"]["parse"] = parse_ms
    return float(cards[0]), aux
