"""Log-space residual cardinality estimation over statistical join fanout (Branch 07).

Formulation:
    log(C_pred) = log(max(C_base, 1)) + f_theta(X)
    residual_target = log(C_actual) - log(max(C_base, 1))

where C_base is the pairwise statistical join fanout estimate from Branch 03
(lca.research.fanout) and f_theta(X) is an unrestricted linear-output neural
residual network (MSCN or AttentionMSCN) receiving identical statistical context
and empty-bitmap reliability indicators.

Deliberately excludes adaptive sampling and relational attention (integrated in Branch 08).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lca.models.attention import AttentionPool
from lca.models.mscn import masked_mean, mlp


def compute_residual_target(actual_cards: np.ndarray, log_c_base: np.ndarray) -> np.ndarray:
    """Exact log-space residual target: log(max(actual, 1)) - max(log_c_base, 0)."""
    log_actual = np.log(np.maximum(np.asarray(actual_cards, dtype=np.float64), 1.0))
    base = np.maximum(np.asarray(log_c_base, dtype=np.float64), 0.0)
    return (log_actual - base).astype(np.float32)


def invert_residual_prediction(
    pred_residual: np.ndarray,
    log_c_base: np.ndarray,
    *,
    max_log_card: float = 40.0,
) -> np.ndarray:
    """Invert log-space residual back to predicted cardinality without artificial train_max clipping.

    `max_log_card = 40.0` (~2.35e17) guards only against float64 exp overflow, well above the
    largest possible 5-way IMDb join (~6.7e11, log ~ 27.2).
    """
    base = np.maximum(np.asarray(log_c_base, dtype=np.float64), 0.0)
    res = np.asarray(pred_residual, dtype=np.float64)
    log_pred = np.clip(base + res, 0.0, max_log_card)
    return np.maximum(np.round(np.exp(log_pred)), 1.0)


def residual_qerrors(pred_residual: np.ndarray, log_c_base: np.ndarray, true_cards: np.ndarray) -> np.ndarray:
    pred = invert_residual_prediction(pred_residual, log_c_base)
    true = np.maximum(np.asarray(true_cards, dtype=np.float64), 1.0)
    return np.maximum(pred / true, true / pred)


def compute_residual_loss(cfg: dict[str, Any], pred_res: torch.Tensor, target_res: torch.Tensor, _scale: float = 1.0) -> torch.Tensor:
    """Losses directly in natural log-residual space (where |pred - target| == log Q-error)."""
    loss_name = cfg.get("residual_loss", "huber")
    pred_v = pred_res.view(-1)
    targ_v = target_res.view(-1)
    if loss_name == "logmse":
        return F.mse_loss(pred_v, targ_v)
    if loss_name == "huber":
        delta = float(cfg.get("huber_delta", 1.0))
        return F.huber_loss(pred_v, targ_v, delta=delta)
    if loss_name == "qerror":
        # Safe clamp at 15.0 (exp(15) ~ 3.27e6) avoids float32 gradient overflow on extreme outliers.
        diff = (pred_v - targ_v).abs().clamp(max=15.0)
        return torch.exp(diff).mean()
    if loss_name == "l1":
        return F.l1_loss(pred_v, targ_v)
    raise ValueError(f"Unsupported residual_loss: {loss_name!r}")


@dataclass
class StatContextNormalizer:
    """Train-only normalizer for statistical context features passed to residual networks."""

    mode: str  # "reliability" (3 in-distribution dims) | "full" (5 dims including log_c_base, log_j)
    mean: np.ndarray
    std: np.ndarray

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return ((raw - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "mean": self.mean.astype(np.float64).tolist(),
            "std": self.std.astype(np.float64).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StatContextNormalizer":
        return cls(
            mode=str(d["mode"]),
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
        )


def build_stat_context_features(
    stat_batch: dict[str, np.ndarray],
    tables_list: Sequence[Sequence[str]],
    *,
    mode: str = "reliability",
) -> np.ndarray:
    """Build statistical context & empty-bitmap reliability indicators for residual learning.

    Modes:
      - `reliability` (3 dims, strictly bounded/in-distribution even on 3-4 joins!):
          [used_empty_fallback, frac_empty_bitmaps, mean_log_selectivity_per_table]
      - `full` (5 dims):
          [used_empty_fallback, frac_empty_bitmaps, mean_log_selectivity_per_table,
           log_c_base, log_unfiltered_join]
    """
    n_tables = np.array([max(len(qt), 1) for qt in tables_list], dtype=np.float64)
    used_fb = stat_batch["used_empty_fallback"].astype(np.float64)
    frac_empty = stat_batch["num_empty_bitmaps"].astype(np.float64) / n_tables
    mean_log_sel = stat_batch["log_selectivity_product"].astype(np.float64) / n_tables

    if mode == "reliability":
        return np.stack([used_fb, frac_empty, mean_log_sel], axis=1).astype(np.float32)
    if mode == "full":
        log_c = stat_batch["log_cardinality"].astype(np.float64)
        log_j = stat_batch["log_unfiltered_join"].astype(np.float64)
        return np.stack([used_fb, frac_empty, mean_log_sel, log_c, log_j], axis=1).astype(np.float32)
    raise ValueError(f"Unsupported stat context mode: {mode!r}")


def fit_stat_context_normalizer(raw_train: np.ndarray, mode: str) -> StatContextNormalizer:
    mean = raw_train.mean(axis=0).astype(np.float32)
    std = np.maximum(raw_train.std(axis=0), 1e-6).astype(np.float32)
    return StatContextNormalizer(mode=mode, mean=mean, std=std)


class ResidualMSCN(nn.Module):
    """MSCN predicting an unrestricted log-space residual correction over C_base."""

    def __init__(
        self,
        sample_feats: int,
        predicate_feats: int,
        join_feats: int,
        *,
        stat_feats: int = 3,
        hid: int = 256,
        stat_hid: int = 32,
        dropout: float = 0.1,
        **_,
    ) -> None:
        super().__init__()
        self.stat_feats = int(stat_feats)
        self.sample_mlp = mlp(sample_feats, hid, dropout)
        self.predicate_mlp = mlp(predicate_feats, hid, dropout)
        self.join_mlp = mlp(join_feats, hid, dropout)
        out_in = hid * 3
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
        # Unrestricted linear output layer (NO sigmoid!) predicting f_theta(X) in log space
        self.out = nn.Sequential(nn.Linear(out_in, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))
        # Initialize final layer near zero so initial prediction starts close to C_base!
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask, stat_ctx=None):
        parts = [
            masked_mean(self.sample_mlp(samples), sample_mask),
            masked_mean(self.predicate_mlp(predicates), predicate_mask),
            masked_mean(self.join_mlp(joins), join_mask),
        ]
        if self.stat_mlp is not None:
            if stat_ctx is None:
                raise ValueError("ResidualMSCN requires stat_ctx when stat_feats > 0.")
            parts.append(self.stat_mlp(stat_ctx))
        return self.out(torch.cat(parts, 1))


class ResidualAttentionMSCN(nn.Module):
    """AttentionMSCN predicting an unrestricted log-space residual correction over C_base."""

    def __init__(
        self,
        sample_feats: int,
        predicate_feats: int,
        join_feats: int,
        *,
        stat_feats: int = 3,
        hid: int = 256,
        stat_hid: int = 32,
        layers: int = 1,
        heads: int = 4,
        dropout: float = 0.1,
        scope: str = "all",
        pool: str = "mean",
        **_,
    ) -> None:
        super().__init__()
        self.scope = scope
        self.pool = pool
        self.stat_feats = int(stat_feats)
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
        # Unrestricted linear output layer (NO sigmoid!) predicting f_theta(X) in log space
        self.out = nn.Sequential(nn.Linear(out_in, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))
        nn.init.zeros_(self.out[-1].bias)

    def _encode_tokens(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        hs = self.sample_mlp(samples) + self.type_emb.weight[0]
        hp = self.predicate_mlp(predicates) + self.type_emb.weight[1]
        hj = self.join_mlp(joins) + self.type_emb.weight[2]
        if self.scope == "predicates":
            return (hs, hp, hj), hp, (predicate_mask.squeeze(-1) == 0)
        x = torch.cat((hs, hp, hj), 1)
        mask = torch.cat((sample_mask, predicate_mask, join_mask), 1)
        return (hs, hp, hj), x, (mask.squeeze(-1) == 0)

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask, stat_ctx=None):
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
        if self.stat_mlp is not None:
            if stat_ctx is None:
                raise ValueError("ResidualAttentionMSCN requires stat_ctx when stat_feats > 0.")
            parts.append(self.stat_mlp(stat_ctx))
        return self.out(torch.cat(parts, 1))
