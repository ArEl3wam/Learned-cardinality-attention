"""Database-structure-aware relational self-attention (Branch 06).

Implements:
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + B) V

where B_{h, i, j} = bias_table[h, R_{i, j}] is a learnable per-head relational
bias indexed by the discrete SQL query graph relation R_{i, j} between token i
and token j (tables, predicates, joins). Also supports hard connectivity masking
(`rel_mode='hard_mask'`) as an ablation where UNRELATED token pairs receive -inf.

Preserves exact permutation invariance, padding mask correctness, variable query
sizes, and baseline backward compatibility (`rel_mode='none'`).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lca.db import ALIAS_TO_TABLE, TABLE_TO_ALIAS
from lca.db.parser import Predicate
from lca.models.attention import AttentionPool
from lca.models.mscn import masked_mean, mlp

# Discrete SQL query-graph relation vocabulary
REL_UNRELATED = 0
REL_SELF = 1
REL_PRED_TO_TABLE = 2
REL_TABLE_TO_PRED = 3
REL_JOIN_TO_TABLE = 4
REL_TABLE_TO_JOIN = 5
REL_SAME_TABLE_PREDS = 6
REL_TABLES_JOINED = 7
REL_JOINS_SHARE_TABLE = 8
REL_PRED_TO_ADJ_JOIN = 9
REL_JOIN_TO_ADJ_PRED = 10

NUM_RELATIONS = 11

RELATION_NAMES: tuple[str, ...] = (
    "UNRELATED",
    "SELF",
    "PRED_TO_TABLE",
    "TABLE_TO_PRED",
    "JOIN_TO_TABLE",
    "TABLE_TO_JOIN",
    "SAME_TABLE_PREDS",
    "TABLES_JOINED",
    "JOINS_SHARE_TABLE",
    "PRED_TO_ADJ_JOIN",
    "JOIN_TO_ADJ_PRED",
)


def _table_alias(tbl_str: str) -> str:
    s = tbl_str.strip().lower()
    if " " in s:
        base, alias = s.split(" ", 1)
        return TABLE_TO_ALIAS.get(base.strip(), alias.strip())
    if s in TABLE_TO_ALIAS:
        return TABLE_TO_ALIAS[s]
    if s in ALIAS_TO_TABLE:
        return s
    return s


def _join_aliases(join_str: str) -> tuple[str, str] | None:
    s = join_str.strip()
    if not s or "=" not in s:
        return None
    lhs, rhs = s.split("=", 1)
    a1 = lhs.strip().split(".", 1)[0].lower()
    a2 = rhs.strip().split(".", 1)[0].lower()
    return a1, a2


def _pred_alias(pred: Predicate | Sequence[str]) -> str | None:
    if isinstance(pred, Predicate):
        return pred.alias.lower()
    if len(pred) == 3 and pred[0]:
        return str(pred[0]).strip().split(".", 1)[0].lower()
    return None


def build_relation_matrix(
    tables: Sequence[str],
    predicates: Sequence[Predicate | Sequence[str]],
    joins: Sequence[str],
    max_tables: int,
    max_preds: int,
    max_joins: int,
) -> np.ndarray:
    """Build an [L, L] int64 relation-type matrix for one query, where L = max_tables + max_preds + max_joins.

    Token layout matches AttentionMSCN._encode_tokens:
      [0 .. max_tables-1]                   : table tokens
      [max_tables .. max_tables+max_preds-1]: predicate tokens
      [max_tables+max_preds .. L-1]         : join tokens
    """
    L = max_tables + max_preds + max_joins
    rel = np.full((L, L), REL_UNRELATED, dtype=np.int64)

    t_aliases = [_table_alias(t) for t in tables]
    n_t = len(t_aliases)

    # Predicates: handle empty sentinel [['']] (dummy slot at index 0)
    p_aliases: list[str | None] = []
    for p in predicates:
        p_aliases.append(_pred_alias(p))
    n_p = len(p_aliases)

    # Joins: handle empty sentinel [''] (dummy slot at index 0)
    j_pairs: list[tuple[str, str] | None] = []
    for j in joins:
        j_pairs.append(_join_aliases(j))
    n_j = len(j_pairs)

    p_off = max_tables
    j_off = max_tables + max_preds

    # 1. Self-relations for all valid (including dummy non-padded sentinel) tokens
    for ti in range(n_t):
        rel[ti, ti] = REL_SELF
    for pi in range(n_p):
        rel[p_off + pi, p_off + pi] = REL_SELF
    for ji in range(n_j):
        rel[j_off + ji, j_off + ji] = REL_SELF

    # Map alias -> table token index
    alias_to_tidx = {a: ti for ti, a in enumerate(t_aliases)}

    # 2. Predicate <-> Table and Predicate <-> Predicate (same table)
    for pi, pa in enumerate(p_aliases):
        if pa is None:
            continue
        p_tok = p_off + pi
        if pa in alias_to_tidx:
            t_tok = alias_to_tidx[pa]
            rel[p_tok, t_tok] = REL_PRED_TO_TABLE
            rel[t_tok, p_tok] = REL_TABLE_TO_PRED
        for pj in range(pi + 1, n_p):
            if p_aliases[pj] == pa:
                pj_tok = p_off + pj
                rel[p_tok, pj_tok] = REL_SAME_TABLE_PREDS
                rel[pj_tok, p_tok] = REL_SAME_TABLE_PREDS

    # 3. Join <-> Table, Table <-> Table (directly joined), Join <-> Join (shared table)
    for ji, jp in enumerate(j_pairs):
        if jp is None:
            continue
        a1, a2 = jp
        j_tok = j_off + ji
        t1 = alias_to_tidx.get(a1)
        t2 = alias_to_tidx.get(a2)
        if t1 is not None:
            rel[j_tok, t1] = REL_JOIN_TO_TABLE
            rel[t1, j_tok] = REL_TABLE_TO_JOIN
        if t2 is not None:
            rel[j_tok, t2] = REL_JOIN_TO_TABLE
            rel[t2, j_tok] = REL_TABLE_TO_JOIN
        if t1 is not None and t2 is not None and t1 != t2:
            rel[t1, t2] = REL_TABLES_JOINED
            rel[t2, t1] = REL_TABLES_JOINED

        # 4. Predicate <-> Adjacent Join (predicate's table participates in this join)
        for pi, pa in enumerate(p_aliases):
            if pa is not None and (pa == a1 or pa == a2):
                p_tok = p_off + pi
                rel[p_tok, j_tok] = REL_PRED_TO_ADJ_JOIN
                rel[j_tok, p_tok] = REL_JOIN_TO_ADJ_PRED

        # 5. Join <-> Join sharing a participating table
        for jj in range(ji + 1, n_j):
            jp2 = j_pairs[jj]
            if jp2 is not None and (a1 in jp2 or a2 in jp2):
                jj_tok = j_off + jj
                rel[j_tok, jj_tok] = REL_JOINS_SHARE_TABLE
                rel[jj_tok, j_tok] = REL_JOINS_SHARE_TABLE

    return rel


def build_relation_batch(
    tables_list: Sequence[Sequence[str]],
    preds_list: Sequence[Sequence[Predicate | Sequence[str]]],
    joins_list: Sequence[Sequence[str]],
    max_tables: int,
    max_preds: int,
    max_joins: int,
) -> torch.Tensor:
    """Build [B, L, L] int64 relation tensor for a batch of queries."""
    L = max_tables + max_preds + max_joins
    out = np.empty((len(tables_list), L, L), dtype=np.int64)
    for i, (qt, qp, qj) in enumerate(zip(tables_list, preds_list, joins_list)):
        j_norm = list(qj) if (len(qj) > 0 and list(qj) != [""]) else [""]
        p_norm = list(qp) if len(qp) > 0 else [[""]]
        out[i] = build_relation_matrix(qt, p_norm, j_norm, max_tables, max_preds, max_joins)
    return torch.from_numpy(out)


class RelationalSelfAttention(nn.Module):
    """Multi-head self-attention with optional learnable relational biases or hard connectivity mask."""

    def __init__(
        self,
        hid: int,
        heads: int,
        dropout: float = 0.1,
        num_relations: int = NUM_RELATIONS,
        rel_mode: str = "bias",
    ) -> None:
        super().__init__()
        if hid % heads != 0:
            raise ValueError(f"hid ({hid}) must be divisible by heads ({heads}).")
        if rel_mode not in ("none", "bias", "hard_mask", "hard_mask_bias"):
            raise ValueError(f"Invalid rel_mode: {rel_mode!r}")
        self.hid = hid
        self.heads = heads
        self.head_dim = hid // heads
        self.rel_mode = rel_mode
        self.qkv = nn.Linear(hid, 3 * hid)
        self.proj = nn.Linear(hid, hid)
        self.attn_drop = nn.Dropout(dropout)
        if rel_mode in ("bias", "hard_mask_bias"):
            # Initialized to zero so at epoch 0 the layer matches standard self-attention!
            self.rel_bias = nn.Parameter(torch.zeros(heads, num_relations))
        else:
            self.register_parameter("rel_bias", None)

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        rel_ids: torch.Tensor | None = None,
        *,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, L, d_k]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, L, L]

        if rel_ids is not None and self.rel_mode != "none":
            if self.rel_bias is not None:
                # self.rel_bias: [H, R], rel_ids: [B, L, L] -> bias: [B, H, L, L]
                # Index with F.embedding or gather cleanly:
                # bias_bllh = self.rel_bias.t()[rel_ids] -> [B, L, L, H] -> permute -> [B, H, L, L]
                bias = self.rel_bias.transpose(0, 1)[rel_ids].permute(0, 3, 1, 2)
                scores = scores + bias
            if self.rel_mode in ("hard_mask", "hard_mask_bias"):
                # Disallow attending to UNRELATED tokens (relation 0), always allowing SELF (1) & valid edges
                unrelated = (rel_ids == REL_UNRELATED).unsqueeze(1)  # [B, 1, L, L]
                # Guard: never mask out the diagonal for padded rows (to avoid NaN in softmax on padded query positions)
                eye = torch.eye(L, dtype=torch.bool, device=x.device).view(1, 1, L, L)
                scores = scores.masked_fill(unrelated & (~eye), float("-inf"))

        # Mask padded key positions strictly (never mask a padded query's own diagonal to prevent NaN gradients)
        if pad_mask is not None:
            key_pad = pad_mask.view(B, 1, 1, L)  # True where padded
            eye = torch.eye(L, dtype=torch.bool, device=x.device).view(1, 1, L, L)
            # For valid query tokens: mask all padded keys. For padded query tokens: allow self so softmax is finite.
            query_pad = pad_mask.view(B, 1, L, 1)
            eff_mask = key_pad & (~(query_pad & eye))
            scores = scores.masked_fill(eff_mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn_dropped = self.attn_drop(attn)
        out = torch.matmul(attn_dropped, v)  # [B, H, L, d_k]
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        out = self.proj(out)
        return out, (attn.detach() if return_weights else None)


class RelationalTransformerLayer(nn.Module):
    """Pre-LN Transformer encoder layer with RelationalSelfAttention."""

    def __init__(
        self,
        hid: int,
        heads: int,
        dropout: float = 0.1,
        num_relations: int = NUM_RELATIONS,
        rel_mode: str = "bias",
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hid)
        self.self_attn = RelationalSelfAttention(
            hid, heads, dropout=dropout, num_relations=num_relations, rel_mode=rel_mode
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hid)
        self.ff = nn.Sequential(
            nn.Linear(hid, hid * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid * 2, hid),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        rel_ids: torch.Tensor | None = None,
        *,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, w = self.self_attn(self.norm1(x), pad_mask, rel_ids, return_weights=return_weights)
        x = x + self.dropout1(attn_out)
        x = x + self.ff(self.norm2(x))
        return x, w


class RelationalAttentionMSCN(nn.Module):
    """AttentionMSCN with learnable SQL relational attention biases or hard connectivity masking."""

    def __init__(
        self,
        sample_feats: int,
        predicate_feats: int,
        join_feats: int,
        *,
        hid: int = 256,
        layers: int = 1,
        heads: int = 4,
        dropout: float = 0.1,
        pool: str = "mean",
        output_act: str = "sigmoid",
        rel_mode: str = "bias",
        num_relations: int = NUM_RELATIONS,
        **_,
    ) -> None:
        super().__init__()
        self.pool = pool
        self.output_act = output_act
        self.rel_mode = rel_mode
        self.sample_mlp = mlp(sample_feats, hid)
        self.predicate_mlp = mlp(predicate_feats, hid)
        self.join_mlp = mlp(join_feats, hid)
        self.type_emb = nn.Embedding(3, hid)
        self.layers = nn.ModuleList([
            RelationalTransformerLayer(
                hid, heads, dropout=dropout, num_relations=num_relations, rel_mode=rel_mode
            )
            for _ in range(layers)
        ])
        if pool == "attn":
            self.sample_pool = AttentionPool(hid, heads, dropout)
            self.predicate_pool = AttentionPool(hid, heads, dropout)
            self.join_pool = AttentionPool(hid, heads, dropout)
        self.out = nn.Sequential(nn.Linear(hid * 3, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))

    def _encode_tokens(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        hs = self.sample_mlp(samples) + self.type_emb.weight[0]
        hp = self.predicate_mlp(predicates) + self.type_emb.weight[1]
        hj = self.join_mlp(joins) + self.type_emb.weight[2]
        x = torch.cat((hs, hp, hj), 1)
        mask = torch.cat((sample_mask, predicate_mask, join_mask), 1)
        return (hs.shape[1], hp.shape[1]), x, (mask.squeeze(-1) == 0)

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask, rel_ids=None):
        (ns, np_), x, pad_mask = self._encode_tokens(
            samples, predicates, joins, sample_mask, predicate_mask, join_mask
        )
        for layer in self.layers:
            x, _ = layer(x, pad_mask, rel_ids, return_weights=False)
        hs, hp, hj = x[:, :ns], x[:, ns:ns + np_], x[:, ns + np_:]
        pools = (self.sample_pool, self.predicate_pool, self.join_pool) if self.pool == "attn" else (masked_mean,) * 3
        pooled = [fn(h, m) for fn, h, m in zip(pools, (hs, hp, hj), (sample_mask, predicate_mask, join_mask))]
        out = self.out(torch.cat(pooled, 1))
        return torch.sigmoid(out) if self.output_act == "sigmoid" else out

    @torch.no_grad()
    def extract_attention(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask, rel_ids=None):
        """Return list of per-layer attention tensors [B, heads, L, L]."""
        _, x, pad_mask = self._encode_tokens(
            samples, predicates, joins, sample_mask, predicate_mask, join_mask
        )
        weights = []
        for layer in self.layers:
            x, w = layer(x, pad_mask, rel_ids, return_weights=True)
            weights.append(w.cpu())
        return weights

    def get_learned_biases(self) -> list[np.ndarray]:
        """Return learned relational bias matrices [heads, num_relations] per layer."""
        out = []
        for layer in self.layers:
            if layer.self_attn.rel_bias is not None:
                out.append(layer.self_attn.rel_bias.detach().cpu().numpy())
        return out
