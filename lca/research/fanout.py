"""Statistical join fanout cardinality estimators (Branch 03).

Implements three statistical estimators using log-space arithmetic for numerical stability:
  A. Independence-based statistical estimator (`stat_indep`)
  B. Pairwise join fanout estimator (`stat_pairwise`)
  C. Hybrid estimator (`stat_hybrid`): pairwise fanout on >=3 joins with non-empty
     sample bitmaps, falling back to a neural model (AttentionMSCN) otherwise.

All unfiltered table, 1-join, and pairwise 2-join cardinalities are extracted
EXCLUSIVELY from training data (`data/train.csv[:90000]`) and base table catalog
metadata (`data/column_min_max_vals.csv`), never from evaluation labels.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from lca.config import N_SAMPLES, ROOT
from lca.data import _read_csv
from lca.db import ALIAS_TO_TABLE, CANONICAL_TABLE_STR, IMDB_TABLES, TABLE_TO_ALIAS
from lca.db.parser import ParsedQuery
from lca.research import TRAIN_SPLIT_SIZE


def _canon_table(name: str) -> str:
    """Normalize 'title t', 'title', or 't' to base table name 'title'."""
    s = name.strip().lower()
    if " " in s:
        s = s.split(" ", 1)[0]
    if s in TABLE_TO_ALIAS:
        return s
    if s in ALIAS_TO_TABLE:
        return ALIAS_TO_TABLE[s]
    raise KeyError(f"Unknown IMDb table identifier: {name!r}")


@dataclass(frozen=True)
class JoinStatistics:
    """Unfiltered base-table, 1-join, and pairwise 2-join cardinalities from training data."""

    table_cards: dict[str, int]                     # base_table -> N_T
    one_join_cards: dict[str, int]                  # child_table -> J_i (title JOIN child_i)
    pairwise_cards: dict[tuple[str, str], int]      # sorted (child_i, child_j) -> J_ij (title JOIN i JOIN j)
    source: str

    @property
    def n_title(self) -> int:
        return self.table_cards["title"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "table_cards": dict(self.table_cards),
            "one_join_cards": dict(self.one_join_cards),
            "pairwise_cards": {f"{a}+{b}": v for (a, b), v in sorted(self.pairwise_cards.items())},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "JoinStatistics":
        pairwise = {}
        for k, v in d["pairwise_cards"].items():
            a, b = k.split("+", 1)
            pairwise[tuple(sorted((a, b)))] = int(v)
        return cls(
            table_cards={k: int(v) for k, v in d["table_cards"].items()},
            one_join_cards={k: int(v) for k, v in d["one_join_cards"].items()},
            pairwise_cards=pairwise,
            source=str(d.get("source", "deserialized")),
        )


def extract_join_statistics_from_training(
    *,
    train_csv_prefix: Path = ROOT / "data" / "train",
    col_mm_path: Path = ROOT / "data" / "column_min_max_vals.csv",
    train_limit: int = TRAIN_SPLIT_SIZE,
) -> JoinStatistics:
    """Extract all unfiltered table, 1-join, and pairwise 2-join cardinalities exclusively from training data.

    - Base table cardinalities N_T come from `data/column_min_max_vals.csv` (table catalog).
    - All 5 unfiltered 1-join cardinalities J_i and all 10 unfiltered 2-join cardinalities J_ij
      are read directly from the first `train_limit` (90,000) rows of `data/train.csv`.
    - Never touches validation (`90000:`) or any evaluation workload.
    """
    table_cards: dict[str, int] = {}
    with open(col_mm_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            alias = row["name"].split(".", 1)[0]
            tbl = ALIAS_TO_TABLE[alias]
            card = int(row["cardinality"])
            if tbl in table_cards:
                assert table_cards[tbl] == card
            else:
                table_cards[tbl] = card

    tables_list, joins_list, preds_list, labels_list = _read_csv(train_csv_prefix)
    one_join_cards: dict[str, int] = {}
    pairwise_cards: dict[tuple[str, str], int] = {}

    for i in range(min(train_limit, len(tables_list))):
        if preds_list[i] != [[""]]:
            continue
        base_tables = sorted(_canon_table(t) for t in tables_list[i])
        card = int(labels_list[i])
        if "title" not in base_tables:
            continue
        children = [t for t in base_tables if t != "title"]
        if len(children) == 1:
            one_join_cards[children[0]] = card
        elif len(children) == 2:
            pair = (children[0], children[1])
            pairwise_cards[pair] = card

    expected_children = sorted(t for t in IMDB_TABLES if t != "title")
    missing_1 = [c for c in expected_children if c not in one_join_cards]
    missing_2 = [p for p in itertools.combinations(expected_children, 2) if p not in pairwise_cards]
    if missing_1 or missing_2:
        raise RuntimeError(
            f"Training data missing unfiltered join stats: missing_1={missing_1}, missing_2={missing_2}."
        )

    return JoinStatistics(
        table_cards=table_cards,
        one_join_cards=one_join_cards,
        pairwise_cards=pairwise_cards,
        source=f"train[:{train_limit}]+column_min_max_vals",
    )


@dataclass(frozen=True)
class StatisticalEstimate:
    """Detailed output of a statistical fanout calculation for one query."""

    cardinality: float
    log_cardinality: float
    log_unfiltered_join: float
    log_selectivity_product: float
    num_joins: int
    num_empty_bitmaps: int
    used_empty_fallback: bool
    table_selectivities: dict[str, float]


class StatisticalFanoutEstimator:
    """Log-space statistical cardinality estimator (independence or pairwise fanout).

    For unfiltered star joins rooted at `title` with k child tables C_1, ..., C_k:
      - k = 0 (single table T):
            log J_est = log N_T
      - k = 1 (title JOIN C_1):
            log J_est = log J_1
      - k >= 2, mode == "independence":
            log J_est = log N_t + sum_{i=1..k} (log J_i - log N_t)
      - k >= 2, mode == "pairwise":
            log J_est = log N_t + (1 / (k - 1)) * sum_{1 <= i < j <= k} (log J_ij - log N_t)

    For filtered queries with per-table sample selectivities s_i:
            log C_base = log J_est + sum_i log s_i
            C_base     = max(exp(log C_base), 1.0)

    Empty bitmap fallback:
      When a table has 0 matching rows out of `n_samples` (1,000), raw selectivity is 0
      (log s_i = -inf). We apply Laplace/Jeffreys half-count smoothing:
            s_i_fallback = empty_alpha / n_samples   (default empty_alpha = 0.5 -> 5e-4)
      and record `used_empty_fallback = True` for coverage reporting.
    """

    def __init__(
        self,
        stats: JoinStatistics,
        *,
        mode: str = "pairwise",
        empty_alpha: float = 0.5,
        n_samples: int = N_SAMPLES,
    ) -> None:
        if mode not in ("independence", "pairwise"):
            raise ValueError(f"mode must be 'independence' or 'pairwise', got {mode!r}")
        if empty_alpha <= 0.0:
            raise ValueError(f"empty_alpha must be > 0, got {empty_alpha}")
        self.stats = stats
        self.mode = mode
        self.empty_alpha = float(empty_alpha)
        self.n_samples = int(n_samples)
        self._log_nt = math.log(stats.n_title)
        self._log_table = {t: math.log(c) for t, c in stats.table_cards.items()}
        self._log_one_join = {c: math.log(v) for c, v in stats.one_join_cards.items()}
        self._log_pairwise = {p: math.log(v) for p, v in stats.pairwise_cards.items()}
        self._log_empty_sel = math.log(self.empty_alpha / self.n_samples)

    def log_unfiltered_join(self, tables: Sequence[str]) -> float:
        """Compute log(J_est) for the unfiltered table set in log space."""
        base_tables = [_canon_table(t) for t in tables]
        if len(base_tables) == 1:
            return self._log_table[base_tables[0]]

        if "title" not in base_tables:
            raise ValueError(f"Multi-table star join must include 'title', got {base_tables}.")

        children = sorted(t for t in base_tables if t != "title")
        k = len(children)
        if k == 1:
            return self._log_one_join[children[0]]

        if self.mode == "independence":
            return self._log_nt + sum(self._log_one_join[c] - self._log_nt for c in children)

        # Pairwise fanout heuristic:
        # J_est = N_t * (prod_{i<j} (J_ij / N_t)) ** (1 / (k - 1))
        # log J_est = log N_t + (1 / (k - 1)) * sum_{i<j} (log J_ij - log N_t)
        pair_sum = sum(
            self._log_pairwise[(ci, cj)] - self._log_nt
            for ci, cj in itertools.combinations(children, 2)
        )
        return self._log_nt + pair_sum / float(k - 1)

    def estimate_from_counts(
        self,
        tables: Sequence[str],
        match_counts: Sequence[int],
        *,
        sample_sizes: Sequence[int] | None = None,
    ) -> StatisticalEstimate:
        """Compute statistical estimate from per-table sample match counts."""
        if len(tables) != len(match_counts):
            raise ValueError("tables and match_counts must have equal length.")
        log_j = self.log_unfiltered_join(tables)
        log_sel_sum = 0.0
        n_empty = 0
        sels: dict[str, float] = {}

        for idx, (tbl, cnt) in enumerate(zip(tables, match_counts)):
            ns = int(sample_sizes[idx]) if sample_sizes is not None else self.n_samples
            c = int(cnt)
            if c <= 0:
                n_empty += 1
                s = self.empty_alpha / float(ns)
                log_s = math.log(s)
            else:
                s = float(c) / float(ns)
                log_s = math.log(s)
            log_sel_sum += log_s
            sels[str(tbl)] = s

        log_c = log_j + log_sel_sum
        # Floor at 1.0 (log >= 0.0) to match cardinality estimation convention.
        log_c_clamped = max(log_c, 0.0)
        card = math.exp(min(log_c_clamped, 50.0))
        return StatisticalEstimate(
            cardinality=card,
            log_cardinality=log_c_clamped,
            log_unfiltered_join=log_j,
            log_selectivity_product=log_sel_sum,
            num_joins=max(0, len(tables) - 1),
            num_empty_bitmaps=n_empty,
            used_empty_fallback=(n_empty > 0),
            table_selectivities=sels,
        )

    def estimate_query(self, tables: Sequence[str], bitmaps: np.ndarray) -> StatisticalEstimate:
        """Compute statistical estimate from a (n_tables, n_samples) bitmap array."""
        counts = [int(bitmaps[i].sum()) for i in range(len(tables))]
        ns = int(bitmaps.shape[1])
        return self.estimate_from_counts(tables, counts, sample_sizes=[ns] * len(tables))

    def estimate_batch(
        self,
        tables_list: Sequence[Sequence[str]],
        bitmaps_list: Sequence[np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Vectorized batch evaluation returning arrays for residual learning and benchmarking."""
        n = len(tables_list)
        cards = np.empty(n, dtype=np.float64)
        log_cards = np.empty(n, dtype=np.float64)
        log_j_arr = np.empty(n, dtype=np.float64)
        log_sel_arr = np.empty(n, dtype=np.float64)
        empty_cnt_arr = np.empty(n, dtype=np.int32)
        has_empty_arr = np.empty(n, dtype=np.bool_)

        for i, (qt, bm) in enumerate(zip(tables_list, bitmaps_list)):
            est = self.estimate_query(qt, bm)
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


def hybrid_combine(
    pairwise_cards: np.ndarray,
    neural_cards: np.ndarray,
    num_joins: np.ndarray,
    has_empty_bitmap: np.ndarray,
    *,
    min_joins_for_stat: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Variant C Hybrid: use pairwise fanout on >=3 joins with non-empty bitmaps, else neural.

    Returns (hybrid_cards, used_stat_mask).
    """
    use_stat = (np.asarray(num_joins) >= min_joins_for_stat) & (~np.asarray(has_empty_bitmap, dtype=bool))
    out = np.where(use_stat, pairwise_cards, neural_cards)
    return out, use_stat
