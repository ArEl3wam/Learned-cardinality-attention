"""Tests for Branch 03: statistical join fanout and hybrid estimators."""
from __future__ import annotations

import math

import numpy as np
import pytest

from lca.db import IMDB_TABLES
from lca.research.fanout import (
    StatisticalFanoutEstimator,
    extract_join_statistics_from_training,
    hybrid_combine,
)


class TestStatisticalFanout:
    def test_extracts_all_stats_from_training_only(self):
        stats = extract_join_statistics_from_training()
        assert len(stats.table_cards) == 6
        assert len(stats.one_join_cards) == 5
        assert len(stats.pairwise_cards) == 10
        assert stats.n_title == 2_528_312
        # Unfiltered title JOIN ci JOIN mi is the training max (460,456,073)
        assert stats.pairwise_cards[("cast_info", "movie_info")] == 460_456_073

    def test_pairwise_exact_on_k0_k1_k2_and_geometric_on_k3_k4(self):
        stats = extract_join_statistics_from_training()
        est = StatisticalFanoutEstimator(stats, mode="pairwise", empty_alpha=0.5)

        # k = 0: single table exact
        bm1 = np.ones((1, 1000), dtype=np.uint8)
        r0 = est.estimate_query(["title t"], bm1)
        assert abs(r0.cardinality - stats.table_cards["title"]) < 1.0

        # k = 1: exact 1-join unfiltered
        bm2 = np.ones((2, 1000), dtype=np.uint8)
        r1 = est.estimate_query(["title t", "cast_info ci"], bm2)
        assert abs(r1.cardinality - stats.one_join_cards["cast_info"]) < 1.0

        # k = 2: exact pairwise 2-join unfiltered
        bm3 = np.ones((3, 1000), dtype=np.uint8)
        r2 = est.estimate_query(["title t", "cast_info ci", "movie_info mi"], bm3)
        assert abs(r2.cardinality - 460_456_073) < 1.0

        # k = 3: verify exact log-space formula matches direct product formula
        nt = stats.n_title
        children = ["cast_info", "movie_companies", "movie_info"]
        j12 = stats.pairwise_cards[("cast_info", "movie_companies")]
        j13 = stats.pairwise_cards[("cast_info", "movie_info")]
        j23 = stats.pairwise_cards[("movie_companies", "movie_info")]
        expected_j = nt * ((j12 / nt) * (j13 / nt) * (j23 / nt)) ** (1.0 / (3 - 1))
        bm4 = np.ones((4, 1000), dtype=np.uint8)
        r3 = est.estimate_query(["title t", "cast_info ci", "movie_companies mc", "movie_info mi"], bm4)
        assert math.isclose(r3.cardinality, expected_j, rel_tol=1e-9)

    def test_permutation_invariance_and_selectivity_scaling(self):
        stats = extract_join_statistics_from_training()
        est = StatisticalFanoutEstimator(stats, mode="pairwise")
        bm_a = np.zeros((3, 1000), dtype=np.uint8)
        bm_a[0, :500] = 1   # title: 0.5
        bm_a[1, :200] = 1   # ci: 0.2
        bm_a[2, :100] = 1   # mi: 0.1
        ra = est.estimate_query(["title t", "cast_info ci", "movie_info mi"], bm_a)

        # Permuted table & bitmap order
        bm_b = bm_a[[2, 0, 1]]
        rb = est.estimate_query(["movie_info mi", "title t", "cast_info ci"], bm_b)
        assert math.isclose(ra.cardinality, rb.cardinality, rel_tol=1e-12)
        assert math.isclose(ra.cardinality, 460_456_073 * 0.5 * 0.2 * 0.1, rel_tol=1e-9)

    def test_empty_bitmap_fallback_and_numerical_stability(self):
        stats = extract_join_statistics_from_training()
        est = StatisticalFanoutEstimator(stats, mode="pairwise", empty_alpha=0.5)
        bm = np.zeros((2, 1000), dtype=np.uint8)
        bm[0, :100] = 1  # 0.1
        # table 1 has 0 matches -> fallback 0.5/1000
        res = est.estimate_query(["title t", "movie_companies mc"], bm)
        assert res.used_empty_fallback is True
        assert res.num_empty_bitmaps == 1
        expected = max(stats.one_join_cards["movie_companies"] * 0.1 * (0.5 / 1000.0), 1.0)
        assert math.isclose(res.cardinality, expected, rel_tol=1e-9)
        assert math.isfinite(res.log_cardinality)

    def test_independence_vs_pairwise_and_hybrid_routing(self):
        stats = extract_join_statistics_from_training()
        indep = StatisticalFanoutEstimator(stats, mode="independence")
        pair = StatisticalFanoutEstimator(stats, mode="pairwise")

        # Pairwise should capture positive join correlation across movies (J_ij > J_i * J_j / N_t)
        bm = np.ones((3, 1000), dtype=np.uint8)
        ri = indep.estimate_query(["title t", "cast_info ci", "movie_info mi"], bm)
        rp = pair.estimate_query(["title t", "cast_info ci", "movie_info mi"], bm)
        assert rp.cardinality > ri.cardinality

        # Hybrid routes ONLY when num_joins >= 3 and not empty
        p_cards = np.array([10.0, 20.0, 30.0, 40.0])
        n_cards = np.array([100.0, 200.0, 300.0, 400.0])
        joins = np.array([2, 3, 3, 4])
        empties = np.array([False, False, True, False])
        hyb, mask = hybrid_combine(p_cards, n_cards, joins, empties)
        assert mask.tolist() == [False, True, False, True]
        assert hyb.tolist() == [100.0, 20.0, 300.0, 40.0]
