"""Tests for Branch 05: nested materialized sample integrity, SQL NULLs, threshold rules, and invariances."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from lca.config import N_SAMPLES, load_experiment
from lca.data import load_schema
from lca.db import DEFAULT_SAMPLES_DIR, IMDB_TABLES, SAMPLED_COLUMNS
from lca.db.bitmaps import generate_bitmaps_for_parsed
from lca.db.parser import parse_sql
from lca.db.samples import ColumnSample, SampleStore, TableSample
from lca.models import build_model
from lca.research import ADAPTIVE_SAMPLES_DIR
from lca.research.adaptive_sampling import (
    ADAPTIVE_TABLE_FEAT_DIM,
    NestedSampleStore,
    encode_with_adaptive_features,
    evaluate_adaptive_query,
    fit_adaptive_normalizer,
)


def _make_synthetic_nested(seed: int = 19) -> tuple[SampleStore, NestedSampleStore]:
    rng = np.random.default_rng(seed)
    base_raw = {}
    nested_tables = {}
    tiers = (1000, 3000, 6000)
    for table in IMDB_TABLES:
        cols_b = {}
        cols_n = {}
        for col in SAMPLED_COLUMNS[table]:
            if col == "id":
                vals = np.arange(1, tiers[-1] + 1, dtype=np.int64)
                nulls = np.zeros(tiers[-1], dtype=np.bool_)
            elif col == "production_year":
                vals = rng.integers(1950, 2018, size=tiers[-1], dtype=np.int64)
                nulls = np.zeros(tiers[-1], dtype=np.bool_)
                nulls[::50] = True
                vals[nulls] = 0
            elif col == "company_id":
                # Deliberately make value 77777 absent from [0:1000], present 3x in [1000:3000], 10x in [3000:6000]
                vals = rng.integers(1, 500, size=tiers[-1], dtype=np.int64)
                vals[1500:1503] = 77777
                vals[4000:4010] = 77777
                nulls = np.zeros(tiers[-1], dtype=np.bool_)
            else:
                vals = rng.integers(1, 50, size=tiers[-1], dtype=np.int64)
                nulls = np.zeros(tiers[-1], dtype=np.bool_)
            cols_b[col] = [None if nulls[i] else int(vals[i]) for i in range(tiers[0])]
            cols_n[col] = ColumnSample(values=vals, is_null=nulls)
        base_raw[table] = cols_b
        nested_tables[table] = TableSample(
            table=table,
            alias=SampleStore.from_raw_rows({table: cols_b}).tables[table].alias,
            sample_ids=np.arange(tiers[-1], dtype=np.int64),
            columns=cols_n,
        )
    base_store = SampleStore.from_raw_rows(base_raw, seed=seed)
    nested_store = NestedSampleStore(
        nested_tables, tiers=tiers, seed=seed, base_1k_fingerprint=base_store.fingerprint
    )
    return base_store, nested_store


class TestAdaptiveSampling:
    def test_nesting_verification_and_base_bitmap_preservation(self):
        base_store, nested_store = _make_synthetic_nested()
        nested_store.verify_nesting_against(base_store)

        pq = parse_sql(
            "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id "
            "WHERE t.production_year > 1995 AND mc.company_id = 77777;"
        )
        bm_base = generate_bitmaps_for_parsed(pq, base_store)
        ev = evaluate_adaptive_query(pq.tables, pq.predicates, nested_store, threshold=2, max_tier=6000)

        # Base 1k bitmap must be bit-for-bit identical and preserve 1,000-bit representation
        assert ev.base_bitmaps.shape == (2, N_SAMPLES)
        assert np.array_equal(ev.base_bitmaps, bm_base)
        assert ev.base_counts[1] == 0

        # With threshold=2: mc has 0 matches in 1k -> refines to 3k (3 matches > 2 -> stops at 3k!)
        assert ev.sample_sizes_used[1] == 3000
        assert ev.refined_counts[1] == 3

        # With threshold=5: mc has 3 matches in 3k <= 5 -> continues refining to 6k (13 matches!)
        ev5 = evaluate_adaptive_query(pq.tables, pq.predicates, nested_store, threshold=5, max_tier=6000)
        assert ev5.sample_sizes_used[1] == 6000
        assert ev5.refined_counts[1] == 13
        # Title had many matches in 1k -> never refined beyond 1k
        assert ev5.sample_sizes_used[0] == 1000

    def test_null_semantics_across_nested_tiers(self):
        base_store, nested_store = _make_synthetic_nested()
        pq = parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year < 9999;")
        ev = evaluate_adaptive_query(pq.tables, pq.predicates, nested_store, threshold=10_000, max_tier=6000)
        ts = nested_store.tables["title"]
        expected_non_null = int((~ts.columns["production_year"].is_null).sum())
        assert ev.refined_counts[0] == expected_non_null
        assert ev.base_counts[0] == int((~base_store.tables["title"].columns["production_year"].is_null).sum())

    def test_permutation_and_padding_invariance_with_adaptive_features(self):
        schema = load_schema()
        _, nested_store = _make_synthetic_nested()
        qa = parse_sql(
            "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id "
            "WHERE t.production_year > 1995 AND mc.company_id = 77777;"
        )
        qb = parse_sql(
            "SELECT COUNT(*) FROM movie_companies mc JOIN title t ON mc.movie_id = t.id "
            "WHERE mc.company_id = 77777 AND t.production_year > 1995;"
        )
        qs = parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year > 2000;")

        eva = evaluate_adaptive_query(qa.tables, qa.predicates, nested_store, threshold=2, max_tier=6000)
        evb = evaluate_adaptive_query(qb.tables, qb.predicates, nested_store, threshold=2, max_tier=6000)
        evs = evaluate_adaptive_query(qs.tables, qs.predicates, nested_store, threshold=2, max_tier=6000)

        norm = fit_adaptive_normalizer([eva.table_features, evs.table_features], threshold=2, max_tier=6000)
        ta = encode_with_adaptive_features([qa.tables], [qa.joins_for_encoding()], [qa.predicates], [eva.base_bitmaps], [eva.table_features], schema, norm)
        tb = encode_with_adaptive_features([qb.tables], [qb.joins_for_encoding()], [qb.predicates], [evb.base_bitmaps], [evb.table_features], schema, norm)
        ts1 = encode_with_adaptive_features([qs.tables], [qs.joins_for_encoding()], [qs.predicates], [evs.base_bitmaps], [evs.table_features], schema, norm)
        tsb = encode_with_adaptive_features(
            [qs.tables, qa.tables], [qs.joins_for_encoding(), qa.joins_for_encoding()],
            [qs.predicates, qa.predicates], [evs.base_bitmaps, eva.base_bitmaps],
            [evs.table_features, eva.table_features], schema, norm,
        )
        aug_feats = (schema.feats[0] + ADAPTIVE_TABLE_FEAT_DIM, schema.feats[1], schema.feats[2])
        assert ta[0].shape[-1] == aug_feats[0] == 1014

        for exp in ("mscn-stable", "attn-stable"):
            torch.manual_seed(0)
            m = build_model(aug_feats, load_experiment(exp)).eval()
            with torch.no_grad():
                oa = float(m(*ta).item())
                ob = float(m(*tb).item())
                o1 = float(m(*ts1).item())
                o2 = float(m(*tsb).view(-1)[0].item())
            assert abs(oa - ob) < 1e-5
            assert abs(o1 - o2) < 1e-5

    def test_persisted_seed42_nested_samples_if_present(self):
        ndir = ADAPTIVE_SAMPLES_DIR / "seed42"
        if not (ndir / "manifest.json").exists():
            pytest.skip("Nested seed42 samples not yet generated")
        base_store = SampleStore.load(DEFAULT_SAMPLES_DIR)
        nested = NestedSampleStore.load(ndir, base_store=base_store)
        assert nested.tiers == (1000, 10000, 100000)
        assert nested.base_1k_fingerprint == base_store.fingerprint
