"""Tests for Branch 04: structural features, normalization, permutation/padding invariance, and backward compat."""
from __future__ import annotations

import numpy as np
import torch

from lca.config import N_SAMPLES, load_experiment
from lca.data import load_schema
from lca.db import IMDB_TABLES, SAMPLED_COLUMNS
from lca.db.bitmaps import generate_bitmaps_for_parsed
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.research.branch04_structural import build_structural_model
from lca.research.structural_features import (
    ALL_FEATURE_GROUPS,
    StructuralAttentionMSCN,
    StructuralMSCN,
    encode_with_structural_features,
    extract_raw_structural_features,
    fit_structural_normalizer,
)


def _synth_store(seed: int = 13) -> SampleStore:
    rng = np.random.default_rng(seed)
    raw = {}
    for t in IMDB_TABLES:
        cols = {}
        for c in SAMPLED_COLUMNS[t]:
            if c == "id":
                cols[c] = list(range(1, N_SAMPLES + 1))
            elif c == "production_year":
                vals = rng.integers(1950, 2018, size=N_SAMPLES).tolist()
                vals[0] = None
                cols[c] = vals
            elif c == "company_type_id":
                cols[c] = rng.choice([1, 2], size=N_SAMPLES).tolist()
            else:
                cols[c] = rng.integers(1, 50, size=N_SAMPLES).tolist()
        raw[t] = cols
    return SampleStore.from_raw_rows(raw, seed=seed)


class TestStructuralFeatures:
    def test_feature_values_and_normalization(self):
        store = _synth_store()
        q1 = parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year > 2000;")
        q2 = parse_sql(
            "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id "
            "WHERE t.production_year > 2000 AND mc.company_id = 999999;"  # empty bitmap on mc
        )
        bms = [generate_bitmaps_for_parsed(q1, store), generate_bitmaps_for_parsed(q2, store)]
        qf, tf, pf = extract_raw_structural_features(
            [q1.tables, q2.tables],
            [q1.joins_for_encoding(), q2.joins_for_encoding()],
            [q1.predicates, q2.predicates],
            bms,
            store,
            groups=ALL_FEATURE_GROUPS,
        )
        assert qf is not None and qf.shape == (2, 10)
        # q1: 1 table, 0 joins, 1 pred, ratio=1.0, 1 filtered table, 0 empty
        assert qf[0, :6].tolist() == [1.0, 0.0, 1.0, 1.0, 1.0, 0.0]
        # q2: 2 tables, 1 join, 2 preds, ratio=1.0, 2 filtered tables, 1 empty
        assert qf[1, :6].tolist() == [2.0, 1.0, 2.0, 1.0, 2.0, 1.0]
        assert tf is not None and tf[0].shape == (1, 6) and tf[1].shape == (2, 6)
        assert tf[1][1, 5] == 1.0  # mc empty bitmap indicator
        assert pf is not None and pf[0].shape == (1, 2) and pf[1].shape == (2, 2)

        norm = fit_structural_normalizer(qf, tf, pf, ALL_FEATURE_GROUPS)
        assert norm.query_dim == 10 and norm.table_dim == 6 and norm.pred_dim == 2
        assert np.all(norm.query_std >= 1e-6)
        assert np.all(norm.table_std >= 1e-6)
        assert np.all(norm.pred_std >= 1e-6)

    def test_permutation_and_padding_invariance(self):
        schema = load_schema()
        store = _synth_store()
        qa = parse_sql(
            "SELECT COUNT(*) FROM title t, movie_companies mc, cast_info ci "
            "WHERE t.id = mc.movie_id AND t.id = ci.movie_id "
            "AND t.production_year > 1995 AND mc.company_type_id = 2 AND ci.role_id < 5;"
        )
        qb = parse_sql(
            "SELECT COUNT(*) FROM cast_info ci, title t, movie_companies mc "
            "WHERE ci.movie_id = t.id AND mc.movie_id = t.id "
            "AND ci.role_id < 5 AND t.production_year > 1995 AND mc.company_type_id = 2;"
        )
        q_small = parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year > 2005;")

        bma = generate_bitmaps_for_parsed(qa, store)
        bmb = generate_bitmaps_for_parsed(qb, store)
        bms = generate_bitmaps_for_parsed(q_small, store)

        qf, tf, pf = extract_raw_structural_features(
            [qa.tables, q_small.tables],
            [qa.joins_for_encoding(), q_small.joins_for_encoding()],
            [qa.predicates, q_small.predicates],
            [bma, bms],
            store,
            groups=ALL_FEATURE_GROUPS,
        )
        norm = fit_structural_normalizer(qf, tf, pf, ALL_FEATURE_GROUPS)

        ta = encode_with_structural_features([qa.tables], [qa.joins_for_encoding()], [qa.predicates], [bma], schema, store, norm)
        tb = encode_with_structural_features([qb.tables], [qb.joins_for_encoding()], [qb.predicates], [bmb], schema, store, norm)
        ts_single = encode_with_structural_features([q_small.tables], [q_small.joins_for_encoding()], [q_small.predicates], [bms], schema, store, norm)
        ts_batch = encode_with_structural_features(
            [q_small.tables, qa.tables],
            [q_small.joins_for_encoding(), qa.joins_for_encoding()],
            [q_small.predicates, qa.predicates],
            [bms, bma],
            schema, store, norm,
        )

        for exp in ("mscn-stable", "attn-stable"):
            torch.manual_seed(42)
            model = build_structural_model(schema.feats, norm, load_experiment(exp)).eval()
            with torch.no_grad():
                oa = float(model(*ta).item())
                ob = float(model(*tb).item())
                os1 = float(model(*ts_single).item())
                osb = float(model(*ts_batch).view(-1)[0].item())
            assert abs(oa - ob) < 1e-5, f"{exp} permutation mismatch: {oa} vs {ob}"
            assert abs(os1 - osb) < 1e-5, f"{exp} padding mismatch: {os1} vs {osb}"

    def test_empty_feature_groups_restores_baseline_signature(self):
        schema = load_schema()
        store = _synth_store()
        q = parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year > 2000;")
        bm = generate_bitmaps_for_parsed(q, store)
        qf, tf, pf = extract_raw_structural_features([q.tables], [q.joins_for_encoding()], [q.predicates], [bm], store, groups=())
        assert qf is None and tf is None and pf is None
        norm = fit_structural_normalizer(qf, tf, pf, ())
        assert norm.query_dim == 0 and norm.table_dim == 0 and norm.pred_dim == 0
        tensors = encode_with_structural_features([q.tables], [q.joins_for_encoding()], [q.predicates], [bm], schema, store, norm)
        assert len(tensors) == 6
        assert tensors[0].shape[-1] == schema.feats[0]
        assert tensors[1].shape[-1] == schema.feats[1]
        for exp in ("mscn-stable", "attn-stable"):
            m = build_structural_model(schema.feats, norm, load_experiment(exp)).eval()
            with torch.no_grad():
                out = m(*tensors)
            assert out.shape == (1, 1)
