"""Tests for Branch 06: relational attention bias construction, masking, and invariances."""
from __future__ import annotations

import numpy as np
import torch

from lca.config import N_SAMPLES, load_experiment
from lca.data import load_schema
from lca.db import IMDB_TABLES, SAMPLED_COLUMNS
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.research.relational_attention import (
    NUM_RELATIONS,
    REL_JOIN_TO_ADJ_PRED,
    REL_JOIN_TO_TABLE,
    REL_JOINS_SHARE_TABLE,
    REL_PRED_TO_ADJ_JOIN,
    REL_PRED_TO_TABLE,
    REL_SAME_TABLE_PREDS,
    REL_SELF,
    REL_TABLE_TO_JOIN,
    REL_TABLE_TO_PRED,
    REL_TABLES_JOINED,
    REL_UNRELATED,
    RelationalAttentionMSCN,
    build_relation_batch,
    build_relation_matrix,
)


def _synth_store(seed: int = 23) -> SampleStore:
    rng = np.random.default_rng(seed)
    raw = {}
    for t in IMDB_TABLES:
        cols = {}
        for c in SAMPLED_COLUMNS[t]:
            if c == "id":
                cols[c] = list(range(1, N_SAMPLES + 1))
            else:
                cols[c] = rng.integers(1, 50, size=N_SAMPLES).tolist()
        raw[t] = cols
    return SampleStore.from_raw_rows(raw, seed=seed)


class TestRelationalAttention:
    def test_relation_matrix_all_relation_types(self):
        pq = parse_sql(
            "SELECT COUNT(*) FROM title t "
            "JOIN movie_companies mc ON t.id = mc.movie_id "
            "JOIN cast_info ci ON t.id = ci.movie_id "
            "WHERE t.production_year > 1995 AND t.production_year < 2010 AND mc.company_type_id = 2;"
        )
        # 3 tables (0:t, 1:mc, 2:ci), 3 preds (3:t.py>, 4:t.py<, 5:mc.ct=), 2 joins (6:t-mc, 7:t-ci)
        R = build_relation_matrix(pq.tables, pq.predicates, pq.joins, max_tables=3, max_preds=3, max_joins=2)
        assert R.shape == (8, 8)
        for i in range(8):
            assert R[i, i] == REL_SELF
        assert R[0, 1] == REL_TABLES_JOINED and R[1, 0] == REL_TABLES_JOINED
        assert R[0, 2] == REL_TABLES_JOINED and R[2, 0] == REL_TABLES_JOINED
        assert R[1, 2] == REL_UNRELATED and R[2, 1] == REL_UNRELATED  # mc and ci not directly joined
        assert R[3, 0] == REL_PRED_TO_TABLE and R[0, 3] == REL_TABLE_TO_PRED
        assert R[3, 4] == REL_SAME_TABLE_PREDS and R[4, 3] == REL_SAME_TABLE_PREDS
        assert R[3, 5] == REL_UNRELATED  # pred on t vs pred on mc
        assert R[6, 0] == REL_JOIN_TO_TABLE and R[0, 6] == REL_TABLE_TO_JOIN
        assert R[6, 1] == REL_JOIN_TO_TABLE and R[1, 6] == REL_TABLE_TO_JOIN
        assert R[6, 2] == REL_UNRELATED  # join t-mc unrelated to ci
        assert R[6, 7] == REL_JOINS_SHARE_TABLE and R[7, 6] == REL_JOINS_SHARE_TABLE  # share t
        assert R[5, 6] == REL_PRED_TO_ADJ_JOIN and R[6, 5] == REL_JOIN_TO_ADJ_PRED  # mc pred adjacent to t-mc join
        assert R[5, 7] == REL_UNRELATED  # mc pred not adjacent to t-ci join

    def test_permutation_and_padding_invariance_all_modes(self):
        schema = load_schema()
        store = _synth_store()
        qa = parse_sql(
            "SELECT COUNT(*) FROM title t, movie_companies mc, cast_info ci "
            "WHERE t.id = mc.movie_id AND t.id = ci.movie_id "
            "AND t.production_year > 10 AND mc.company_type_id = 2 AND ci.role_id < 15;"
        )
        qb = parse_sql(
            "SELECT COUNT(*) FROM cast_info ci, title t, movie_companies mc "
            "WHERE ci.movie_id = t.id AND mc.movie_id = t.id "
            "AND ci.role_id < 15 AND t.production_year > 10 AND mc.company_type_id = 2;"
        )
        q0 = parse_sql("SELECT COUNT(*) FROM title t;")  # 0 joins, 0 preds

        bma = generate_bitmaps_for_parsed(qa, store)
        bmb = generate_bitmaps_for_parsed(qb, store)
        bm0 = generate_bitmaps_for_parsed(q0, store)

        ta = encode_parsed_queries([qa], [bma], schema)
        tb = encode_parsed_queries([qb], [bmb], schema)
        t0_single = encode_parsed_queries([q0], [bm0], schema)
        t0_batch = encode_parsed_queries([q0, qa], [bm0, bma], schema)

        ra = build_relation_batch([qa.tables], [qa.predicates], [qa.joins_for_encoding()], ta[0].shape[1], ta[1].shape[1], ta[2].shape[1])
        rb = build_relation_batch([qb.tables], [qb.predicates], [qb.joins_for_encoding()], tb[0].shape[1], tb[1].shape[1], tb[2].shape[1])
        r0_s = build_relation_batch([q0.tables], [q0.predicates], [q0.joins_for_encoding()], t0_single[0].shape[1], t0_single[1].shape[1], t0_single[2].shape[1])
        r0_b = build_relation_batch([q0.tables, qa.tables], [q0.predicates, qa.predicates], [q0.joins_for_encoding(), qa.joins_for_encoding()], t0_batch[0].shape[1], t0_batch[1].shape[1], t0_batch[2].shape[1])

        cfg = load_experiment("attn-stable")
        for mode in ("none", "bias", "hard_mask"):
            torch.manual_seed(7)
            m = RelationalAttentionMSCN(*schema.feats, rel_mode=mode, **cfg).eval()
            if m.layers[0].self_attn.rel_bias is not None:
                with torch.no_grad():
                    m.layers[0].self_attn.rel_bias.normal_(0.0, 0.5)
            with torch.no_grad():
                oa = float(m(*ta, ra).item())
                ob = float(m(*tb, rb).item())
                o0s = float(m(*t0_single, r0_s).item())
                o0b = float(m(*t0_batch, r0_b).view(-1)[0].item())
            assert abs(oa - ob) < 1e-5, f"mode={mode} permutation mismatch: {oa} vs {ob}"
            assert abs(o0s - o0b) < 1e-5, f"mode={mode} padding mismatch: {o0s} vs {o0b}"

    def test_zero_init_bias_matches_unrestricted_and_hard_mask_zeros_unrelated(self):
        schema = load_schema()
        store = _synth_store()
        q = parse_sql(
            "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id "
            "JOIN cast_info ci ON t.id = ci.movie_id WHERE mc.company_type_id = 2 AND ci.role_id = 5;"
        )
        bm = generate_bitmaps_for_parsed(q, store)
        t6 = encode_parsed_queries([q], [bm], schema)
        rel = build_relation_batch([q.tables], [q.predicates], [q.joins_for_encoding()], t6[0].shape[1], t6[1].shape[1], t6[2].shape[1])
        cfg = load_experiment("attn-stable")

        torch.manual_seed(11)
        m_none = RelationalAttentionMSCN(*schema.feats, rel_mode="none", **cfg).eval()
        torch.manual_seed(11)
        m_bias = RelationalAttentionMSCN(*schema.feats, rel_mode="bias", **cfg).eval()
        with torch.no_grad():
            assert abs(float(m_none(*t6, rel).item()) - float(m_bias(*t6, rel).item())) < 1e-6

        # Hard mask must assign strictly 0.0 weight to UNRELATED pairs
        m_mask = RelationalAttentionMSCN(*schema.feats, rel_mode="hard_mask", **cfg).eval()
        w = m_mask.extract_attention(*t6, rel)[0][0]  # [heads, L, L]
        assert torch.isfinite(w).all()
        unrelated_mask = (rel[0] == REL_UNRELATED)
        assert float(w[:, unrelated_mask].abs().max().item()) == 0.0
