"""Tests for Branch 01: semantic canonicalization, leakage detection, metrics, and DB safety."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from lca.config import ROOT, load_experiment
from lca.data import load_schema
from lca.db import PGConfig, connect_pg
from lca.db.bitmaps import generate_bitmaps_for_parsed
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.db.setup import create_schema, import_tables
from lca.models import build_model
from lca.research.canonicalize import (
    CONTRADICTION_MARKER,
    audit_all_standard_workloads,
    canonicalize_query,
    canonicalize_sql,
)
from lca.research.metrics import (
    compute_qerror,
    error_direction,
    paired_bootstrap_comparison,
    qerror_metrics,
    signed_log_error,
    summarize_per_query_records,
)
from lca.research.runner import train_model_fast
from lca.research.workloads import compute_workload_fingerprint, execute_exact_cardinality
from lca.run import train_model


def _pg_available() -> bool:
    try:
        with connect_pg(PGConfig.from_env(), readonly=True, timeout_ms=3000) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM title LIMIT 1;")
                return cur.fetchone() is not None
    except Exception:
        return False


class TestSemanticCanonicalization:
    def test_table_join_alias_and_predicate_ordering_invariance(self):
        sql1 = (
            "SELECT COUNT(*) FROM title t, movie_companies mc, cast_info ci "
            "WHERE t.id = mc.movie_id AND t.id = ci.movie_id "
            "AND t.production_year > 2000 AND mc.company_type_id = 2 AND ci.role_id = 1;"
        )
        sql2 = (
            "SELECT COUNT(*) FROM cast_info AS actors "
            "INNER JOIN title AS movies ON actors.movie_id = movies.id "
            "INNER JOIN movie_companies AS comps ON comps.movie_id = movies.id "
            "WHERE comps.company_type_id = 2 AND 2000 < movies.production_year AND actors.role_id = 1;"
        )
        c1 = canonicalize_sql(sql1)
        c2 = canonicalize_sql(sql2)
        assert c1.signature == c2.signature
        assert c1.query_hash == c2.query_hash
        assert c1.canonical_sql == c2.canonical_sql
        assert not c1.has_redundant_predicates
        assert not c1.is_contradictory

    def test_duplicate_and_redundant_inequalities(self):
        c_dup = canonicalize_sql(
            "SELECT COUNT(*) FROM movie_info mi WHERE mi.info_type_id < 6 AND mi.info_type_id < 6;"
        )
        c_single = canonicalize_sql(
            "SELECT COUNT(*) FROM movie_info mi WHERE mi.info_type_id < 6;"
        )
        assert c_dup.signature == c_single.signature
        assert c_dup.has_redundant_predicates is True
        assert c_single.has_redundant_predicates is False

        c_tight = canonicalize_sql(
            "SELECT COUNT(*) FROM title t WHERE t.production_year > 1978 AND t.production_year > 1934;"
        )
        c_ref = canonicalize_sql(
            "SELECT COUNT(*) FROM title t WHERE t.production_year > 1978;"
        )
        assert c_tight.signature == c_ref.signature
        assert c_tight.has_redundant_predicates is True

    def test_equality_implies_inequalities(self):
        c1 = canonicalize_sql(
            "SELECT COUNT(*) FROM movie_info mi WHERE mi.info_type_id = 2 AND mi.info_type_id > 1 AND mi.info_type_id < 10;"
        )
        c2 = canonicalize_sql(
            "SELECT COUNT(*) FROM movie_info mi WHERE mi.info_type_id = 2;"
        )
        assert c1.signature == c2.signature
        assert c1.has_redundant_predicates is True
        assert not c1.is_contradictory

    def test_integer_interval_collapses_to_equality(self):
        c1 = canonicalize_sql(
            "SELECT COUNT(*) FROM title t WHERE t.production_year > 1991 AND t.production_year < 1993;"
        )
        c2 = canonicalize_sql(
            "SELECT COUNT(*) FROM title t WHERE t.production_year = 1992;"
        )
        assert c1.signature == c2.signature
        assert c1.predicates == (("t.production_year", "=", "1992"),)
        assert c1.has_redundant_predicates is True

        # Non-integer bounds on integer column
        c3 = canonicalize_sql(
            "SELECT COUNT(*) FROM title t WHERE t.production_year > 1991.5 AND t.production_year < 1992.5;"
        )
        assert c3.signature == c2.signature

    def test_contradictory_predicates(self):
        contradictions = [
            "SELECT COUNT(*) FROM title t WHERE t.production_year = 2000 AND t.production_year = 2001;",
            "SELECT COUNT(*) FROM title t WHERE t.production_year = 2000 AND t.production_year > 2000;",
            "SELECT COUNT(*) FROM title t WHERE t.production_year > 2000 AND t.production_year < 2001;",
            "SELECT COUNT(*) FROM title t WHERE t.production_year > 2010 AND t.production_year < 2000;",
            "SELECT COUNT(*) FROM title t WHERE t.production_year = 2000.5;",
        ]
        for sql in contradictions:
            cq = canonicalize_sql(sql)
            assert cq.is_contradictory is True, f"Expected contradiction for {sql}"
            assert cq.predicates == (CONTRADICTION_MARKER,)

    def test_sql_null_semantics_preserved_under_canonicalization(self):
        store = SampleStore.from_raw_rows(
            {
                "title": {
                    "id": [1, 2, 3, 4, 5],
                    "kind_id": [1, 1, 1, 1, 1],
                    "production_year": [None, 1991, 1992, 1993, None],
                }
            }
        )
        pairs = [
            (
                "SELECT COUNT(*) FROM title t WHERE t.production_year > 1991 AND t.production_year < 1993;",
                "SELECT COUNT(*) FROM title t WHERE t.production_year = 1992;",
            ),
            (
                "SELECT COUNT(*) FROM title t WHERE t.production_year < 1993 AND t.production_year < 2000;",
                "SELECT COUNT(*) FROM title t WHERE t.production_year < 1993;",
            ),
            (
                "SELECT COUNT(*) FROM title t WHERE t.production_year = 1992 AND t.production_year > 1990;",
                "SELECT COUNT(*) FROM title t WHERE t.production_year = 1992;",
            ),
        ]
        for sql_a, sql_b in pairs:
            ca = canonicalize_sql(sql_a)
            cb = canonicalize_sql(sql_b)
            assert ca.signature == cb.signature
            bm_a = generate_bitmaps_for_parsed(parse_sql(sql_a), store)
            bm_b = generate_bitmaps_for_parsed(parse_sql(sql_b), store)
            assert np.array_equal(bm_a, bm_b)
            # NULL positions (indices 0 and 4) must remain 0 in both
            assert bm_a[0, 0] == 0 and bm_a[0, 4] == 0

    def test_real_valued_column_keeps_open_interval(self):
        cq = canonicalize_query(
            ["title t"],
            [],
            [["t.production_year", ">", "1991"], ["t.production_year", "<", "1993"]],
            integer_columns=frozenset(),
        )
        assert not cq.is_contradictory
        assert cq.predicates == (("t.production_year", "<", "1993"), ("t.production_year", ">", "1991"))


class TestLeakageAudit:
    def test_known_dataset_overlap_counts(self):
        report = audit_all_standard_workloads()
        assert report["train_val_overlap"] == 0
        assert report["workloads"]["synthetic"]["overlap_train_90k"] == 0
        assert report["workloads"]["synthetic"]["overlap_val_10k"] == 0
        assert report["workloads"]["scale"]["overlap_train_90k"] == 181
        assert report["workloads"]["scale"]["overlap_val_10k"] == 0
        assert report["workloads"]["job-light"]["overlap_train_90k"] == 10
        assert report["workloads"]["job-light"]["overlap_val_10k"] == 0
        if "legacy_unseen_positive" in report["workloads"]:
            assert report["workloads"]["legacy_unseen_positive"]["overlap_train_90k"] >= 7


class TestMetricsAndRunner:
    def test_qerror_signed_log_and_direction(self):
        q, sq = compute_qerror(50.0, 200)
        assert q == 4.0 and sq == 4.0
        assert signed_log_error(50.0, 200) < 0
        assert error_direction(50.0, 200) == "under"
        assert error_direction(400.0, 200) == "over"
        assert error_direction(200.0, 200) == "exact"

        q0, sq0 = compute_qerror(25.0, 0)
        assert q0 is None and sq0 == 25.0

    def test_paired_bootstrap_comparison(self):
        q_good = [1.1, 1.2, 1.5, 2.0, 1.3, 1.4, 1.8, 2.2, 1.1, 1.5]
        q_bad = [2.5, 3.0, 4.0, 5.0, 2.8, 3.5, 4.5, 6.0, 2.2, 3.8]
        cmp = paired_bootstrap_comparison(q_good, q_bad, n_bootstrap=500, seed=42)
        assert cmp["win_rate"] == 1.0
        assert cmp["loss_rate"] == 0.0
        assert cmp["metrics"]["median"]["ratio"] < 1.0
        assert cmp["metrics"]["median"]["diff_ci_high"] < 0.0
        assert cmp["metrics"]["p95"]["diff_ci_high"] < 0.0

    def test_summarize_within_and_beyond_train_max(self):
        recs = [
            {
                "actual": 1000,
                "num_joins": 1,
                "num_predicates": 1,
                "any_empty_bitmap": False,
                "qerrors": {"m": 1.5},
                "shifted_qerrors": {"m": 1.5},
                "signed_log_errors": {"m": 0.405},
                "error_directions": {"m": "over"},
            },
            {
                "actual": 900_000_000,
                "num_joins": 4,
                "num_predicates": 1,
                "any_empty_bitmap": True,
                "qerrors": {"m": 10.0},
                "shifted_qerrors": {"m": 10.0},
                "signed_log_errors": {"m": -2.302},
                "error_directions": {"m": "under"},
            },
            {
                "actual": 0,
                "num_joins": 1,
                "num_predicates": 2,
                "any_empty_bitmap": True,
                "qerrors": {"m": None},
                "shifted_qerrors": {"m": 12.0},
                "signed_log_errors": {"m": 2.484},
                "error_directions": {"m": "over"},
            },
        ]
        s = summarize_per_query_records(recs, ["m"])
        assert s["positive_queries"] == 2
        assert s["zero_cardinality_queries"] == 1
        assert s["by_train_range"]["within_train_max"]["m"]["n"] == 1
        assert s["by_train_range"]["beyond_train_max"]["m"]["n"] == 1
        assert s["by_bitmap"]["empty_bitmap"]["m"]["n"] == 1
        assert s["by_bitmap"]["non_empty_bitmap"]["m"]["n"] == 1
        assert s["zero_cardinality"]["shifted_qerror"]["m"]["median"] == 12.0

    def test_fast_trainer_matches_dataloader_trainer(self):
        schema = load_schema()
        cfg = load_experiment("mscn-stable", ["epochs=2", "batch=16", "shuffle=false", "dropout=0.0"])
        rng = np.random.default_rng(0)
        n_tr, n_va = 48, 16
        s_tr = torch.from_numpy(rng.random((n_tr, 2, schema.feats[0]), dtype=np.float32))
        p_tr = torch.from_numpy(rng.random((n_tr, 2, schema.feats[1]), dtype=np.float32))
        j_tr = torch.from_numpy(rng.random((n_tr, 1, schema.feats[2]), dtype=np.float32))
        sm_tr = torch.ones((n_tr, 2, 1), dtype=torch.float32)
        pm_tr = torch.ones((n_tr, 2, 1), dtype=torch.float32)
        jm_tr = torch.ones((n_tr, 1, 1), dtype=torch.float32)
        y_tr = torch.from_numpy(rng.random((n_tr,), dtype=np.float32))

        s_va = s_tr[:n_va].clone()
        p_va = p_tr[:n_va].clone()
        j_va = j_tr[:n_va].clone()
        sm_va = sm_tr[:n_va].clone()
        pm_va = pm_tr[:n_va].clone()
        jm_va = jm_tr[:n_va].clone()
        y_va = y_tr[:n_va].clone()
        val_cards = np.exp(y_va.numpy() * (schema.max_val - schema.min_val) + schema.min_val)

        dev = torch.device("cpu")
        torch.manual_seed(123)
        m1 = build_model(schema.feats, cfg).to(dev)
        tr_loader = DataLoader(
            TensorDataset(s_tr, p_tr, j_tr, sm_tr, pm_tr, jm_tr, y_tr),
            batch_size=16, shuffle=False,
        )
        va_loader = DataLoader(TensorDataset(s_va, p_va, j_va, sm_va, pm_va, jm_va, y_va), batch_size=16)
        l1, v1, _, _ = train_model(m1, tr_loader, va_loader, val_cards, cfg, dev, schema)

        torch.manual_seed(123)
        m2 = build_model(schema.feats, cfg).to(dev)
        l2, v2, _, _ = train_model_fast(
            m2,
            (s_tr, p_tr, j_tr, sm_tr, pm_tr, jm_tr, y_tr),
            (s_va, p_va, j_va, sm_va, pm_va, jm_va, y_va),
            val_cards,
            cfg,
            dev,
            schema,
            seed=7,
            preload_gpu=False,
            verbose=False,
        )
        assert np.allclose(l1, l2, atol=1e-4)
        assert np.allclose(v1, v2, atol=1e-4)
        for k in m1.state_dict():
            assert torch.allclose(m1.state_dict()[k], m2.state_dict()[k], atol=1e-5)

        # Also verify shuffled training is strictly deterministic for a fixed seed.
        cfg_shuf = load_experiment("mscn-stable", ["epochs=2", "batch=16", "shuffle=true"])
        torch.manual_seed(123)
        ma = build_model(schema.feats, cfg_shuf).to(dev)
        la, va_c, _, _ = train_model_fast(
            ma, (s_tr, p_tr, j_tr, sm_tr, pm_tr, jm_tr, y_tr),
            (s_va, p_va, j_va, sm_va, pm_va, jm_va, y_va),
            val_cards, cfg_shuf, dev, schema, seed=7, preload_gpu=False, verbose=False,
        )
        torch.manual_seed(123)
        mb = build_model(schema.feats, cfg_shuf).to(dev)
        lb, vb_c, _, _ = train_model_fast(
            mb, (s_tr, p_tr, j_tr, sm_tr, pm_tr, jm_tr, y_tr),
            (s_va, p_va, j_va, sm_va, pm_va, jm_va, y_va),
            val_cards, cfg_shuf, dev, schema, seed=7, preload_gpu=False, verbose=False,
        )
        assert la == lb and va_c == vb_c
        for k in ma.state_dict():
            assert torch.equal(ma.state_dict()[k], mb.state_dict()[k])

    def test_workload_fingerprint_detects_tampering(self):
        rows = [
            {"query_id": "q1", "raw_sql": "SELECT COUNT(*) FROM title t;", "canonical_sql": "SELECT COUNT(*) FROM title t;", "actual": 100}
        ]
        fp1 = compute_workload_fingerprint(rows)
        rows2 = [{**rows[0], "actual": 101}]
        fp2 = compute_workload_fingerprint(rows2)
        assert fp1 != fp2


@pytest.mark.live_db
@pytest.mark.skipif(not _pg_available(), reason="Live PostgreSQL IMDb database is not reachable")
class TestLiveDBSafetyAndExactExecution:
    def test_destructive_setup_requires_explicit_opt_in(self):
        cfg = PGConfig.from_env()
        with pytest.raises(RuntimeError, match="allow_destructive"):
            create_schema(cfg)
        with pytest.raises(RuntimeError, match="allow_destructive"):
            import_tables(cfg)
        # Confirm database still intact
        with connect_pg(cfg, readonly=True) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM title;")
                assert int(cur.fetchone()[0]) == 2_528_312

    def test_grouped_star_count_matches_direct_count(self):
        sql = (
            "SELECT COUNT(*) FROM title t "
            "JOIN movie_companies mc ON t.id = mc.movie_id "
            "JOIN movie_info_idx mi_idx ON t.id = mi_idx.movie_id "
            "WHERE t.production_year > 2005 AND mc.company_type_id = 2;"
        )
        pq = parse_sql(sql)
        with connect_pg(PGConfig.from_env(), readonly=True) as conn:
            out_direct = execute_exact_cardinality(conn, pq, direct_timeout_ms=30_000)
            assert out_direct.method == "direct_count_star"
            assert out_direct.actual is not None and out_direct.actual > 0

            # Force direct timeout (1ms) to verify exact grouped fallback
            out_grouped = execute_exact_cardinality(conn, pq, direct_timeout_ms=1, grouped_timeout_ms=30_000)
            assert out_grouped.method == "exact_grouped_star_count"
            assert out_grouped.actual == out_direct.actual
            assert out_grouped.direct_timed_out is True
            assert out_grouped.timed_out is False
