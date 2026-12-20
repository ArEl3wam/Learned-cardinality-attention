"""Regression tests for Branch 10 evaluation corrections.

Covers:
1. Programmatic JOB-light Query #59 counterfactual generation and predicate-substitution guards.
2. Statistical significance (`paired_bootstrap_comparison`, paired permutation test, ties,
   identical arrays, constant arrays, clearly superior/inferior models, order-swap invariance,
   fixed-seed reproducibility, multi-seed query-clustering, Holm-Bonferroni correction).
3. PostgreSQL EXPLAIN v2 cache validation and invalidation (SQL change, workload fingerprint
   mismatch, DB metadata digest mismatch, legacy v1 cache rejection).
4. Branch 10 artifact completeness and internal consistency (when present).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from lca.config import ROOT
from lca.db.parser import parse_sql
from lca.research import RESEARCH_RESULTS_DIR
from lca.research.canonicalize import canonicalize_parsed
from lca.research.counterfactuals import (
    build_incremental_join_chain,
    build_predicate_counterfactuals,
    build_single_table_queries,
    drop_predicate_from_query,
    drop_table_from_query,
    validate_counterfactual_preservation,
)
from lca.research.metrics import (
    aggregate_seed_dicts,
    benjamini_hochberg_adjust,
    holm_bonferroni_adjust,
    paired_bootstrap_comparison,
)
from lca.research.runner import compute_pg_metadata_digest, make_postgres_estimator


def _load_job_light_q59_sql() -> str:
    lines = [
        line.strip()
        for line in (ROOT / "workloads" / "job-light.sql").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 70
    return lines[58]  # 1-based Query #59


class TestJobLightQ59CounterfactualRegression:
    def test_q59_original_predicate_and_token_count(self):
        sql59 = _load_job_light_q59_sql()
        pq59 = parse_sql(sql59)
        assert pq59.num_joins == 4
        assert len(pq59.tables) == 5
        assert pq59.num_predicates == 4
        # Total Transformer tokens = 5 tables + 4 predicates + 4 joins = 13 (NOT 14)
        assert len(pq59.tables) + len(pq59.predicates) + len(pq59.joins) == 13

        pred_triplets = {tuple(p.as_triplet()) for p in pq59.predicates}
        assert ("t.production_year", ">", "2010") in pred_triplets
        assert ("t.production_year", ">", "2000") not in pred_triplets
        assert ("t.production_year", "<", "2005") not in pred_triplets

    def test_single_table_queries_preserve_exact_q59_predicates(self):
        pq59 = parse_sql(_load_job_light_q59_sql())
        single = build_single_table_queries(pq59)
        assert set(single.keys()) == {"title", "movie_info", "movie_companies", "cast_info", "movie_keyword"}
        assert single["title"]["predicates"] == [["t.production_year", ">", "2010"]]
        assert "2010" in single["title"]["filtered_sql"]
        assert "2000" not in single["title"]["filtered_sql"]
        assert "2005" not in single["title"]["filtered_sql"]
        assert single["movie_keyword"]["predicates"] == []

    def test_incremental_join_chain_preserves_year_gt_2010_at_every_step(self):
        pq59 = parse_sql(_load_job_light_q59_sql())
        chain = build_incremental_join_chain(pq59, child_order=("mc", "mi", "ci", "mk"))
        assert len(chain) == 4
        for step in chain:
            assert ["t.production_year", ">", "2010"] in step["predicates"]
            assert "2000" not in step["sql"]
            assert "2005" not in step["sql"]
        # Final step must match original Q59 canonically
        assert canonicalize_parsed(parse_sql(chain[-1]["sql"])).signature == canonicalize_parsed(pq59).signature

    def test_programmatic_counterfactuals_remove_exactly_one_predicate(self):
        pq59 = parse_sql(_load_job_light_q59_sql())
        cfs = build_predicate_counterfactuals(pq59, drop_tables=("movie_keyword mk",))
        expected_keys = {
            "full_query",
            "drop_ci_role_id",
            "drop_mi_info_type_id",
            "drop_t_production_year",
            "drop_mc_company_id",
            "drop_mk_table_3joins",
        }
        assert set(cfs.keys()) == expected_keys

        # Every counterfactual except drop_t_production_year MUST preserve t.production_year > 2010!
        for k, entry in cfs.items():
            cf_pq = entry["parsed"]
            preds = {tuple(p.as_triplet()) for p in cf_pq.predicates}
            assert ("t.production_year", ">", "2000") not in preds
            assert ("t.production_year", "<", "2005") not in preds
            if k == "drop_t_production_year":
                assert ("t.production_year", ">", "2010") not in preds
                assert cf_pq.num_predicates == 3
            elif k == "full_query":
                assert ("t.production_year", ">", "2010") in preds
                assert cf_pq.num_predicates == 4
            elif k == "drop_mk_table_3joins":
                assert ("t.production_year", ">", "2010") in preds
                assert cf_pq.num_joins == 3
                assert cf_pq.num_predicates == 4
            else:
                assert ("t.production_year", ">", "2010") in preds
                assert cf_pq.num_predicates == 3

    def test_validator_detects_wrong_predicate_substitution(self):
        """Regression guard: substituting t.production_year>2010 with >2000 AND <2005 MUST raise."""
        pq59 = parse_sql(_load_job_light_q59_sql())
        mc_pred = [p for p in pq59.predicates if p.column == "mc.company_id"][0]

        # Reconstruct the exact buggy Branch 09 drop_mc_company_id query
        buggy_sql = (
            "SELECT COUNT(*) FROM title t, movie_info mi, movie_companies mc, cast_info ci, movie_keyword mk "
            "WHERE t.id=mi.movie_id AND t.id=mc.movie_id AND t.id=ci.movie_id AND t.id=mk.movie_id "
            "AND ci.role_id=2 AND mi.info_type_id=16 AND t.production_year>2000 AND t.production_year<2005;"
        )
        buggy_pq = parse_sql(buggy_sql)
        with pytest.raises(AssertionError, match="Predicate substitution/drift detected"):
            validate_counterfactual_preservation(pq59, buggy_pq, dropped_predicates=[mc_pred])

        # Also catch wrong predicate substitution when dropping mk table
        buggy_mk_sql = (
            "SELECT COUNT(*) FROM title t, movie_info mi, movie_companies mc, cast_info ci "
            "WHERE t.id=mi.movie_id AND t.id=mc.movie_id AND t.id=ci.movie_id "
            "AND ci.role_id=2 AND mi.info_type_id=16 AND t.production_year>2000 AND t.production_year<2005 "
            "AND mc.company_id=22956;"
        )
        with pytest.raises(AssertionError, match="Predicate substitution/drift detected"):
            validate_counterfactual_preservation(pq59, parse_sql(buggy_mk_sql), dropped_tables=["movie_keyword mk"])


class TestStatisticalSignificanceCorrections:
    def test_identical_arrays_return_no_evidence_of_difference(self):
        a = [1, 2, 5, 13, 144]
        b = [1, 2, 5, 13, 144]
        res = paired_bootstrap_comparison(a, b, n_bootstrap=2000, n_permutations=2000, seed=42)
        assert res["n_queries"] == 5
        assert res["unit_of_observation"] == "query"
        assert res["wins"] == 0 and res["losses"] == 0 and res["ties"] == 5
        assert res["tie_rate"] == 1.0
        assert res["non_tie_win_rate"] is None
        assert res["mean_log_qerror_diff"] == 0.0
        assert res["mean_log_qerror_diff_p_value"] == 1.0
        assert res["cohens_dz_log_qerror"] == 0.0
        for m in ("median", "geo_mean", "p90", "p95", "p99", "mean"):
            md = res["metrics"][m]
            assert md["diff"] == 0.0
            assert md["diff_ci_low"] == 0.0 and md["diff_ci_high"] == 0.0
            assert md["ratio"] == 1.0
            assert md["ratio_ci_low"] == 1.0 and md["ratio_ci_high"] == 1.0
            assert md["p_value_two_sided"] == 1.0
            assert md["bootstrap_ci_excludes_null"] is False

    def test_constant_equal_and_constant_unequal_arrays(self):
        # Constant equal
        c1 = [3.5] * 25
        res_eq = paired_bootstrap_comparison(c1, c1, n_bootstrap=2000, n_permutations=2000, seed=42)
        assert res_eq["metrics"]["geo_mean"]["p_value_two_sided"] == 1.0
        assert res_eq["metrics"]["p95"]["p_value_two_sided"] == 1.0
        assert res_eq["cohens_dz_log_qerror"] == 0.0

        # Constant unequal (clearly superior model A vs B across 25 queries)
        c_low = [2.0] * 25
        c_high = [10.0] * 25
        res_diff = paired_bootstrap_comparison(c_low, c_high, n_bootstrap=2000, n_permutations=2000, seed=42)
        assert res_diff["win_rate"] == 1.0
        assert res_diff["metrics"]["geo_mean"]["ratio"] == 0.2
        # Finite-resampling floor: p >= 1 / (R + 1), never 0.0!
        floor = 1.0 / (2000 + 1)
        assert res_diff["metrics"]["geo_mean"]["p_value_two_sided"] >= round(floor, 6) - 1e-6
        assert res_diff["metrics"]["geo_mean"]["p_value_two_sided"] < 0.005

    def test_clearly_superior_and_clearly_inferior_models(self):
        rng = np.random.default_rng(123)
        q_good = np.exp(rng.uniform(0.05, 0.8, size=120))
        q_bad = q_good * np.exp(rng.uniform(0.5, 1.5, size=120))

        sup = paired_bootstrap_comparison(q_good, q_bad, n_bootstrap=2000, n_permutations=2000, seed=42)
        inf = paired_bootstrap_comparison(q_bad, q_good, n_bootstrap=2000, n_permutations=2000, seed=42)

        assert sup["win_rate"] == 1.0
        assert sup["metrics"]["geo_mean"]["ratio"] < 1.0
        assert sup["metrics"]["geo_mean"]["ratio_ci_high"] < 1.0
        assert sup["metrics"]["p95"]["ratio"] < 1.0
        assert sup["cohens_dz_log_qerror"] < -1.0
        assert 0.0 < sup["metrics"]["geo_mean"]["p_value_two_sided"] <= 0.001

        assert inf["loss_rate"] == 1.0
        assert inf["metrics"]["geo_mean"]["ratio"] > 1.0
        assert inf["metrics"]["geo_mean"]["ratio_ci_low"] > 1.0
        assert inf["cohens_dz_log_qerror"] > 1.0
        assert 0.0 < inf["metrics"]["geo_mean"]["p_value_two_sided"] <= 0.001

    def test_partial_ties_handling(self):
        # 50 identical ties + 50 clear wins for model A
        ties_part = np.linspace(1.1, 10.0, 50)
        wins_a = np.linspace(1.2, 5.0, 50)
        wins_b = wins_a * 2.5
        a = np.concatenate([ties_part, wins_a])
        b = np.concatenate([ties_part, wins_b])

        res = paired_bootstrap_comparison(a, b, n_bootstrap=2000, n_permutations=2000, seed=42)
        assert res["ties"] == 50
        assert res["wins"] == 50
        assert res["losses"] == 0
        assert res["tie_rate"] == 0.5
        assert res["non_tie_win_rate"] == 1.0
        assert res["metrics"]["geo_mean"]["ratio"] < 1.0
        assert 0.0 < res["metrics"]["geo_mean"]["p_value_two_sided"] <= 0.001

    def test_swapping_model_order_exact_symmetry(self):
        rng = np.random.default_rng(999)
        a = np.exp(rng.normal(0.8, 0.7, size=(3, 80)).clip(0.0))
        b = np.exp(rng.normal(1.0, 0.8, size=(3, 80)).clip(0.0))

        r_ab = paired_bootstrap_comparison(a, b, n_bootstrap=2000, n_permutations=2000, seed=42)
        r_ba = paired_bootstrap_comparison(b, a, n_bootstrap=2000, n_permutations=2000, seed=42)

        assert r_ab["wins"] == r_ba["losses"]
        assert r_ab["losses"] == r_ba["wins"]
        assert r_ab["ties"] == r_ba["ties"]
        assert r_ab["mean_log_qerror_diff"] == pytest.approx(-r_ba["mean_log_qerror_diff"], abs=1e-5)
        assert r_ab["mean_log_qerror_diff_p_value"] == r_ba["mean_log_qerror_diff_p_value"]
        assert r_ab["cohens_dz_log_qerror"] == pytest.approx(-r_ba["cohens_dz_log_qerror"], abs=1e-4)

        for m in ("median", "geo_mean", "p90", "p95", "p99", "mean"):
            ma, mb = r_ab["metrics"][m], r_ba["metrics"][m]
            assert ma["p_value_two_sided"] == mb["p_value_two_sided"]
            assert ma["diff"] == pytest.approx(-mb["diff"], abs=1e-4)
            assert ma["diff_ci_low"] == pytest.approx(-mb["diff_ci_high"], abs=1e-4)
            assert ma["diff_ci_high"] == pytest.approx(-mb["diff_ci_low"], abs=1e-4)
            assert ma["ratio"] == pytest.approx(1.0 / mb["ratio"], rel=1e-3)
            assert ma["ratio_ci_low"] == pytest.approx(1.0 / mb["ratio_ci_high"], rel=1e-3)
            assert ma["ratio_ci_high"] == pytest.approx(1.0 / mb["ratio_ci_low"], rel=1e-3)

    def test_reproducibility_with_fixed_seed(self):
        rng = np.random.default_rng(77)
        a = np.exp(rng.uniform(0.1, 2.0, size=60))
        b = np.exp(rng.uniform(0.2, 2.1, size=60))
        r1 = paired_bootstrap_comparison(a, b, n_bootstrap=2000, n_permutations=2000, seed=12345)
        r2 = paired_bootstrap_comparison(a, b, n_bootstrap=2000, n_permutations=2000, seed=12345)
        assert r1 == r2

    def test_multiseed_query_unit_and_headline_alignment(self):
        """Ensure 3 seeds for 50 queries are treated as n_queries=50 (not 150) and align with headline seed-mean."""
        rng = np.random.default_rng(314)
        a = np.exp(rng.uniform(0.1, 3.0, size=(3, 50)))
        b = np.exp(rng.uniform(0.3, 3.5, size=(3, 50)))

        res = paired_bootstrap_comparison(a, b, n_bootstrap=2000, n_permutations=2000, seed=42)
        assert res["n_queries"] == 50
        assert res["unit_of_observation"] == "query"
        assert res["n_seeds_model"] == 3
        assert res["n_seeds_baseline"] == 3
        assert res["target_statistic"] == "seed_mean_of_metrics"
        assert "per_query_seed_geomean" in res

        # Exact alignment with mean across seeds of per-seed P95 and GeoMean!
        expected_p95_a = float(np.mean([np.percentile(a[s], 95) for s in range(3)]))
        expected_p95_b = float(np.mean([np.percentile(b[s], 95) for s in range(3)]))
        assert res["metrics"]["p95"]["model"] == pytest.approx(expected_p95_a, abs=1e-3)
        assert res["metrics"]["p95"]["baseline"] == pytest.approx(expected_p95_b, abs=1e-3)
        assert res["metrics"]["p95"]["ratio"] == pytest.approx(expected_p95_a / expected_p95_b, abs=1e-3)

    def test_multiple_comparison_and_seed_std_ddof1(self):
        ps = [0.0001, 0.015, 0.04, 0.5]
        holm = holm_bonferroni_adjust(ps)
        assert holm == [0.0004, 0.045, 0.08, 0.5]
        bh = benjamini_hochberg_adjust(ps)
        assert bh == [0.0004, 0.03, 0.053333, 0.5]

        agg = aggregate_seed_dicts([{"p95": 10.0}, {"p95": 20.0}, {"p95": 30.0}], keys=("p95",))
        assert agg["p95"]["mean"] == 20.0
        # Unbiased sample std (ddof=1) of [10, 20, 30] is 10.0; ddof=0 is 8.165
        assert agg["p95"]["std"] == 10.0
        assert agg["p95"]["std_ddof0"] == pytest.approx(8.165, abs=1e-3)


class TestPostgresCacheValidation:
    def test_pg_cache_invalidation_on_sql_fingerprint_metadata_and_legacy_v1(self, tmp_path: Path, monkeypatch):
        calls = {"count": 0}

        def fake_estimate_pg(_conn, parsed):
            calls["count"] += 1
            return float(100 * calls["count"]), 0.5, 0.1

        monkeypatch.setattr("lca.research.runner.estimate_pg_cardinality", fake_estimate_pg)

        cache_file = tmp_path / "test_pg_cache.json"
        pq1 = parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year > 2010;")
        pq2 = parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year > 2005;")
        meta_v1 = {"server_version": "16.8", "planner_settings": {"work_mem": "64MB"}, "table_stats": {"title": {"reltuples": 2528312}}}
        meta_v2 = {"server_version": "16.8", "planner_settings": {"work_mem": "128MB"}, "table_stats": {"title": {"reltuples": 2528312}}}

        # 1. Cold write -> miss
        est1 = make_postgres_estimator(
            None, cache_path=cache_file, workload_name="w", workload_fingerprint="fp_A", db_metadata=meta_v1
        )
        v1, _ = est1.predict_single(pq1, np.empty((0, 0)), {"query_id": "q1"})
        est1.metadata["flush_cache"]()
        assert v1 == 100.0
        assert est1.metadata["cache_stats"]["misses"] == 1

        # 2. Exact match -> cache hit (no new PG call!)
        est2 = make_postgres_estimator(
            None, cache_path=cache_file, workload_name="w", workload_fingerprint="fp_A", db_metadata=meta_v1
        )
        v2, _ = est2.predict_single(pq1, np.empty((0, 0)), {"query_id": "q1"})
        assert v2 == 100.0
        assert est2.metadata["cache_stats"]["hits"] == 1
        assert calls["count"] == 1

        # 3. Same query_id ("q1") but DIFFERENT SQL -> entry mismatch -> cache miss!
        v3, _ = est2.predict_single(pq2, np.empty((0, 0)), {"query_id": "q1"})
        assert v3 == 200.0
        assert est2.metadata["cache_stats"]["entry_mismatches"] == 1
        assert calls["count"] == 2

        # 4. Different workload fingerprint -> whole cache invalidated!
        est3 = make_postgres_estimator(
            None, cache_path=cache_file, workload_name="w", workload_fingerprint="fp_B", db_metadata=meta_v1
        )
        assert est3.metadata["cache_stats"]["invalidated"] is True
        assert est3.metadata["cache_stats"]["invalidated_reason"] == "workload_fingerprint_mismatch"

        # 5. Different DB metadata / planner settings -> whole cache invalidated!
        est4 = make_postgres_estimator(
            None, cache_path=cache_file, workload_name="w", workload_fingerprint="fp_A", db_metadata=meta_v2
        )
        assert est4.metadata["cache_stats"]["invalidated"] is True
        assert est4.metadata["cache_stats"]["invalidated_reason"] == "db_metadata_digest_mismatch"

        # 6. Legacy v1 cache (keyed only by query_id) -> invalidated cleanly!
        legacy_file = tmp_path / "legacy_cache.json"
        legacy_file.write_text(json.dumps({"q1": {"estimate": 999.0}}), encoding="utf-8")
        est5 = make_postgres_estimator(
            None, cache_path=legacy_file, workload_name="w", workload_fingerprint="fp_A", db_metadata=meta_v1
        )
        assert est5.metadata["cache_stats"]["invalidated"] is True
        assert est5.metadata["cache_stats"]["invalidated_reason"] == "legacy_or_unknown_cache_format"
        v5, _ = est5.predict_single(pq1, np.empty((0, 0)), {"query_id": "q1"})
        assert v5 == 300.0


def test_branch10_artifacts_complete_and_consistent():
    """Verify Branch 10 corrected failure analysis, statistical summary, audit, runtime, and figures."""
    d10 = RESEARCH_RESULTS_DIR / "10-evaluation-corrections"
    q59_path = d10 / "q59_corrected_failure_analysis.json"
    st_path = d10 / "corrected_statistical_summary.json"
    audit_path = d10 / "pipeline_audit.json"
    rt_path = d10 / "runtime_benchmark_corrected.json"
    csv_path = d10 / "corrected_paired_comparisons.csv"
    assert q59_path.exists() and st_path.exists() and audit_path.exists() and rt_path.exists() and csv_path.exists()

    q59 = json.loads(q59_path.read_text(encoding="utf-8"))
    assert q59["token_count"] == 13
    assert q59["pg_ground_truth"]["table_ground_truth"]["title"]["filtered_rows"] == 391666
    assert q59["pg_ground_truth"]["join_chain_counts"]["t_join_mc"] == 37
    assert q59["pg_ground_truth"]["join_chain_counts"]["t_join_mc_mi_ci"] == 2967
    assert q59["pg_ground_truth"]["join_chain_counts"]["full_5way_filtered"] == 191935
    for k, cf in q59["predicate_counterfactuals"].items():
        assert "2005" not in cf["sql"]
        if k != "drop_t_production_year":
            assert "2010" in cf["sql"]

    st = json.loads(st_path.read_text(encoding="utf-8"))
    assert st["bootstrap_resamples"] >= 10_000
    assert st["permutation_resamples"] >= 10_000
    assert st["unit_of_observation"] == "query"
    p_e12_e12b = st["paired_comparisons_clean"]["independent_test"]["E12_comb_attn__vs__E12b_comb_mscn"]
    assert p_e12_e12b["metrics"]["p95"]["p_value_two_sided"] >= p_e12_e12b["p_value_floor"]
    assert "p_value_holm" in p_e12_e12b["metrics"]["geo_mean"]

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["checkpoint_param_mismatches"] == 0
    assert all(v == 0 for v in audit["sample_bitmap_mismatches"].values())
    assert audit["branch_test_set_access_history"]["01-benchmark-corrections"]["evaluated_independent_test"] is True

    rt = json.loads(rt_path.read_text(encoding="utf-8"))
    assert "E10b_mscn_matched_residual" in rt["warm_single_query_models_cpu"]

    fig_dir = d10 / "figures"
    for stem in ("fig_10_job_light_q59_corrected", "fig_10_corrected_paired_cis"):
        assert (fig_dir / f"{stem}.png").exists()
        assert (fig_dir / f"{stem}.pdf").exists()

