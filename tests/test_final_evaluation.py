"""Automated verification tests for Branch 09 final evaluation artifacts and conventions."""
from __future__ import annotations

import json
from pathlib import Path

from lca.research import MANIFESTS_DIR, RESEARCH_RESULTS_DIR
from lca.research.branch09_final import EXPERIMENT_MATRIX, MAJOR_ARCHS_WORST20
from lca.research.metrics import compute_qerror

RES_DIR = RESEARCH_RESULTS_DIR / "09-final-evaluation"


def test_zero_cardinality_convention():
    """Verify zero-cardinality queries return None standard Q-error and max(pred, 1) shifted Q-error."""
    qe, sqe = compute_qerror(15.0, 0)
    assert qe is None
    assert sqe == 15.0
    qe2, sqe2 = compute_qerror(0.2, 0)
    assert qe2 is None
    assert sqe2 == 1.0


def test_experiment_matrix_covers_all_required_models():
    """Verify E0 through E12 are all present in the final evaluation experiment matrix."""
    keys = {k for k, _, _, _ in EXPERIMENT_MATRIX}
    required_prefixes = [f"E{i}_" for i in range(13)]
    for pref in required_prefixes:
        assert any(k.startswith(pref) for k in keys), f"Missing required model prefix {pref}"


def test_branch09_artifacts_complete_and_consistent():
    """Verify saved Branch 09 JSON/CSV summaries, failure analysis, runtime benchmarks, and figures."""
    eval_path = RES_DIR / "final_eval_summary.json"
    fail_path = RES_DIR / "failure_analysis.json"
    rt_path = RES_DIR / "runtime_benchmark.json"
    csv_path = RES_DIR / "final_eval_summary.csv"

    assert eval_path.exists() and fail_path.exists() and rt_path.exists() and csv_path.exists()

    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    wm = json.loads((MANIFESTS_DIR / "workloads_manifest.json").read_text(encoding="utf-8"))

    # Frozen test workload fingerprint must match manifest strictly
    assert ev["frozen_workload_fingerprints"]["independent_test"] == wm["workloads"]["independent_test"]["fingerprint"]
    assert ev["frozen_workload_fingerprints"]["independent_test_zero"] == wm["workloads"]["independent_test_zero"]["fingerprint"]
    assert ev["seeds"] == [1, 2, 3]

    # All required groupings present on independent_test
    ind_test = ev["workloads"]["independent_test"]["leakage_filtered"]
    assert ind_test["positive_queries"] == 1000
    for grp in ("overall", "by_joins", "by_predicates", "by_actual_range", "by_bitmap", "by_train_range"):
        assert grp in ind_test
    assert sorted(ind_test["by_joins"].keys(), key=int) == ["0", "1", "2", "3", "4"]
    assert ind_test["by_train_range"]["beyond_train_max"]["n"] == 135

    # Zero-cardinality test workload reported separately
    ind_zero = ev["workloads"]["independent_test_zero"]["original"]["zero_cardinality"]
    assert ind_zero["n"] == 50
    assert "E12_comb_attn" in ind_zero["shifted_qerror"]
    assert "E12b_comb_mscn" in ind_zero["shifted_qerror"]

    # Failure analysis completeness
    fa = json.loads(fail_path.read_text(encoding="utf-8"))
    assert fa["job_light_q59"]["actual"] == 191935
    assert fa["job_light_q59"]["train_90k_mc_company_id_22956"]["exact_equality_occurrences"] == 0
    for arch in MAJOR_ARCHS_WORST20:
        assert len(fa["worst20_independent_test"][arch]["queries"]) == 20

    # Runtime benchmark completeness
    rt = json.loads(rt_path.read_text(encoding="utf-8"))
    assert rt["postgres_runtime"]["actual_sql_execution"]["queries_attempted"] == 50
    assert rt["postgres_runtime"]["actual_sql_execution"]["sql_errors"] == 0
    assert rt["warm_single_query_models_cpu"]["E12_comb_attn"]["end_to_end_ms"]["median_ms"] > 0

    # Figures present
    fig_dir = RES_DIR / "figures"
    for stem in (
        "fig_09_overall_e0_e12",
        "fig_09_join_scaling_and_range",
        "fig_09_accuracy_vs_latency",
        "fig_09_job_light_q59_analysis",
        "fig_09_error_distributions",
    ):
        assert (fig_dir / f"{stem}.png").exists()
        assert (fig_dir / f"{stem}.pdf").exists()
