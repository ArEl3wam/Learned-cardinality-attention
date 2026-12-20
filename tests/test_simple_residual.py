"""Focused tests for Branch 16 simplified statistical estimator and Simple Residual Attention."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from lca.config import N_SAMPLES, load_experiment
from lca.data import load_schema
from lca.db import DEFAULT_SAMPLES_DIR, IMDB_TABLES, SAMPLED_COLUMNS
from lca.db.bitmaps import generate_bitmaps_for_parsed
from lca.db.dataset import SampleFingerprintMismatchError, schema_to_dict
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.research import TRAIN_MAX_CARDINALITY
from lca.research.residual import (
    compute_residual_target,
    fit_stat_context_normalizer,
    invert_residual_prediction,
    residual_qerrors,
)
from lca.research.simple_residual import (
    ESTIMATOR_NAME,
    MODEL_FAMILY,
    build_simple_residual_model,
    build_simple_stat_context,
    estimate_simple_stat_batch,
    load_table_sizes,
    predict_simple_residual_ckpt,
    statistical_estimate,
    statistical_estimate_components,
)
from lca.research.workloads import load_workload_queries


def _synth_store(seed: int = 17) -> SampleStore:
    rng = np.random.default_rng(seed)
    raw = {}
    for t in IMDB_TABLES:
        cols = {}
        for c in SAMPLED_COLUMNS[t]:
            cols[c] = list(range(1, N_SAMPLES + 1)) if c == "id" else rng.integers(1, 50, size=N_SAMPLES).tolist()
        raw[t] = cols
    return SampleStore.from_raw_rows(raw, seed=seed)


class TestSimplifiedStatisticalEstimator:
    def test_load_table_sizes_matches_catalog(self):
        sizes = load_table_sizes()
        assert sizes == {
            "title": 2_528_312,
            "movie_companies": 2_609_129,
            "cast_info": 36_244_344,
            "movie_info": 14_835_720,
            "movie_info_idx": 1_380_035,
            "movie_keyword": 4_523_930,
        }

    def test_single_table_queries_including_non_title_tables(self):
        sizes = load_table_sizes()
        for tbl in IMDB_TABLES:
            bm = np.zeros(1000, dtype=np.uint8)
            bm[:250] = 1
            log_c, log_j, log_sel, n_empty = statistical_estimate_components([tbl], [bm], sizes)
            expected_log_j = math.log(sizes[tbl])
            expected_log_sel = math.log((250 + 0.5) / 1001.0)
            expected_log_c = max(expected_log_j + expected_log_sel, 0.0)
            assert math.isclose(log_j, expected_log_j, rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(log_sel, expected_log_sel, rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(log_c, expected_log_c, rel_tol=0.0, abs_tol=1e-12)
            assert n_empty == 0
            assert math.isclose(statistical_estimate([tbl], [bm], sizes), expected_log_c, abs_tol=1e-12)

    def test_uniform_jeffreys_smoothing_including_full_and_empty_bitmaps(self):
        sizes = load_table_sizes()
        tables = ["title t", "cast_info ci", "movie_companies mc"]
        bm_full = np.ones(1000, dtype=np.uint8)
        bm_part = np.zeros(1000, dtype=np.uint8)
        bm_part[:100] = 1
        bm_empty = np.zeros(1000, dtype=np.uint8)

        log_c, log_j, log_sel, n_empty = statistical_estimate_components(
            tables, [bm_full, bm_part, bm_empty], sizes
        )

        # k = 2 joins => prod(N_i) / N_title^2
        expected_log_j = (
            math.log(sizes["title"])
            + math.log(sizes["cast_info"])
            + math.log(sizes["movie_companies"])
            - 2 * math.log(sizes["title"])
        )
        # Uniform Jeffreys smoothing applied to ALL tables, including full (1000) and empty (0)
        expected_log_sel = (
            math.log(1000.5 / 1001.0)
            + math.log(100.5 / 1001.0)
            + math.log(0.5 / 1001.0)
        )
        expected_log_c = max(expected_log_j + expected_log_sel, 0.0)

        assert math.isclose(log_j, expected_log_j, abs_tol=1e-12)
        assert math.isclose(log_sel, expected_log_sel, abs_tol=1e-12)
        assert math.isclose(log_c, expected_log_c, abs_tol=1e-12)
        assert n_empty == 1

    def test_empty_bitmaps_clamped_at_zero_with_no_alternative_path(self):
        sizes = load_table_sizes()
        # Multiple empty bitmaps push log_j + log_sel below 0 => clamped to 0.0
        tables = ["title t", "movie_info_idx mi_idx", "movie_companies mc"]
        bms = [np.zeros(1000, dtype=np.uint8) for _ in tables]
        log_c, log_j, log_sel, n_empty = statistical_estimate_components(tables, bms, sizes)
        assert log_j + log_sel < 0.0
        assert log_c == 0.0
        assert n_empty == 3

        # Context records empty bitmap indicators purely as neural inputs
        batch = estimate_simple_stat_batch([tables], [np.stack(bms)], sizes)
        ctx = build_simple_stat_context(batch, [tables])
        assert ctx.shape == (1, 5)
        assert ctx[0, 0] == pytest.approx(1.0)  # any_empty_bitmap
        assert ctx[0, 1] == pytest.approx(1.0)  # frac_empty_bitmaps = 3/3
        assert ctx[0, 2] == pytest.approx(math.log(0.5 / 1001.0), abs=1e-5)  # mean_log_sel
        assert ctx[0, 3] == pytest.approx(0.0)  # log_C_base
        assert ctx[0, 4] == pytest.approx(log_j, abs=1e-4)  # log_J

    def test_table_permutation_invariance(self):
        sizes = load_table_sizes()
        b1 = np.ones(1000, dtype=np.uint8)
        b2 = np.zeros(1000, dtype=np.uint8)
        b2[:652] = 1
        b3 = np.zeros(1000, dtype=np.uint8)
        b3[:155] = 1

        res_a = statistical_estimate_components(["title t", "cast_info ci", "movie_info mi"], [b1, b2, b3], sizes)
        res_b = statistical_estimate_components(["movie_info mi", "title t", "cast_info ci"], [b3, b1, b2], sizes)
        for a, b in zip(res_a, res_b):
            assert a == pytest.approx(b, abs=1e-12)

    def test_scale_q54_and_job_light_q59_seed42_values(self):
        if not (DEFAULT_SAMPLES_DIR / "manifest.json").exists():
            pytest.skip("Local seed42 sample store not present")
        store = SampleStore.load(DEFAULT_SAMPLES_DIR)
        sizes = load_table_sizes()

        # Scale Query 54 (1-based => index 53)
        q54 = load_workload_queries("scale")[53]
        assert q54["query_id"] == "scale_0054"
        assert int(q54["actual"]) == 464_212_226_736
        pq54 = parse_sql(q54["raw_sql"])
        bm54 = generate_bitmaps_for_parsed(pq54, store)
        matches54 = {t: int(bm54[i].sum()) for i, t in enumerate(pq54.tables)}
        assert matches54["cast_info ci"] == 652
        log_c, log_j, _, n_empty = statistical_estimate_components(pq54.tables, bm54, sizes)
        assert n_empty == 0
        assert round(math.exp(log_j)) == 392_706_692
        assert round(math.exp(log_c)) == 255_474_056

        # JOB-light Query 59 (1-based => index 58)
        q59 = load_workload_queries("job-light")[58]
        assert q59["query_id"] == "job-light_0059"
        assert int(q59["actual"]) == 191_935
        pq59 = parse_sql(q59["raw_sql"])
        bm59 = generate_bitmaps_for_parsed(pq59, store)
        matches59 = {t: int(bm59[i].sum()) for i, t in enumerate(pq59.tables)}
        assert matches59["movie_companies mc"] == 0
        log_c59, log_j59, _, n_empty59 = statistical_estimate_components(pq59.tables, bm59, sizes)
        assert n_empty59 == 1
        assert round(math.exp(log_j59)) == 392_706_692
        assert math.exp(log_c59) == pytest.approx(1292.47, rel=1e-3)


class TestSimpleResidualReconstructionAndInference:
    def test_residual_target_and_reconstruction_roundtrip_beyond_train_max(self):
        sizes = load_table_sizes()
        tables = ["title t", "movie_companies mc", "cast_info ci", "movie_info mi", "movie_keyword mk"]
        bms = [np.ones(1000, dtype=np.uint8) for _ in range(5)]
        bms[2][652:] = 0
        log_c_base = np.array([statistical_estimate(tables, bms, sizes)], dtype=np.float64)
        actual = np.array([464_212_226_736], dtype=np.float64)

        r_target = compute_residual_target(actual, log_c_base)
        pred_card = invert_residual_prediction(r_target, log_c_base)
        assert pred_card[0] > TRAIN_MAX_CARDINALITY * 1000
        assert pred_card[0] == pytest.approx(actual[0], rel=1e-5)
        assert residual_qerrors(r_target, log_c_base, actual)[0] < 1.0001

    def test_numerical_safety_guard_clamps_extreme_residuals(self):
        log_base = np.array([10.0, 20.0], dtype=np.float64)
        extreme_res = np.array([-100.0, 100.0], dtype=np.float64)
        pred = invert_residual_prediction(extreme_res, log_base, max_log_card=40.0)
        assert np.all(np.isfinite(pred))
        assert pred[0] == 1.0
        assert pred[1] == pytest.approx(round(math.exp(40.0)), rel=1e-9)

    def test_checkpoint_inference_uses_simplified_estimator_and_enforces_fingerprint(self, tmp_path):
        schema = load_schema()
        store = _synth_store(seed=17)
        other_store = _synth_store(seed=99)
        sizes = load_table_sizes()

        queries = [
            parse_sql("SELECT COUNT(*) FROM cast_info ci WHERE ci.role_id > 5;"),
            parse_sql(
                "SELECT COUNT(*) FROM title t, cast_info ci, movie_companies mc "
                "WHERE t.id = ci.movie_id AND t.id = mc.movie_id AND ci.role_id = 999;"
            ),
        ]
        bms = [generate_bitmaps_for_parsed(pq, store) for pq in queries]
        tables_list = [pq.tables for pq in queries]
        stat_batch = estimate_simple_stat_batch(tables_list, bms, sizes)
        ctx_raw = build_simple_stat_context(stat_batch, tables_list)
        stat_norm = fit_stat_context_normalizer(ctx_raw, mode="full")

        cfg = load_experiment("attn-stable")
        cfg.update({"residual_loss": "huber", "huber_delta": 1.0, "stat_context_mode": "full", "output_act": "none"})
        model = build_simple_residual_model(schema.feats, stat_norm.dim, cfg)
        # Zero out final layer weights & bias so predicted residual is identically 0.0
        with torch.no_grad():
            model.out[-1].weight.zero_()
            model.out[-1].bias.zero_()

        ckpt_path = tmp_path / "simple_zero_res.pt"
        torch.save(
            {
                "format_version": 2,
                "model_family": MODEL_FAMILY,
                "estimator": ESTIMATOR_NAME,
                "config": cfg,
                "schema": schema_to_dict(schema),
                "stat_context_normalizer": stat_norm.to_dict(),
                "table_sizes": sizes,
                "sample_fingerprint": store.fingerprint,
                "sample_seed": store.seed,
                "seed": 1,
                "model_state": model.state_dict(),
            },
            ckpt_path,
        )

        # With zero residual, reconstructed prediction must match rounded exp(simple_log_C_base) exactly!
        preds, pred_res, out_stat, info = predict_simple_residual_ckpt(
            ckpt_path, queries, bms, store, torch.device("cpu")
        )
        assert np.allclose(pred_res, 0.0, atol=1e-6)
        expected = np.maximum(np.round(np.exp(stat_batch["log_cardinality"])), 1.0)
        assert np.allclose(preds, expected)
        assert np.allclose(out_stat["log_cardinality"], stat_batch["log_cardinality"])
        assert info["params"] == 1_194_977

        # Fingerprint mismatch must raise
        with pytest.raises(SampleFingerprintMismatchError):
            predict_simple_residual_ckpt(ckpt_path, queries, bms, other_store, torch.device("cpu"))
