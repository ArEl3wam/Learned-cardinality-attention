"""Tests for Branch 07: residual target transformation/inversion, numerical stability, and invariances."""
from __future__ import annotations

import numpy as np
import torch

from lca.config import N_SAMPLES, load_experiment
from lca.data import load_schema
from lca.db import IMDB_TABLES, SAMPLED_COLUMNS
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.research import TRAIN_MAX_CARDINALITY
from lca.research.branch07_residual import build_residual_model
from lca.research.fanout import StatisticalFanoutEstimator, extract_join_statistics_from_training
from lca.research.residual import (
    build_stat_context_features,
    compute_residual_loss,
    compute_residual_target,
    fit_stat_context_normalizer,
    invert_residual_prediction,
    residual_qerrors,
)


def _synth_store(seed: int = 31) -> SampleStore:
    rng = np.random.default_rng(seed)
    raw = {}
    for t in IMDB_TABLES:
        cols = {}
        for c in SAMPLED_COLUMNS[t]:
            cols[c] = list(range(1, N_SAMPLES + 1)) if c == "id" else rng.integers(1, 50, size=N_SAMPLES).tolist()
        raw[t] = cols
    return SampleStore.from_raw_rows(raw, seed=seed)


class TestResidualLearning:
    def test_residual_target_and_exact_inversion_including_billions(self):
        actuals = np.array([1, 42, 191_935, 460_456_073, 9_537_310_863, 450_000_000_000], dtype=np.float64)
        log_base = np.array([0.0, 5.2, 10.0, 19.9, 22.5, 26.8], dtype=np.float64)
        target = compute_residual_target(actuals, log_base)
        recovered = invert_residual_prediction(target, log_base)
        # Roundtrip exact within 1e-5 relative error (float32 residual precision)
        assert np.allclose(recovered, actuals, rtol=1e-5)
        assert np.all(residual_qerrors(target, log_base, actuals) < 1.0001)
        # Confirms predictions freely exceed TRAIN_MAX_CARDINALITY without sigmoid ceiling
        assert recovered[-1] > TRAIN_MAX_CARDINALITY * 500

    def test_residual_losses_numerical_stability(self):
        pred = torch.tensor([0.0, 25.0, -25.0, 100.0], requires_grad=True)
        targ = torch.tensor([0.5, -10.0, 10.0, -50.0])
        for loss_name in ("logmse", "huber", "qerror", "l1"):
            loss = compute_residual_loss({"residual_loss": loss_name, "huber_delta": 1.0}, pred, targ)
            assert torch.isfinite(loss).all()
            loss.backward()
            assert torch.isfinite(pred.grad).all()
            pred.grad.zero_()

    def test_permutation_and_padding_invariance_both_residual_models(self):
        schema = load_schema()
        store = _synth_store()
        stats = extract_join_statistics_from_training()
        stat_est = StatisticalFanoutEstimator(stats, mode="pairwise")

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
        qs = parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year > 20;")

        bma = generate_bitmaps_for_parsed(qa, store)
        bmb = generate_bitmaps_for_parsed(qb, store)
        bms = generate_bitmaps_for_parsed(qs, store)

        sb_all = stat_est.estimate_batch([qa.tables, qs.tables], [bma, bms])
        ctx_all = build_stat_context_features(sb_all, [qa.tables, qs.tables], mode="reliability")
        norm = fit_stat_context_normalizer(ctx_all, mode="reliability")

        sb_a = stat_est.estimate_batch([qa.tables], [bma])
        sb_b = stat_est.estimate_batch([qb.tables], [bmb])
        sb_s = stat_est.estimate_batch([qs.tables], [bms])

        ca = torch.from_numpy(norm.transform(build_stat_context_features(sb_a, [qa.tables], mode="reliability")))
        cb = torch.from_numpy(norm.transform(build_stat_context_features(sb_b, [qb.tables], mode="reliability")))
        cs = torch.from_numpy(norm.transform(build_stat_context_features(sb_s, [qs.tables], mode="reliability")))
        csb = torch.cat([cs, ca], dim=0)

        ta = (*encode_parsed_queries([qa], [bma], schema), ca)
        tb = (*encode_parsed_queries([qb], [bmb], schema), cb)
        ts1 = (*encode_parsed_queries([qs], [bms], schema), cs)
        tsb = (*encode_parsed_queries([qs, qa], [bms, bma], schema), csb)

        for exp in ("mscn-stable", "attn-stable"):
            torch.manual_seed(5)
            m = build_residual_model(schema.feats, norm.dim, load_experiment(exp)).eval()
            with torch.no_grad():
                oa = float(m(*ta).item())
                ob = float(m(*tb).item())
                o1 = float(m(*ts1).item())
                o2 = float(m(*tsb).view(-1)[0].item())
            assert abs(oa - ob) < 1e-5
            assert abs(o1 - o2) < 1e-5
