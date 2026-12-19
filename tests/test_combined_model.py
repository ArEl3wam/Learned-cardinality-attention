"""Automated tests for the unified configurable combined architecture (Branch 08)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from lca.config import load_experiment
from lca.data import Schema, _build_schema, _read_csv
from lca.db import DEFAULT_SAMPLES_DIR
from lca.db.bitmaps import generate_bitmaps_for_parsed
from lca.db.dataset import SampleFingerprintMismatchError, schema_to_dict
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.models import build_model
from lca.research import ADAPTIVE_SAMPLES_DIR
from lca.research.adaptive_sampling import (
    NestedSampleStore,
    fit_adaptive_normalizer,
)
from lca.research.combined import (
    CombinedAttentionMSCN,
    CombinedConfig,
    CombinedMSCN,
    build_combined_model,
    encode_combined_batch,
    extract_adaptive_detailed,
    load_combined_checkpoint,
    predict_combined_sql,
)
from lca.research.fanout import extract_join_statistics_from_training
from lca.research.residual import build_stat_context_features, fit_stat_context_normalizer
from lca.research.structural_features import (
    ALL_FEATURE_GROUPS,
    extract_raw_structural_features,
    fit_structural_normalizer,
)

JOB_LIGHT_Q59_SQL = (
    "SELECT COUNT(*) FROM title t, movie_info mi, movie_companies mc, cast_info ci, movie_keyword mk "
    "WHERE t.id=mi.movie_id AND t.id=mc.movie_id AND t.id=ci.movie_id AND t.id=mk.movie_id "
    "AND ci.role_id=2 AND mi.info_type_id=16 AND t.production_year>2000 AND t.production_year<2005 "
    "AND mc.company_id=22956"
)


def _mini_schema() -> Schema:
    tables, joins, preds, labels = _read_csv(DEFAULT_SAMPLES_DIR.parents[2] / "data" / "train")
    return _build_schema(tables[:500], joins[:500], preds[:500], labels[:500])


@pytest.mark.parametrize("backbone,base_exp", [("mscn", "mscn-stable"), ("attn", "attn-stable")])
def test_disabling_all_enhancements_restores_exact_baseline(backbone: str, base_exp: str):
    """Disabling all 5 toggles yields identical parameter keys, shapes, and forward outputs to baseline."""
    torch.manual_seed(0)
    cfg = load_experiment(base_exp)
    feats = (1006, 20, 12)
    base_model = build_model(feats, cfg).eval()
    comb_cfg = CombinedConfig(model=backbone, base_experiment=base_exp)
    assert comb_cfg.is_pure_baseline
    comb_model = build_combined_model(feats, comb_cfg, cfg).eval()

    assert list(base_model.state_dict().keys()) == list(comb_model.state_dict().keys())
    comb_model.load_state_dict(base_model.state_dict())

    B = 4
    s = torch.randn(B, 3, 1006)
    p = torch.randn(B, 4, 20)
    j = torch.randn(B, 2, 12)
    sm = torch.tensor([[[1.], [1.], [0.]]]).repeat(B, 1, 1)
    pm = torch.tensor([[[1.], [1.], [1.], [0.]]]).repeat(B, 1, 1)
    jm = torch.tensor([[[1.], [0.]]]).repeat(B, 1, 1)

    with torch.no_grad():
        y_base = base_model(s, p, j, sm, pm, jm)
        y_comb = comb_model(s, p, j, sm, pm, jm)
    assert torch.allclose(y_base, y_comb, atol=1e-6)


def test_invalid_mscn_with_relational_attention_rejected():
    with pytest.raises(ValueError, match="use_relational_attention"):
        CombinedConfig(model="mscn", use_relational_attention=True)


def test_combined_adaptive_feeds_refined_selectivity_into_fanout_and_invariance(tmp_path):
    """Verify adaptive refinement feeds into C_base, permutation/padding invariance, attention, and ckpt roundtrip."""
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    nested_store = NestedSampleStore.load(ADAPTIVE_SAMPLES_DIR / "seed42", base_store=store)
    join_stats = extract_join_statistics_from_training()
    schema = _mini_schema()

    pq59 = parse_sql(JOB_LIGHT_Q59_SQL)
    pq_small = parse_sql(
        "SELECT COUNT(*) FROM title t, movie_info mi WHERE t.id=mi.movie_id AND t.production_year>2000"
    )
    parsed = [pq59, pq_small]
    t_list = [pq.tables for pq in parsed]
    j_list = [pq.joins for pq in parsed]
    p_list = [pq.predicates for pq in parsed]

    # Fit toy normalizers on these queries
    bms, afeats, rcnts, sused, astats = extract_adaptive_detailed(t_list, p_list, nested_store, threshold=0, max_tier=100_000)
    adapt_norm = fit_adaptive_normalizer(afeats, threshold=0, max_tier=100_000)
    q_raw, t_raw, p_raw = extract_raw_structural_features(t_list, j_list, p_list, bms, store, groups=ALL_FEATURE_GROUPS)
    struct_norm = fit_structural_normalizer(q_raw, t_raw, p_raw, groups=ALL_FEATURE_GROUPS)

    comb_cfg = CombinedConfig(
        model="attn",
        base_experiment="attn-stable",
        use_structural_features=True,
        structural_groups=ALL_FEATURE_GROUPS,
        use_pairwise_fanout=True,
        use_residual_learning=True,
        stat_context_mode="full",
        use_adaptive_sampling=True,
        adaptive_threshold=0,
        adaptive_max_tier=100_000,
        use_relational_attention=True,
        rel_mode="bias",
    )

    # First pass to fit stat normalizer
    from lca.research.fanout import StatisticalFanoutEstimator
    from lca.research.combined import estimate_stat_batch_flexible

    stat_est = StatisticalFanoutEstimator(join_stats, mode="pairwise", empty_alpha=0.5)
    st_batch = estimate_stat_batch_flexible(stat_est, t_list, bms, refined_counts_list=rcnts, sample_sizes_list=sused)
    stat_norm = fit_stat_context_normalizer(build_stat_context_features(st_batch, t_list, mode="full"), mode="full")

    # 1. Verify JOB-light #59 empty 1k bitmap on movie_companies is RESOLVED at 100k -> no empty fallback in C_base!
    assert not bool(st_batch["used_empty_fallback"][0]), "JOB-light #59 should resolve mc at 100k with no empty fallback!"
    assert int(st_batch["num_empty_bitmaps"][0]) == 0

    tensors, aux = encode_combined_batch(
        t_list, j_list, p_list, schema, store, comb_cfg,
        nested_store=nested_store, struct_norm=struct_norm, adapt_norm=adapt_norm,
        stat_norm=stat_norm, join_stats=join_stats,
    )

    base_cfg = load_experiment("attn-stable")
    torch.manual_seed(7)
    model = build_combined_model(
        schema.feats, comb_cfg, base_cfg,
        struct_norm=struct_norm, adapt_norm=adapt_norm, stat_norm=stat_norm,
    ).eval()
    assert isinstance(model, CombinedAttentionMSCN)

    with torch.no_grad():
        out_orig = model(*tensors)
    assert torch.isfinite(out_orig).all()

    # 2. Padding invariance: encode q59 alone with padded max_tables=7, max_preds=8, max_joins=6 vs tight dims
    t_tight, _ = encode_combined_batch(
        [pq59.tables], [pq59.joins], [pq59.predicates], schema, store, comb_cfg,
        nested_store=nested_store, struct_norm=struct_norm, adapt_norm=adapt_norm,
        stat_norm=stat_norm, join_stats=join_stats,
        max_tables=5, max_preds=5, max_joins=4,
    )
    t_padded, _ = encode_combined_batch(
        [pq59.tables], [pq59.joins], [pq59.predicates], schema, store, comb_cfg,
        nested_store=nested_store, struct_norm=struct_norm, adapt_norm=adapt_norm,
        stat_norm=stat_norm, join_stats=join_stats,
        max_tables=7, max_preds=8, max_joins=6,
    )
    with torch.no_grad():
        y_tight = model(*t_tight)
        y_padded = model(*t_padded)
    assert torch.allclose(y_tight, y_padded, atol=1e-5), f"Padding invariance violated: {y_tight} vs {y_padded}"

    # 3. Permutation invariance: reverse tables, joins, predicates of q59
    t_perm, _ = encode_combined_batch(
        [list(reversed(pq59.tables))], [list(reversed(pq59.joins))], [list(reversed(pq59.predicates))],
        schema, store, comb_cfg,
        nested_store=nested_store, struct_norm=struct_norm, adapt_norm=adapt_norm,
        stat_norm=stat_norm, join_stats=join_stats,
        max_tables=5, max_preds=5, max_joins=4,
    )
    with torch.no_grad():
        y_perm = model(*t_perm)
    assert torch.allclose(y_tight, y_perm, atol=1e-5), f"Permutation invariance violated: {y_tight} vs {y_perm}"

    # 4. Attention extraction works cleanly and rows sum to 1
    weights = model.extract_attention(*t_padded[:6], rel_ids=t_padded[-1])
    assert len(weights) == 1
    w0 = weights[0][0]  # [heads, L, L]
    assert torch.allclose(w0.sum(dim=-1), torch.ones_like(w0.sum(dim=-1)), atol=1e-5)

    # 5. Checkpoint save/load + end-to-end SQL inference + fingerprint check
    ckpt_path = tmp_path / "comb_test.pt"
    torch.save(
        {
            "format_version": 2,
            "model_family": "combined",
            "combined_config": comb_cfg.to_dict(),
            "config": base_cfg,
            "schema": schema_to_dict(schema),
            "structural_normalizer": struct_norm.to_dict(),
            "adaptive_normalizer": adapt_norm.to_dict(),
            "stat_context_normalizer": stat_norm.to_dict(),
            "join_statistics": join_stats.to_dict(),
            "sample_fingerprint": store.fingerprint,
            "nested_sample_fingerprint": nested_store.fingerprint,
            "model_state": model.state_dict(),
        },
        ckpt_path,
    )
    bundle = load_combined_checkpoint(ckpt_path, store, torch.device("cpu"), nested_store=nested_store)
    pred_card, pred_aux = predict_combined_sql(JOB_LIGHT_Q59_SQL, bundle, store, torch.device("cpu"), nested_store=nested_store)
    assert np.isfinite(pred_card) and pred_card >= 1.0
    assert "parse" in pred_aux["timings_ms"] and "infer" in pred_aux["timings_ms"]

    # Bad fingerprint rejected
    bad_ckpt = tmp_path / "bad.pt"
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d["nested_sample_fingerprint"] = "0" * 64
    torch.save(d, bad_ckpt)
    with pytest.raises(SampleFingerprintMismatchError):
        load_combined_checkpoint(bad_ckpt, store, torch.device("cpu"), nested_store=nested_store)


def test_standard_encoder_attention_extraction():
    """Verify CombinedAttentionMSCN.extract_attention works when use_relational_attention=False too."""
    cfg = load_experiment("attn-stable")
    comb_cfg = CombinedConfig(model="attn", base_experiment="attn-stable")
    model = build_combined_model((1006, 20, 12), comb_cfg, cfg).eval()
    s = torch.randn(2, 3, 1006)
    p = torch.randn(2, 2, 20)
    j = torch.randn(2, 2, 12)
    sm = torch.tensor([[[1.], [1.], [0.]]]).repeat(2, 1, 1)
    pm = torch.tensor([[[1.], [0.]]]).repeat(2, 1, 1)
    jm = torch.tensor([[[1.], [0.]]]).repeat(2, 1, 1)
    ws = model.extract_attention(s, p, j, sm, pm, jm)
    assert len(ws) == 1
    assert ws[0].shape == (2, cfg["heads"], 7, 7)
    # Non-padded query rows (token 0) must put zero attention weight on padded key position (token 2)
    assert float(ws[0][:, :, 0, 2].abs().max()) < 1e-6
