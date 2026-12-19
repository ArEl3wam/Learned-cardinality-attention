"""Branch 08: Configurable combined architecture — dev selection, 3-seed evaluation, and leave-one-out ablations."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lca.config import ROOT, load_experiment
from lca.data import Schema, _build_schema, _encode, _pad, _read_bitmaps, _read_csv
from lca.db import DEFAULT_DATASETS_DIR, DEFAULT_SAMPLES_DIR, PGConfig, add_pg_args, connect_pg, pg_config_from_args
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed, unnormalize_cardinality
from lca.db.dataset import load_checkpoint_model, schema_to_dict
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.evaluate import geo_mean, qerrors, stats
from lca.losses import compute_loss
from lca.research import (
    ADAPTIVE_SAMPLES_DIR,
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    TRAIN_MAX_CARDINALITY,
    TRAIN_SPLIT_SIZE,
)
from lca.research.adaptive_sampling import (
    NestedSampleStore,
    fit_adaptive_normalizer,
)
from lca.research.branch05_adaptive import load_adaptive_checkpoint
from lca.research.branch07_residual import load_residual_checkpoint, predict_residual_ckpt
from lca.research.canonicalize import canonicalize_parsed, load_train_val_signatures
from lca.research.combined import (
    TOKEN_STRUCT_GROUPS,
    CombinedConfig,
    build_combined_model,
    encode_combined_batch,
    estimate_stat_batch_flexible,
    extract_adaptive_detailed,
    load_combined_checkpoint,
    predict_combined_loaded,
)
from lca.research.fanout import (
    StatisticalFanoutEstimator,
    extract_join_statistics_from_training,
    hybrid_combine,
)
from lca.research.metrics import (
    aggregate_seed_dicts,
    compute_qerror,
    error_direction,
    paired_bootstrap_comparison,
    qerror_metrics,
    signed_log_error,
    summarize_per_query_records,
)
from lca.research.relational_attention import build_relation_batch
from lca.research.residual import (
    build_stat_context_features,
    compute_residual_loss,
    compute_residual_target,
    fit_stat_context_normalizer,
    invert_residual_prediction,
    residual_qerrors,
)
from lca.research.runner import (
    git_metadata,
    make_postgres_estimator,
    predict_tensors,
    train_model_fast,
)
from lca.research.structural_features import (
    ALL_FEATURE_GROUPS,
    extract_raw_structural_features,
    fit_structural_normalizer,
)
from lca.research.workloads import load_workload_queries, verify_frozen_workloads

BRANCH_ID = "08-combined-model"

EVAL_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "independent_dev",
    "independent_dev_zero",
)


def define_candidate_configs() -> dict[str, CombinedConfig]:
    """Promising combinations explored strictly on validation + independent_dev (never test!)."""
    return {
        "comb-res-adapt": CombinedConfig(
            model="attn",
            base_experiment="attn-stable",
            use_structural_features=False,
            use_pairwise_fanout=True,
            use_residual_learning=True,
            residual_loss="huber",
            stat_context_mode="full",
            use_adaptive_sampling=True,
            adaptive_threshold=0,
            adaptive_max_tier=100_000,
            use_relational_attention=False,
        ),
        "comb-res-adapt-tokstruct": CombinedConfig(
            model="attn",
            base_experiment="attn-stable",
            use_structural_features=True,
            structural_groups=TOKEN_STRUCT_GROUPS,
            use_pairwise_fanout=True,
            use_residual_learning=True,
            residual_loss="huber",
            stat_context_mode="full",
            use_adaptive_sampling=True,
            adaptive_threshold=0,
            adaptive_max_tier=100_000,
            use_relational_attention=False,
        ),
        "comb-res-adapt-allstruct": CombinedConfig(
            model="attn",
            base_experiment="attn-stable",
            use_structural_features=True,
            structural_groups=ALL_FEATURE_GROUPS,
            use_pairwise_fanout=True,
            use_residual_learning=True,
            residual_loss="huber",
            stat_context_mode="full",
            use_adaptive_sampling=True,
            adaptive_threshold=0,
            adaptive_max_tier=100_000,
            use_relational_attention=False,
        ),
        "comb-res-adapt-relbias": CombinedConfig(
            model="attn",
            base_experiment="attn-stable",
            use_structural_features=False,
            use_pairwise_fanout=True,
            use_residual_learning=True,
            residual_loss="huber",
            stat_context_mode="full",
            use_adaptive_sampling=True,
            adaptive_threshold=0,
            adaptive_max_tier=100_000,
            use_relational_attention=True,
            rel_mode="bias",
        ),
        "comb-res-adapt-relmask": CombinedConfig(
            model="attn",
            base_experiment="attn-stable",
            use_structural_features=False,
            use_pairwise_fanout=True,
            use_residual_learning=True,
            residual_loss="huber",
            stat_context_mode="full",
            use_adaptive_sampling=True,
            adaptive_threshold=0,
            adaptive_max_tier=100_000,
            use_relational_attention=True,
            rel_mode="hard_mask",
        ),
        "comb-all-5": CombinedConfig(
            model="attn",
            base_experiment="attn-stable",
            use_structural_features=True,
            structural_groups=TOKEN_STRUCT_GROUPS,
            use_pairwise_fanout=True,
            use_residual_learning=True,
            residual_loss="huber",
            stat_context_mode="full",
            use_adaptive_sampling=True,
            adaptive_threshold=0,
            adaptive_max_tier=100_000,
            use_relational_attention=True,
            rel_mode="bias",
        ),
        "comb-mscn-res-adapt": CombinedConfig(
            model="mscn",
            base_experiment="mscn-matched",
            use_structural_features=False,
            use_pairwise_fanout=True,
            use_residual_learning=True,
            residual_loss="huber",
            stat_context_mode="full",
            use_adaptive_sampling=True,
            adaptive_threshold=0,
            adaptive_max_tier=100_000,
            use_relational_attention=False,
        ),
    }


def define_ablation_configs() -> dict[str, CombinedConfig]:
    """Leave-one-component-out ablations disabling one enhancement at a time from comb-all-5 and comb-res-adapt."""
    return {
        # Disabling one component at a time from comb-all-5 (res + pair + adapt + tokstruct + relbias):
        #   - no rel_attn   -> comb-res-adapt-tokstruct (already in candidates)
        #   - no tokstruct  -> comb-res-adapt-relbias   (already in candidates)
        "ablate-all5-no-adaptive": CombinedConfig(
            model="attn",
            base_experiment="attn-stable",
            use_structural_features=True,
            structural_groups=TOKEN_STRUCT_GROUPS,
            use_pairwise_fanout=True,
            use_residual_learning=True,
            residual_loss="huber",
            stat_context_mode="full",
            use_adaptive_sampling=False,
            use_relational_attention=True,
            rel_mode="bias",
        ),
        "ablate-all5-no-pairwise": CombinedConfig(
            model="attn",
            base_experiment="attn-stable",
            use_structural_features=True,
            structural_groups=TOKEN_STRUCT_GROUPS,
            use_pairwise_fanout=False,  # falls back to independence fanout
            use_residual_learning=True,
            residual_loss="huber",
            stat_context_mode="full",
            use_adaptive_sampling=True,
            adaptive_threshold=0,
            adaptive_max_tier=100_000,
            use_relational_attention=True,
            rel_mode="bias",
        ),
        "ablate-all5-no-residual": CombinedConfig(
            model="attn",
            base_experiment="attn-stable",
            use_structural_features=True,
            structural_groups=TOKEN_STRUCT_GROUPS,
            use_pairwise_fanout=True,
            use_residual_learning=False,  # direct normalized prediction with stat context
            stat_context_mode="full",
            use_adaptive_sampling=True,
            adaptive_threshold=0,
            adaptive_max_tier=100_000,
            use_relational_attention=True,
            rel_mode="bias",
        ),
        # Also test disabling pairwise fanout inside the core 2-component combo (comb-res-adapt):
        "ablate-core-no-pairwise": CombinedConfig(
            model="attn",
            base_experiment="attn-stable",
            use_structural_features=False,
            use_pairwise_fanout=False,  # independence fanout + residual + adaptive
            use_residual_learning=True,
            residual_loss="huber",
            stat_context_mode="full",
            use_adaptive_sampling=True,
            adaptive_threshold=0,
            adaptive_max_tier=100_000,
            use_relational_attention=False,
        ),
    }


def build_shared_precomputed_train_val(
    sample_store: SampleStore,
    nested_store: NestedSampleStore,
    *,
    queries_limit: int = 100_000,
) -> dict[str, Any]:
    """Precompute base bitmaps, adaptive features, structural raw features, and fanout stats ONCE."""
    t0 = time.time()
    tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
    schema = _build_schema(tables, joins, predicates, labels)
    bitmaps = _read_bitmaps(DEFAULT_DATASETS_DIR / "train", tables, no_bitmaps=False)
    join_stats = extract_join_statistics_from_training()

    n_train = int(queries_limit * 0.9)
    tr = slice(0, n_train)
    val = slice(TRAIN_SPLIT_SIZE, None) if queries_limit >= 10_000 else slice(n_train, queries_limit)

    tr_tables, va_tables = tables[tr], tables[val]
    tr_joins, va_joins = joins[tr], joins[val]
    tr_preds, va_preds = predicates[tr], predicates[val]
    tr_bms, va_bms = bitmaps[tr], bitmaps[val]
    cards = np.asarray(labels, dtype=np.float64)
    y_train_cards, y_val_cards = cards[tr], cards[val]
    y_norm_all = np.clip((np.log(cards) - schema.min_val) / (schema.max_val - schema.min_val), 0.0, 1.0).astype(np.float32)

    max_j = max(max(len(x) for x in tr_joins), max(len(x) for x in va_joins))
    max_p = max(max(len(x) for x in tr_preds), max(len(x) for x in va_preds))
    max_t = max_j + 1

    print(f"Precomputing shared train ({len(tr_tables)}) + val ({len(va_tables)}) features...", flush=True)

    # Adaptive extraction (tau=0, max_tier=100k)
    _, tr_afeats, tr_rcnts, tr_sused, tr_astats = extract_adaptive_detailed(
        tr_tables, tr_preds, nested_store, threshold=0, max_tier=100_000
    )
    _, va_afeats, va_rcnts, va_sused, va_astats = extract_adaptive_detailed(
        va_tables, va_preds, nested_store, threshold=0, max_tier=100_000
    )
    adapt_norm = fit_adaptive_normalizer(tr_afeats, threshold=0, max_tier=100_000)

    # Structural raw features for BOTH token-only and all-4 groups
    tr_struct_all = extract_raw_structural_features(tr_tables, tr_joins, tr_preds, tr_bms, sample_store, groups=ALL_FEATURE_GROUPS)
    va_struct_all = extract_raw_structural_features(va_tables, va_joins, va_preds, va_bms, sample_store, groups=ALL_FEATURE_GROUPS)
    struct_norm_all = fit_structural_normalizer(*tr_struct_all, groups=ALL_FEATURE_GROUPS)
    tr_struct_tok = (None, tr_struct_all[1], tr_struct_all[2])
    va_struct_tok = (None, va_struct_all[1], va_struct_all[2])
    struct_norm_tok = fit_structural_normalizer(*tr_struct_tok, groups=TOKEN_STRUCT_GROUPS)

    # Statistical batches for (mode in {pairwise, independence}) x (base_1k vs adaptive_100k)
    stat_batches: dict[tuple[str, bool], tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for smode in ("pairwise", "independence"):
        est = StatisticalFanoutEstimator(join_stats, mode=smode, empty_alpha=0.5)
        stat_batches[(smode, False)] = (
            estimate_stat_batch_flexible(est, tr_tables, tr_bms),
            estimate_stat_batch_flexible(est, va_tables, va_bms),
        )
        stat_batches[(smode, True)] = (
            estimate_stat_batch_flexible(est, tr_tables, tr_bms, refined_counts_list=tr_rcnts, sample_sizes_list=tr_sused),
            estimate_stat_batch_flexible(est, va_tables, va_bms, refined_counts_list=va_rcnts, sample_sizes_list=va_sused),
        )

    print(
        f"Precomputation complete in {time.time() - t0:.1f}s | "
        f"train adaptive empty_res={tr_astats['empty_resolution_rate']*100:.1f}%",
        flush=True,
    )
    return {
        "schema": schema,
        "join_stats": join_stats,
        "max_dims": (max_t, max_p, max_j),
        "tr_tables": tr_tables,
        "va_tables": va_tables,
        "tr_joins": tr_joins,
        "va_joins": va_joins,
        "tr_preds": tr_preds,
        "va_preds": va_preds,
        "tr_bms": tr_bms,
        "va_bms": va_bms,
        "y_train_cards": y_train_cards,
        "y_val_cards": y_val_cards,
        "y_train_norm": y_norm_all[tr],
        "y_val_norm": y_norm_all[val],
        "tr_pre_adaptive": (tr_afeats, tr_rcnts, tr_sused),
        "va_pre_adaptive": (va_afeats, va_rcnts, va_sused),
        "adapt_norm": adapt_norm,
        "tr_struct_all": tr_struct_all,
        "va_struct_all": va_struct_all,
        "struct_norm_all": struct_norm_all,
        "tr_struct_tok": tr_struct_tok,
        "va_struct_tok": va_struct_tok,
        "struct_norm_tok": struct_norm_tok,
        "stat_batches": stat_batches,
    }


def train_combined_experiment(
    exp_name: str,
    comb_cfg: CombinedConfig,
    sample_store: SampleStore,
    nested_store: NestedSampleStore,
    precomp: dict[str, Any],
    *,
    seeds: Sequence[int] = (1, 2, 3),
    overrides: Sequence[str] = (),
    models_dir: Path | None = None,
    force: bool = False,
) -> list[Path]:
    """Train a `CombinedConfig` across `seeds` and persist verified checkpoints."""
    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR / f"seed{sample_store.seed}"
    out_dir = models_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = [int(s) for s in seeds if force or not (out_dir / f"seed{s}.pt").exists()]
    if not pending:
        print(f"Skipping {exp_name}: seeds {list(seeds)} already trained in {out_dir}.", flush=True)
        return [out_dir / f"seed{s}.pt" for s in seeds]

    cfg = load_experiment(comb_cfg.base_experiment, overrides)
    cfg["residual_loss"] = comb_cfg.residual_loss
    cfg["huber_delta"] = comb_cfg.huber_delta
    cfg["output_act"] = "none" if comb_cfg.use_residual_learning else cfg.get("output_act", "sigmoid")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schema: Schema = precomp["schema"]
    join_stats = precomp["join_stats"]
    max_t, max_p, max_j = precomp["max_dims"]

    # Pick normalizers & precomputed slices matching comb_cfg
    struct_norm = None
    tr_sraw, va_sraw = None, None
    if comb_cfg.use_structural_features:
        if set(comb_cfg.effective_structural_groups) == set(ALL_FEATURE_GROUPS):
            struct_norm = precomp["struct_norm_all"]
            tr_sraw, va_sraw = precomp["tr_struct_all"], precomp["va_struct_all"]
        elif set(comb_cfg.effective_structural_groups) == set(TOKEN_STRUCT_GROUPS):
            struct_norm = precomp["struct_norm_tok"]
            tr_sraw, va_sraw = precomp["tr_struct_tok"], precomp["va_struct_tok"]
        else:
            tr_sraw = extract_raw_structural_features(
                precomp["tr_tables"], precomp["tr_joins"], precomp["tr_preds"], precomp["tr_bms"],
                sample_store, groups=comb_cfg.effective_structural_groups,
            )
            va_sraw = extract_raw_structural_features(
                precomp["va_tables"], precomp["va_joins"], precomp["va_preds"], precomp["va_bms"],
                sample_store, groups=comb_cfg.effective_structural_groups,
            )
            struct_norm = fit_structural_normalizer(*tr_sraw, groups=comb_cfg.effective_structural_groups)

    adapt_norm = precomp["adapt_norm"] if comb_cfg.use_adaptive_sampling else None
    tr_pre_ad = precomp["tr_pre_adaptive"] if comb_cfg.use_adaptive_sampling else None
    va_pre_ad = precomp["va_pre_adaptive"] if comb_cfg.use_adaptive_sampling else None

    stat_norm = None
    tr_st_batch, va_st_batch = None, None
    if comb_cfg.needs_stat_estimator:
        tr_st_batch, va_st_batch = precomp["stat_batches"][(comb_cfg.effective_stat_mode, comb_cfg.use_adaptive_sampling)]
        if comb_cfg.effective_stat_context_mode != "none":
            tr_ctx_raw = build_stat_context_features(tr_st_batch, precomp["tr_tables"], mode=comb_cfg.effective_stat_context_mode)
            stat_norm = fit_stat_context_normalizer(tr_ctx_raw, mode=comb_cfg.effective_stat_context_mode)

    tr_in, _ = encode_combined_batch(
        precomp["tr_tables"], precomp["tr_joins"], precomp["tr_preds"], schema, sample_store, comb_cfg,
        nested_store=nested_store, struct_norm=struct_norm, adapt_norm=adapt_norm, stat_norm=stat_norm,
        join_stats=join_stats, bitmaps_list=precomp["tr_bms"], pre_adaptive=tr_pre_ad,
        pre_struct_raw=tr_sraw, pre_stat_batch=tr_st_batch,
        max_tables=max_t, max_preds=max_p, max_joins=max_j,
    )
    va_in, _ = encode_combined_batch(
        precomp["va_tables"], precomp["va_joins"], precomp["va_preds"], schema, sample_store, comb_cfg,
        nested_store=nested_store, struct_norm=struct_norm, adapt_norm=adapt_norm, stat_norm=stat_norm,
        join_stats=join_stats, bitmaps_list=precomp["va_bms"], pre_adaptive=va_pre_ad,
        pre_struct_raw=va_sraw, pre_stat_batch=va_st_batch,
        max_tables=max_t, max_preds=max_p, max_joins=max_j,
    )

    y_val_cards = precomp["y_val_cards"]
    if comb_cfg.use_residual_learning:
        tr_y = torch.from_numpy(compute_residual_target(precomp["y_train_cards"], tr_st_batch["log_cardinality"]))
        va_y = torch.from_numpy(compute_residual_target(y_val_cards, va_st_batch["log_cardinality"]))
        va_log_base = va_st_batch["log_cardinality"]
        loss_fn = compute_residual_loss

        def _val_qerr_fn(pred_raw: np.ndarray, val_cards: np.ndarray, _sc: Schema) -> np.ndarray:
            return residual_qerrors(pred_raw, va_log_base, val_cards)
    else:
        tr_y = torch.from_numpy(precomp["y_train_norm"])
        va_y = torch.from_numpy(precomp["y_val_norm"])
        loss_fn = compute_loss
        _val_qerr_fn = None

    train_tensors = (*tr_in, tr_y)
    val_tensors = (*va_in, va_y)

    for seed in pending:
        print(
            f"\n=== Training {exp_name} | seed {seed} | model={comb_cfg.model} "
            f"res={comb_cfg.use_residual_learning} pair={comb_cfg.use_pairwise_fanout} "
            f"adapt={comb_cfg.use_adaptive_sampling} struct={comb_cfg.effective_structural_groups} "
            f"rel={comb_cfg.effective_rel_mode} ===",
            flush=True,
        )
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = build_combined_model(
            schema.feats, comb_cfg, cfg,
            struct_norm=struct_norm, adapt_norm=adapt_norm, stat_norm=stat_norm,
        ).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        losses, val_curve, best_epoch, train_sec = train_model_fast(
            model,
            train_tensors,
            val_tensors,
            y_val_cards,
            cfg,
            dev,
            schema,
            seed=seed,
            loss_fn=loss_fn,
            pred_to_qerrors=_val_qerr_fn,
        )
        val_raw = predict_tensors(model, val_tensors[:-1], cfg["batch"], dev)
        if comb_cfg.use_residual_learning:
            val_q = residual_qerrors(val_raw, va_st_batch["log_cardinality"], y_val_cards)
        else:
            val_q = qerrors(val_raw, y_val_cards, schema.min_val, schema.max_val)
        val_stats = stats(val_q)

        ckpt_path = out_dir / f"seed{seed}.pt"
        json_path = out_dir / f"seed{seed}.json"
        torch.save(
            {
                "format_version": 2,
                "model_family": "combined",
                "experiment": exp_name,
                "combined_config": comb_cfg.to_dict(),
                "config": cfg,
                "feats": schema.feats,
                "params": n_params,
                "min_val": schema.min_val,
                "max_val": schema.max_val,
                "schema": schema_to_dict(schema),
                "structural_normalizer": struct_norm.to_dict() if struct_norm is not None else None,
                "adaptive_normalizer": adapt_norm.to_dict() if adapt_norm is not None else None,
                "stat_context_normalizer": stat_norm.to_dict() if stat_norm is not None else None,
                "join_statistics": join_stats.to_dict() if comb_cfg.needs_stat_estimator else None,
                "sample_fingerprint": sample_store.fingerprint,
                "nested_sample_fingerprint": nested_store.fingerprint if comb_cfg.use_adaptive_sampling else None,
                "sample_seed": sample_store.seed,
                "seed": seed,
                "best_epoch": best_epoch,
                "train_seconds": round(train_sec, 2),
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "git": git_metadata(),
            },
            ckpt_path,
        )
        meta = {
            "experiment": exp_name,
            "combined_config": comb_cfg.to_dict(),
            "seed": seed,
            "params": n_params,
            "train_seconds": round(train_sec, 2),
            "best_epoch": best_epoch,
            "validation_overall": val_stats,
            "val_geo_qerror": val_curve,
            "loss": losses,
            "git": git_metadata(),
        }
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"  Done {exp_name} seed={seed} ({n_params:,} params, {train_sec:.1f}s) | "
            f"val med={val_stats['median']:.2f} p95={val_stats['p95']:.2f} gmean={geo_mean(val_q):.3f}",
            flush=True,
        )

    return [out_dir / f"seed{s}.pt" for s in seeds]


def _eval_ckpt_on_dev(
    ckpt_path: Path,
    dev_parsed,
    dev_bms,
    dev_actuals: list[int],
    store: SampleStore,
    nested_store: NestedSampleStore,
    dev: torch.device,
) -> dict[str, Any]:
    bundle = load_combined_checkpoint(ckpt_path, store, dev, nested_store=nested_store)
    preds, aux = predict_combined_loaded(bundle, dev_parsed, store, dev, nested_store=nested_store, bitmaps_list=dev_bms)
    qs = [compute_qerror(float(c), a)[0] for c, a in zip(preds, dev_actuals)]
    sles = [signed_log_error(float(c), a) for c, a in zip(preds, dev_actuals)]
    dirs = [error_direction(float(c), a) for c, a in zip(preds, dev_actuals)]

    # Empty-1k subset & beyond-460.5M subset on independent_dev
    empty_idx = [i for i, bm in enumerate(dev_bms) if any(int(bm[t].sum()) == 0 for t in range(bm.shape[0]))]
    beyond_idx = [i for i, a in enumerate(dev_actuals) if a > TRAIN_MAX_CARDINALITY]
    j34_idx = [i for i, pq in enumerate(dev_parsed) if pq.num_joins >= 3]

    m_all = qerror_metrics(qs, sles, dirs)
    m_empty = qerror_metrics([qs[i] for i in empty_idx])
    m_beyond = qerror_metrics([qs[i] for i in beyond_idx])
    m_j34 = qerror_metrics([qs[i] for i in j34_idx])

    meta = bundle["meta"]
    val_json = ckpt_path.with_suffix(".json")
    val_geo = None
    if val_json.exists():
        vj = json.loads(val_json.read_text(encoding="utf-8"))
        val_geo = vj.get("validation_overall", {}).get("gmean") or (min(vj["val_geo_qerror"]) if vj.get("val_geo_qerror") else None)

    return {
        "params": int(meta["params"]),
        "train_seconds": float(meta.get("train_seconds", 0.0)),
        "val_geo_mean": round(float(val_geo), 4) if val_geo is not None else None,
        "overall": m_all,
        "joins_3_4_p95": m_j34["p95"],
        "joins_3_4_geo": m_j34["geo_mean"],
        "empty_1k_p95": m_empty["p95"],
        "empty_1k_geo": m_empty["geo_mean"],
        "beyond_train_max_p95": m_beyond["p95"],
        "beyond_train_max_geo": m_beyond["geo_mean"],
        "num_preds_above_train_max": int(np.sum(preds > TRAIN_MAX_CARDINALITY)),
        "max_pred": float(preds.max()),
        "selection_score": round(float(m_all["geo_mean"] * (m_all["p95"] ** 0.25)), 4),
    }


def _plot_branch08(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "--", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel (a): Dev selection & leave-one-out ablation bar chart (geo_mean and P95 on independent_dev, seed 1)
    ax = axes[0]
    ab = summary["leave_one_out_ablations_dev_seed1"]
    order = [
        ("comb-all-5", "All 5 ON\n(Res+Pair+Adp+Tok+Rel)"),
        ("comb-res-adapt-tokstruct", "− RelAttn\n(Res+Pair+Adp+Tok)"),
        ("comb-res-adapt-relbias", "− TokStruct\n(Res+Pair+Adp+Rel)"),
        ("ablate-all5-no-adaptive", "− Adaptive\n(Res+Pair+Tok+Rel)"),
        ("ablate-all5-no-pairwise", "− Pairwise\n(Res+Indep+Adp+Tok+Rel)"),
        ("ablate-all5-no-residual", "− Residual\n(Direct+Pair+Adp+Tok+Rel)"),
        ("comb-res-adapt", "Core 2-Comp\n(Res+Pair+Adp)"),
    ]
    labels_x = [lbl for k, lbl in order if k in ab]
    p95s = [ab[k]["overall"]["p95"] for k, _ in order if k in ab]
    geos = [ab[k]["overall"]["geo_mean"] for k, _ in order if k in ab]
    y_pos = np.arange(len(labels_x))
    colors = ["#4c78a8", "#54a24b", "#f58518", "#e45756", "#b279a2", "#9d755d", "#1b9e77"][:len(labels_x)]
    bars = ax.barh(y_pos, p95s, color=colors, alpha=0.88)
    ax.set_yticks(y_pos, labels_x, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set(xlabel="independent_dev P95 Q-error (log scale, seed 1)", title="(a) Leave-one-component-out ablations on independent_dev")
    for bar, p95_v, g_v in zip(bars, p95s, geos):
        ax.text(p95_v * 1.08, bar.get_y() + bar.get_height() / 2.0, f"P95={p95_v:.1f} | Geo={g_v:.2f}", va="center", fontsize=7.8)
    ax.set_xlim(right=max(p95s) * 4.0)

    # Panel (b): 3-seed comparison across workloads (leakage-filtered P95)
    ax = axes[1]
    best_name = summary["selected_best_combined"]
    mscn_best = summary["matched_mscn_combined"]
    models = [
        ("postgres", "PG 16", "#2c7fb8"),
        ("attn-stable", "Attn-stable", "#fdae6b"),
        ("attn-adaptive", "Attn+Adapt", "#6baed6"),
        ("attn-residual", "Attn+Res", "#74c476"),
        (mscn_best, "MSCN-M+Comb", "#525252"),
        (best_name, f"Best ({best_name})", "#1b9e77"),
    ]
    ws = ["synthetic", "scale", "job-light", "independent_dev"]
    x = np.arange(len(ws))
    wb = 0.13
    for idx, (m, lbl, col) in enumerate(models):
        ys = [summary["workloads"][w]["leakage_filtered"]["overall"][m]["p95"]["mean"] for w in ws]
        stds = [summary["workloads"][w]["leakage_filtered"]["overall"][m]["p95"]["std"] or 0.0 for w in ws]
        offset = (idx - (len(models) - 1) / 2.0) * wb
        ax.bar(x + offset, ys, wb, yerr=stds, capsize=1.5, label=lbl, color=col)
    ax.set_yscale("log")
    ax.set_xticks(x, ["synthetic", "scale (clean)", "job-light (clean)", "independent_dev"])
    ax.set(ylabel="P95 Q-error (log scale, 3-seed mean ± std)", title="(b) Combined architecture vs single-enhancement models")
    ax.legend(loc="upper left", fontsize=7.5, ncol=2, framealpha=0.92)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig_08_combined_model.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def run_branch08(cfg: PGConfig, *, seeds: list[int] = [1, 2, 3], smoke: bool = False, force_train: bool = False) -> dict[str, Any]:
    verify_frozen_workloads()
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    nested_store = NestedSampleStore.load(ADAPTIVE_SAMPLES_DIR / f"seed{store.seed}", base_store=store)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if smoke:
        print("=== Branch 08 Smoke Test (3k queries, 2 epochs) ===", flush=True)
        pre_s = build_shared_precomputed_train_val(store, nested_store, queries_limit=3000)
        for nm, cc in (
            ("_smoke_comb_all5", define_candidate_configs()["comb-all-5"]),
            ("_smoke_comb_mscn", define_candidate_configs()["comb-mscn-res-adapt"]),
            ("_smoke_ablate_nores", define_ablation_configs()["ablate-all5-no-residual"]),
        ):
            train_combined_experiment(
                nm, cc, store, nested_store, pre_s,
                seeds=[1], overrides=["queries=3000", "epochs=2"], force=True,
            )
        print("Branch 08 smoke test passed!", flush=True)
        return {"smoke": True}

    precomp = build_shared_precomputed_train_val(store, nested_store, queries_limit=100_000)
    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"

    candidates = define_candidate_configs()
    ablations = define_ablation_configs()

    # 1. Dev combination exploration (Seed 1 across all 7 candidate combinations)
    for nm, cc in candidates.items():
        train_combined_experiment(nm, cc, store, nested_store, precomp, seeds=[1], models_dir=models_root, force=force_train)

    # Evaluate strictly on independent_dev (seed 1) — NEVER touch independent_test!
    dev_queries = load_workload_queries("independent_dev")
    dev_parsed = [parse_sql(q["raw_sql"]) for q in dev_queries]
    dev_bms = [generate_bitmaps_for_parsed(pq, store) for pq in dev_parsed]
    dev_actuals = [int(q["actual"]) for q in dev_queries]

    cand_dev_results: dict[str, Any] = {}
    print("\n=== Phase 1: Candidate Combinations on independent_dev (seed 1) ===", flush=True)
    for nm in candidates:
        res = _eval_ckpt_on_dev(models_root / nm / "seed1.pt", dev_parsed, dev_bms, dev_actuals, store, nested_store, dev)
        cand_dev_results[nm] = res
        o = res["overall"]
        print(
            f"  {nm:26s} | val_geo={res['val_geo_mean'] or 0:.3f} | "
            f"dev med={o['median']:5.2f} geo={o['geo_mean']:5.2f} p95={o['p95']:6.2f} p99={o['p99']:7.2f} | "
            f"empty_p95={res['empty_1k_p95']:6.1f} >460M_p95={res['beyond_train_max_p95']:5.1f} | score={res['selection_score']:.3f}",
            flush=True,
        )

    # Select winning AttentionMSCN combination strictly on independent_dev
    attn_cands = [nm for nm, cc in candidates.items() if cc.model == "attn"]
    best_combined_name = min(attn_cands, key=lambda nm: cand_dev_results[nm]["selection_score"])
    best_cfg = candidates[best_combined_name]
    print(f"\n>>> Selected best combined architecture on independent_dev: {best_combined_name} <<<", flush=True)

    # Create matched MSCN-matched counterpart with identical non-attention toggles for fair comparison!
    if best_cfg.use_structural_features:
        mscn_best_name = "comb-mscn-best"
        mscn_best_cfg = CombinedConfig(
            model="mscn",
            base_experiment="mscn-matched",
            use_structural_features=best_cfg.use_structural_features,
            structural_groups=best_cfg.structural_groups,
            use_pairwise_fanout=best_cfg.use_pairwise_fanout,
            use_residual_learning=best_cfg.use_residual_learning,
            residual_loss=best_cfg.residual_loss,
            huber_delta=best_cfg.huber_delta,
            stat_context_mode=best_cfg.stat_context_mode,
            use_adaptive_sampling=best_cfg.use_adaptive_sampling,
            adaptive_threshold=best_cfg.adaptive_threshold,
            adaptive_max_tier=best_cfg.adaptive_max_tier,
            use_relational_attention=False,
        )
    else:
        mscn_best_name = "comb-mscn-res-adapt"
        mscn_best_cfg = candidates["comb-mscn-res-adapt"]

    # 2. Train leave-one-component-out ablations (seed 1)
    print("\n=== Phase 2: Leave-One-Component-Out Ablations (seed 1) ===", flush=True)
    for nm, cc in ablations.items():
        train_combined_experiment(nm, cc, store, nested_store, precomp, seeds=[1], models_dir=models_root, force=force_train)

    ablation_dev_results: dict[str, Any] = {}
    for nm in ("comb-all-5", "comb-res-adapt-tokstruct", "comb-res-adapt-relbias", "comb-res-adapt"):
        ablation_dev_results[nm] = cand_dev_results[nm]
    for nm in ablations:
        res = _eval_ckpt_on_dev(models_root / nm / "seed1.pt", dev_parsed, dev_bms, dev_actuals, store, nested_store, dev)
        ablation_dev_results[nm] = res
        o = res["overall"]
        print(
            f"  {nm:26s} | dev med={o['median']:5.2f} geo={o['geo_mean']:5.2f} p95={o['p95']:6.2f} "
            f"empty_p95={res['empty_1k_p95']:6.1f} >460M_p95={res['beyond_train_max_p95']:5.1f}",
            flush=True,
        )

    # 3. Full 3-seed training for the selected winner, comb-res-adapt (core), comb-all-5, and matched MSCN control
    three_seed_targets: list[tuple[str, CombinedConfig]] = [
        (best_combined_name, best_cfg),
        (mscn_best_name, mscn_best_cfg),
    ]
    if best_combined_name != "comb-res-adapt":
        three_seed_targets.append(("comb-res-adapt", candidates["comb-res-adapt"]))
    if best_combined_name != "comb-all-5":
        three_seed_targets.append(("comb-all-5", candidates["comb-all-5"]))

    print(f"\n=== Phase 3: Full 3-seed training for {[x[0] for x in three_seed_targets]} ===", flush=True)
    for nm, cc in three_seed_targets:
        train_combined_experiment(nm, cc, store, nested_store, precomp, seeds=seeds, models_dir=models_root, force=force_train)

    # 4. Controlled 3-seed evaluation across synthetic, scale, job-light, independent_dev, independent_dev_zero
    comb_eval_names = [x[0] for x in three_seed_targets]
    estimators = tuple([
        "postgres",
        "mscn-matched",
        "attn-stable",
        "stat_hybrid",
        "attn-adaptive",
        "attn-residual",
        *comb_eval_names,
    ])
    train_sigs, val_sigs = load_train_val_signatures()
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    run_dir = RESEARCH_RUNS_DIR / BRANCH_ID
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)

    schema = precomp["schema"]
    join_stats = precomp["join_stats"]
    stat_est = StatisticalFanoutEstimator(join_stats, mode="pairwise", empty_alpha=0.5)

    per_seed_reports: dict[int, dict[str, Any]] = {s: {} for s in seeds}
    per_seed_records: dict[int, dict[str, list[dict[str, Any]]]] = {s: {} for s in seeds}
    model_meta: dict[str, dict[str, Any]] = {"postgres": {"params": 0}, "stat_hybrid": {"params": 1_185_537}}
    extrap_stats: dict[str, dict[str, Any]] = {}

    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        for w in EVAL_WORKLOADS:
            queries = load_workload_queries(w)
            parsed = [parse_sql(q["raw_sql"]) for q in queries]
            canons = [canonicalize_parsed(pq) for pq in parsed]
            bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]
            tables_list = [pq.tables for pq in parsed]
            n_joins = np.array([pq.num_joins for pq in parsed])

            pg_est = make_postgres_estimator(conn, name="postgres", cache_path=pg_cache_dir / f"{w}.json")
            pg_preds = np.array(
                [max(float(pg_est.predict_single(pq, bm, {"query_id": q["query_id"]})[0]), 1.0)
                 for q, pq, bm in zip(queries, parsed, bms)],
                dtype=np.float64,
            )
            if pg_est.metadata and callable(pg_est.metadata.get("flush_cache")):
                pg_est.metadata["flush_cache"]()

            stat_batch = stat_est.estimate_batch(tables_list, bms)
            base6 = encode_parsed_queries(parsed, bms, schema)
            _, w_afeats, w_rcnts, w_sused, _ = extract_adaptive_detailed(
                tables_list, [pq.predicates for pq in parsed], nested_store, threshold=0, max_tier=100_000
            )
            adapt_stat_batch = estimate_stat_batch_flexible(
                stat_est, tables_list, bms, refined_counts_list=w_rcnts, sample_sizes_list=w_sused
            )

            for s in seeds:
                preds_map: dict[str, np.ndarray] = {"postgres": pg_preds}
                for en in ("mscn-matched", "attn-stable"):
                    m, sc, meta = load_checkpoint_model(models_root / en / f"seed{s}.pt", store, dev)
                    preds_map[en] = unnormalize_cardinality(predict_tensors(m, base6, 512, dev), sc.min_val, sc.max_val)
                    model_meta.setdefault(en, {"params": sum(p.numel() for p in m.parameters()), "train_seconds_by_seed": {}})
                    model_meta[en]["train_seconds_by_seed"][str(s)] = meta.get("train_seconds")

                hyb_cards, _ = hybrid_combine(stat_batch["cardinality"], preds_map["attn-stable"], n_joins, stat_batch["used_empty_fallback"])
                preds_map["stat_hybrid"] = hyb_cards

                # Branch 05 attn-adaptive
                from lca.research.adaptive_sampling import encode_with_adaptive_features
                m_ad, sc_ad, norm_ad, meta_ad = load_adaptive_checkpoint(models_root / "attn-adaptive" / f"seed{s}.pt", nested_store, dev)
                t_ad = encode_with_adaptive_features(
                    tables_list, [pq.joins for pq in parsed], [pq.predicates for pq in parsed],
                    bms, w_afeats, sc_ad, norm_ad,
                )
                preds_map["attn-adaptive"] = unnormalize_cardinality(predict_tensors(m_ad, t_ad, 512, dev), sc_ad.min_val, sc_ad.max_val)
                model_meta.setdefault("attn-adaptive", {"params": sum(p.numel() for p in m_ad.parameters()), "train_seconds_by_seed": {}})
                model_meta["attn-adaptive"]["train_seconds_by_seed"][str(s)] = meta_ad.get("train_seconds")

                # Branch 07 attn-residual
                pc_r, _, info_r = predict_residual_ckpt(models_root / "attn-residual" / f"seed{s}.pt", parsed, bms, store, dev)
                preds_map["attn-residual"] = pc_r
                model_meta.setdefault("attn-residual", {"params": info_r["params"], "train_seconds_by_seed": {}})
                model_meta["attn-residual"]["train_seconds_by_seed"][str(s)] = info_r["train_seconds"]

                # Branch 08 combined models
                raw_res_map: dict[str, np.ndarray] = {}
                for en in comb_eval_names:
                    bundle = load_combined_checkpoint(models_root / en / f"seed{s}.pt", store, dev, nested_store=nested_store)
                    pc_c, aux_c = predict_combined_loaded(bundle, parsed, store, dev, nested_store=nested_store, bitmaps_list=bms)
                    preds_map[en] = pc_c
                    raw_res_map[en] = aux_c["raw_output"]
                    model_meta.setdefault(en, {"params": bundle["meta"]["params"], "combined_config": bundle["combined_config"].to_dict(), "train_seconds_by_seed": {}})
                    model_meta[en]["train_seconds_by_seed"][str(s)] = bundle["meta"].get("train_seconds")
                    extrap_stats.setdefault(w, {}).setdefault(en, {})[str(s)] = {
                        "max_pred": float(pc_c.max()),
                        "num_preds_above_train_max": int(np.sum(pc_c > TRAIN_MAX_CARDINALITY)),
                    }

                recs = []
                for i, (q, pq, cq, bm) in enumerate(zip(queries, parsed, canons, bms)):
                    actual = int(q["actual"])
                    in_tr = cq.signature in train_sigs
                    in_va = cq.signature in val_sigs
                    matching = {tbl: int(bm[t_idx].sum()) for t_idx, tbl in enumerate(pq.tables)}
                    empty_tbls = [tbl for tbl, cnt in matching.items() if cnt == 0]
                    preds_i, qerrs_i, sqerrs_i, sles_i, dirs_i = {}, {}, {}, {}, {}
                    for en in estimators:
                        pv = float(preds_map[en][i])
                        preds_i[en] = round(pv, 4)
                        qe, sqe = compute_qerror(pv, actual)
                        qerrs_i[en] = round(float(qe), 4) if qe is not None else None
                        sqerrs_i[en] = round(float(sqe), 4)
                        sles_i[en] = round(signed_log_error(pv, actual), 6)
                        dirs_i[en] = error_direction(pv, actual)
                    recs.append({
                        "query_id": q["query_id"], "raw_sql": q["raw_sql"], "canonical_query": cq.canonical_sql,
                        "canonical_hash": cq.query_hash, "workload": w,
                        "train_seed": {en: (None if en == "postgres" else s) for en in estimators},
                        "sample_seed": store.seed, "actual": actual,
                        "predictions": preds_i, "qerrors": qerrs_i, "shifted_qerrors": sqerrs_i,
                        "signed_log_errors": sles_i, "error_directions": dirs_i,
                        "predicted_residuals_log": {en: round(float(raw_res_map[en][i]), 5) for en in raw_res_map},
                        "log_c_base_1k": round(float(stat_batch["log_cardinality"][i]), 5),
                        "log_c_base_adaptive": round(float(adapt_stat_batch["log_cardinality"][i]), 5),
                        "adaptive_counts": {tbl: int(w_rcnts[i][ti]) for ti, tbl in enumerate(pq.tables)},
                        "adaptive_sizes": {tbl: int(w_sused[i][ti]) for ti, tbl in enumerate(pq.tables)},
                        "num_joins": pq.num_joins, "num_tables": len(pq.tables), "num_predicates": pq.num_predicates,
                        "matching_samples": matching, "empty_bitmap_tables": empty_tbls,
                        "any_empty_bitmap": len(empty_tbls) > 0, "timings_ms": {},
                        "ground_truth_method": q.get("ground_truth_method", "benchmark_csv"),
                        "timed_out": bool(q.get("direct_timed_out", False)),
                        "in_train_90k": in_tr, "in_val_10k": in_va, "in_train_or_val": in_tr or in_va,
                    })

                jp = run_dir / f"seed{s}" / f"{w}.jsonl"
                jp.parent.mkdir(parents=True, exist_ok=True)
                with open(jp, "w", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                clean_recs = [r for r in recs if not r["in_train_or_val"]]
                per_seed_reports[s][w] = {
                    "original": summarize_per_query_records(recs, estimators),
                    "leakage_filtered": summarize_per_query_records(clean_recs, estimators),
                }
                per_seed_records[s][w] = recs

    agg_workloads: dict[str, Any] = {}
    for w in EVAL_WORKLOADS:
        w_out = {}
        for mode in ("original", "leakage_filtered"):
            m_out: dict[str, Any] = {}
            m_out["overall"] = {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["overall"][en] for s in seeds]) for en in estimators}
            jkeys = list(per_seed_reports[seeds[0]][w][mode]["by_joins"].keys())
            m_out["by_joins"] = {jk: {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_joins"][jk][en] for s in seeds]) for en in estimators} for jk in jkeys}
            m_out["by_train_range"] = {rk: {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_train_range"][rk][en] for s in seeds]) for en in estimators} for rk in ("within_train_max", "beyond_train_max")}
            m_out["by_bitmap"] = {bk: {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_bitmap"][bk][en] for s in seeds]) for en in estimators} for bk in ("empty_bitmap", "non_empty_bitmap")}
            z0 = per_seed_reports[seeds[0]][w][mode]["zero_cardinality"]
            if z0["n"] > 0:
                m_out["zero_cardinality"] = {"n": z0["n"], "shifted_qerror": {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["zero_cardinality"]["shifted_qerror"][en] for s in seeds]) for en in estimators}}
            w_out[mode] = m_out
        agg_workloads[w] = w_out

    paired = {}
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        paired[w] = {}
        clean_idx = [i for i, r in enumerate(per_seed_records[seeds[0]][w]) if r["actual"] >= 1 and not r["in_train_or_val"]]
        pairs = [
            (best_combined_name, "attn-stable"),
            (best_combined_name, "attn-residual"),
            (best_combined_name, "attn-adaptive"),
            (best_combined_name, "stat_hybrid"),
            (best_combined_name, mscn_best_name),
            (best_combined_name, "postgres"),
        ]
        if best_combined_name != "comb-all-5":
            pairs.append((best_combined_name, "comb-all-5"))
        for a, b in pairs:
            qa = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][a]) for s in seeds]))) for i in clean_idx]
            qb = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][b]) for s in seeds]))) for i in clean_idx]
            paired[w][f"{a}__vs__{b}"] = paired_bootstrap_comparison(qa, qb, n_bootstrap=2000, seed=42)

    summary = {
        "branch_id": BRANCH_ID,
        "seeds": seeds,
        "selected_best_combined": best_combined_name,
        "selected_best_config": best_cfg.to_dict(),
        "matched_mscn_combined": mscn_best_name,
        "matched_mscn_config": mscn_best_cfg.to_dict(),
        "candidate_dev_exploration_seed1": cand_dev_results,
        "leave_one_out_ablations_dev_seed1": ablation_dev_results,
        "models": model_meta,
        "extrapolation_above_train_max": extrap_stats,
        "job_light_q59_seed1": per_seed_records[seeds[0]]["job-light"][58],
        "workloads": agg_workloads,
        "paired_comparisons_clean": paired,
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_rows = [["workload", "mode", "estimator", "params", "med_mean", "geo_mean", "p95_mean", "p95_std", "p99_mean", "under_rate"]]
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        for mode in ("original", "leakage_filtered"):
            for en in estimators:
                o = agg_workloads[w][mode]["overall"][en]
                csv_rows.append([w, mode, en, model_meta[en]["params"], o["median"]["mean"], o["geo_mean"]["mean"], o["p95"]["mean"], o["p95"]["std"], o["p99"]["mean"], o["under_rate"]["mean"]])
    with open(res_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)

    _plot_branch08(summary, res_dir / "figures")

    print("\n=== Branch 08 Combined Architecture Summary (3 seeds, leakage-filtered Med / Geo / P95) ===", flush=True)
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        print(f"\n[{w}]", flush=True)
        for en in estimators:
            o = agg_workloads[w]["leakage_filtered"]["overall"][en]
            print(f"  {en:26s} | med={o['median']['mean']:5.2f} | geo={o['geo_mean']['mean']:5.2f} | p95={o['p95']['mean']:7.2f}±{o['p95']['std']:5.2f} | p99={o['p99']['mean']:8.2f}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-train", action="store_true")
    add_pg_args(ap)
    args = ap.parse_args(argv)
    run_branch08(pg_config_from_args(args), seeds=args.seeds, smoke=args.smoke, force_train=args.force_train)


if __name__ == "__main__":
    main()
