"""Branch 14: Pre-registered Fresh Confirmation Benchmark.

Two-phase strict pre-registration workflow:
  1. `--write-protocol`: Freezes all 21 estimator architectures, hyperparameters,
     all 51 unique neural checkpoint SHA-256 fingerprints, sample fingerprints, estimator
     selection rules, query-generation seeds, deduplication scope, and
     primary/secondary H1-H6 hypothesis specifications into
     `research_artifacts/confirmation/protocol.json` BEFORE any confirmation
     query is generated or evaluated.
  2. `--run`: Verifies all 51 checkpoint SHA-256 hashes and both sample
     fingerprints against `protocol.json`, generates fresh IMDb workloads
     (`confirmation_pos`: 2,500 positive queries = 500 per join 0..4;
     `confirmation_zero`: 250 zero-cardinality queries = 50 per join 0..4)
     strictly excluding canonical duplicates against ALL 10 prior workloads
     and without using PostgreSQL estimates or model predictions for filtering,
     evaluates all 21 frozen estimators across seeds 1..3, executes formal
     paired statistical tests for H1-H6 with Holm-Bonferroni correction,
     generates diagnostic figures, and saves compact reproducible artifacts
     under `research_artifacts/confirmation/`.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lca.config import ROOT
from lca.data import _build_schema, _read_csv
from lca.db import DEFAULT_SAMPLES_DIR, PGConfig, add_pg_args, connect_pg, pg_config_from_args
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.research import (
    ADAPTIVE_SAMPLES_DIR,
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    TRAIN_MAX_CARDINALITY,
    TRAIN_SPLIT_SIZE,
)
from lca.research.adaptive_sampling import NestedSampleStore
from lca.research.branch09_final import EXPERIMENT_MATRIX, _predict_single_family_batch
from lca.research.branch11_export import (
    ALL_8_WORKLOADS,
    ARTIFACTS_DIR,
    DETERMINISTIC_ESTIMATORS,
    _write_gzip_csv,
    _write_gzip_json,
    sha256_file,
)
from lca.research.canonicalize import canonicalize_parsed, load_train_val_signatures
from lca.research.combined import extract_adaptive_detailed
from lca.research.fanout import (
    StatisticalFanoutEstimator,
    extract_join_statistics_from_training,
    hybrid_combine,
)
from lca.research.metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_PERMUTATIONS,
    aggregate_seed_dicts,
    annotate_family_multiple_comparisons,
    compute_qerror,
    error_direction,
    holm_bonferroni_adjust,
    paired_bootstrap_comparison,
    signed_log_error,
    summarize_per_query_records,
)
from lca.research.relational_attention import build_relation_batch
from lca.research.runner import (
    collect_pg_cache_metadata,
    compute_pg_metadata_digest,
    git_metadata,
    make_postgres_estimator,
)
from lca.research.workloads import (
    GroupedStarCountCache,
    _generate_one_positive_split,
    _generate_one_zero_split,
    _sample_value_pools,
    compute_workload_fingerprint,
)

CONF_ARTIFACTS_DIR: Path = ARTIFACTS_DIR / "confirmation"
CONF_RESULTS_DIR: Path = RESEARCH_RESULTS_DIR / "14-confirmation-benchmark"
PROTOCOL_PATH: Path = CONF_ARTIFACTS_DIR / "protocol.json"

CONFIRMATION_POS_SEED: int = 202614
CONFIRMATION_ZERO_SEED: int = 202714
CONFIRMATION_PER_JOIN: int = 500  # 500 x 5 join counts (0..4) = 2,500 positive queries
CONFIRMATION_ZERO_TARGET: int = 250  # 50 x 5 join counts (0..4) = 250 zero-cardinality queries
DIRECT_TIMEOUT_MS: int = 800
GROUPED_TIMEOUT_MS: int = 60_000
STAT_SEED: int = 42

KEY_MODELS_FOCUS: tuple[str, ...] = (
    "E0_postgres",
    "E1_mscn_stable",
    "E2_mscn_matched",
    "E3_attn_stable",
    "E4_stat_pairwise",
    "E5_stat_hybrid",
    "E10b_mscn_matched_residual",
    "E11_attn_residual",
    "E12_comb_attn",
    "E12b_comb_mscn",
    "E12c_comb_all5",
)

# Pre-registered H1-H6 hypothesis specifications (frozen prior to query generation)
HYPOTHESIS_SPECS: dict[str, dict[str, Any]] = {
    "H1": {
        "question": "Does attention outperform parameter-matched MSCN?",
        "primary_test": "E3_attn_stable__vs__E2_mscn_matched__all_positive",
        "primary_metric": "geo_mean",
        "directional_expectation_for_support": "ratio < 1.0 (attention achieves lower Q-error than parameter-matched MSCN)",
        "tests": [
            {"name": "E3_attn_stable__vs__E2_mscn_matched__all_positive", "model_a": "E3_attn_stable", "model_b": "E2_mscn_matched", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": True},
            {"name": "E11_attn_residual__vs__E10b_mscn_matched_residual__all_positive", "model_a": "E11_attn_residual", "model_b": "E10b_mscn_matched_residual", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12_comb_attn__vs__E12b_comb_mscn__all_positive", "model_a": "E12_comb_attn", "model_b": "E12b_comb_mscn", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E3_attn_stable__vs__E1_mscn_stable__all_positive", "model_a": "E3_attn_stable", "model_b": "E1_mscn_stable", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": False},
        ],
    },
    "H2": {
        "question": "Does statistical fanout with residual learning improve generalization beyond the training cardinality range (>460,456,073)?",
        "primary_test": "E11_attn_residual__vs__E3_attn_stable__beyond_train_max",
        "primary_metric": "geo_mean",
        "directional_expectation_for_support": "ratio < 1.0 (residual learning anchored on statistical fanout reduces Q-error beyond train_max)",
        "tests": [
            {"name": "E11_attn_residual__vs__E3_attn_stable__beyond_train_max", "model_a": "E11_attn_residual", "model_b": "E3_attn_stable", "slice": "beyond_train_max", "primary_metric": "geo_mean", "is_primary": True},
            {"name": "E10b_mscn_matched_residual__vs__E2_mscn_matched__beyond_train_max", "model_a": "E10b_mscn_matched_residual", "model_b": "E2_mscn_matched", "slice": "beyond_train_max", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12b_comb_mscn__vs__E2_mscn_matched__beyond_train_max", "model_a": "E12b_comb_mscn", "model_b": "E2_mscn_matched", "slice": "beyond_train_max", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12_comb_attn__vs__E3_attn_stable__beyond_train_max", "model_a": "E12_comb_attn", "model_b": "E3_attn_stable", "slice": "beyond_train_max", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12b_comb_mscn__vs__E4_stat_pairwise__beyond_train_max", "model_a": "E12b_comb_mscn", "model_b": "E4_stat_pairwise", "slice": "beyond_train_max", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12b_comb_mscn__vs__E5_stat_hybrid__beyond_train_max", "model_a": "E12b_comb_mscn", "model_b": "E5_stat_hybrid", "slice": "beyond_train_max", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12b_comb_mscn__vs__E0_postgres__beyond_train_max", "model_a": "E12b_comb_mscn", "model_b": "E0_postgres", "slice": "beyond_train_max", "primary_metric": "geo_mean", "is_primary": False},
        ],
    },
    "H3": {
        "question": "Does adaptive sampling improve empty-bitmap and zero-cardinality performance?",
        "primary_test": "E8_attn_adaptive__vs__E3_attn_stable__empty_1k_bitmap",
        "co_primary_test": "E8_attn_adaptive__vs__E3_attn_stable__zero_cardinality_shifted",
        "primary_metric": "geo_mean",
        "directional_expectation_for_support": "ratio < 1.0 (adaptive sampling reduces Q-error on empty-1k-bitmap positive queries and shifted Q-error on zero-cardinality queries)",
        "tests": [
            {"name": "E8_attn_adaptive__vs__E3_attn_stable__empty_1k_bitmap", "model_a": "E8_attn_adaptive", "model_b": "E3_attn_stable", "slice": "empty_1k_bitmap", "primary_metric": "geo_mean", "is_primary": True},
            {"name": "E8_attn_adaptive__vs__E3_attn_stable__zero_cardinality_shifted", "model_a": "E8_attn_adaptive", "model_b": "E3_attn_stable", "slice": "zero_cardinality_shifted", "primary_metric": "geo_mean", "is_primary": True},
            {"name": "E12_comb_attn__vs__E11_attn_residual__empty_1k_bitmap", "model_a": "E12_comb_attn", "model_b": "E11_attn_residual", "slice": "empty_1k_bitmap", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12_comb_attn__vs__E11_attn_residual__zero_cardinality_shifted", "model_a": "E12_comb_attn", "model_b": "E11_attn_residual", "slice": "zero_cardinality_shifted", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12b_comb_mscn__vs__E10b_mscn_matched_residual__empty_1k_bitmap", "model_a": "E12b_comb_mscn", "model_b": "E10b_mscn_matched_residual", "slice": "empty_1k_bitmap", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12b_comb_mscn__vs__E10b_mscn_matched_residual__zero_cardinality_shifted", "model_a": "E12b_comb_mscn", "model_b": "E10b_mscn_matched_residual", "slice": "zero_cardinality_shifted", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12b_comb_mscn__vs__E0_postgres__zero_cardinality_shifted", "model_a": "E12b_comb_mscn", "model_b": "E0_postgres", "slice": "zero_cardinality_shifted", "primary_metric": "geo_mean", "is_primary": False},
        ],
    },
    "H4": {
        "question": "Does combined MSCN (E12b) outperform combined Attention (E12) overall?",
        "primary_test": "E12b_comb_mscn__vs__E12_comb_attn__all_positive",
        "primary_metric": "geo_mean",
        "directional_expectation_for_support": "ratio < 1.0 (E12b achieves lower overall Q-error than E12)",
        "tests": [
            {"name": "E12b_comb_mscn__vs__E12_comb_attn__all_positive", "model_a": "E12b_comb_mscn", "model_b": "E12_comb_attn", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": True},
            {"name": "E12b_comb_mscn__vs__E0_postgres__all_positive", "model_a": "E12b_comb_mscn", "model_b": "E0_postgres", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12_comb_attn__vs__E0_postgres__all_positive", "model_a": "E12_comb_attn", "model_b": "E0_postgres", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12b_comb_mscn__vs__E5_stat_hybrid__all_positive", "model_a": "E12b_comb_mscn", "model_b": "E5_stat_hybrid", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12b_comb_mscn__vs__E10b_mscn_matched_residual__all_positive", "model_a": "E12b_comb_mscn", "model_b": "E10b_mscn_matched_residual", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": False},
        ],
    },
    "H5": {
        "question": "Does combined Attention (E12) achieve better P95 Q-error specifically on three-join and four-join queries?",
        "primary_test": "E12_comb_attn__vs__E12b_comb_mscn__joins_3_and_4",
        "primary_metric": "p95",
        "directional_expectation_for_support": "ratio < 1.0 on P95 (E12 achieves lower P95 Q-error than E12b on 3-join and 4-join queries)",
        "tests": [
            {"name": "E12_comb_attn__vs__E12b_comb_mscn__joins_3_and_4", "model_a": "E12_comb_attn", "model_b": "E12b_comb_mscn", "slice": "joins_3_and_4", "primary_metric": "p95", "is_primary": True},
            {"name": "E12_comb_attn__vs__E12b_comb_mscn__joins_3", "model_a": "E12_comb_attn", "model_b": "E12b_comb_mscn", "slice": "joins_3", "primary_metric": "p95", "is_primary": False},
            {"name": "E12_comb_attn__vs__E12b_comb_mscn__joins_4", "model_a": "E12_comb_attn", "model_b": "E12b_comb_mscn", "slice": "joins_4", "primary_metric": "p95", "is_primary": False},
        ],
    },
    "H6": {
        "question": "Does combining all enhancements (E12c) provide measurable benefits over the simpler combined architectures (E12, E12b)?",
        "primary_test": "E12c_comb_all5__vs__E12b_comb_mscn__all_positive",
        "primary_metric": "geo_mean",
        "directional_expectation_for_support": "ratio < 1.0 (E12c achieves lower Q-error than E12b or E12)",
        "tests": [
            {"name": "E12c_comb_all5__vs__E12b_comb_mscn__all_positive", "model_a": "E12c_comb_all5", "model_b": "E12b_comb_mscn", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": True},
            {"name": "E12c_comb_all5__vs__E12_comb_attn__all_positive", "model_a": "E12c_comb_all5", "model_b": "E12_comb_attn", "slice": "all_positive", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12c_comb_all5__vs__E12b_comb_mscn__joins_3_and_4", "model_a": "E12c_comb_all5", "model_b": "E12b_comb_mscn", "slice": "joins_3_and_4", "primary_metric": "p95", "is_primary": False},
            {"name": "E12c_comb_all5__vs__E12_comb_attn__joins_3_and_4", "model_a": "E12c_comb_all5", "model_b": "E12_comb_attn", "slice": "joins_3_and_4", "primary_metric": "p95", "is_primary": False},
            {"name": "E12c_comb_all5__vs__E12b_comb_mscn__beyond_train_max", "model_a": "E12c_comb_all5", "model_b": "E12b_comb_mscn", "slice": "beyond_train_max", "primary_metric": "geo_mean", "is_primary": False},
            {"name": "E12c_comb_all5__vs__E12b_comb_mscn__zero_cardinality_shifted", "model_a": "E12c_comb_all5", "model_b": "E12b_comb_mscn", "slice": "zero_cardinality_shifted", "primary_metric": "geo_mean", "is_primary": False},
        ],
    },
}


def write_frozen_protocol(out_path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    """Generate and freeze the pre-registration protocol JSON prior to workload generation."""
    models_meta = json.loads((ARTIFACTS_DIR / "metadata" / "models_metadata.json").read_text(encoding="utf-8"))
    wl_meta = json.loads((ARTIFACTS_DIR / "metadata" / "workloads_metadata.json").read_text(encoding="utf-8"))

    frozen_models: dict[str, Any] = {}
    total_checkpoints = 0
    for mid, mdata in models_meta.items():
        ckpt_hashes = {}
        for sk, sdata in mdata.get("seeds", {}).items():
            if "checkpoint_sha256" in sdata:
                ckpt_hashes[sk] = {
                    "relpath": sdata["checkpoint_relpath"],
                    "sha256": sdata["checkpoint_sha256"],
                    "bytes": sdata["checkpoint_bytes"],
                    "best_epoch": sdata.get("best_epoch"),
                }
                total_checkpoints += 1
        frozen_models[mid] = {
            "label": mdata["label"],
            "family": mdata["family"],
            "params": mdata["params"],
            "deterministic": mdata["deterministic"],
            "config": mdata.get("config"),
            "combined_config": mdata.get("combined_config"),
            "rel_mode": mdata.get("rel_mode"),
            "structural_groups": mdata.get("structural_groups"),
            "residual_loss": mdata.get("residual_loss"),
            "routing_rule": mdata.get("routing_rule"),
            "stat_mode": mdata.get("stat_mode"),
            "checkpoints": ckpt_hashes,
        }

    protocol = {
        "protocol_version": 1,
        "status": "FROZEN_PRE_REGISTRATION",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_at_freeze": git_metadata(),
        "governance_rules": [
            "No new model architectures, retraining, hyperparameter changes, or routing changes permitted.",
            "All 51 unique neural checkpoint SHA-256 checksums and both sample fingerprints must be verified against this file before inference.",
            "Estimator selection rules are frozen from prior development evaluation (E12b primary overall combined model; E12 primary attention combined model); zero post-hoc tuning on confirmation results.",
            "Neither PostgreSQL EXPLAIN estimates nor any learned model predictions may be used to accept, reject, or select confirmation queries.",
            "All ground-truth cardinalities must be exact (direct COUNT(*) or algebraically exact grouped star count); all rejections, timeouts, and fallbacks must be logged and archived.",
            "Canonical duplicates against all 10 prior training, validation, development, and evaluation workloads must be excluded.",
        ],
        "frozen_samples": {
            "sample_seed": wl_meta["sample_seed"],
            "sample_1k_fingerprint": wl_meta["sample_1k_fingerprint"],
            "nested_100k_fingerprint": wl_meta["nested_100k_fingerprint"],
        },
        "frozen_estimator_count": len(frozen_models),
        "frozen_checkpoint_count": total_checkpoints,
        "frozen_estimators": frozen_models,
        "focus_estimators": list(KEY_MODELS_FOCUS),
        "workload_specification": {
            "confirmation_pos": {
                "target_total": CONFIRMATION_PER_JOIN * 5,
                "per_join_count": CONFIRMATION_PER_JOIN,
                "join_counts": [0, 1, 2, 3, 4],
                "random_seed": CONFIRMATION_POS_SEED,
                "direct_timeout_ms": DIRECT_TIMEOUT_MS,
                "grouped_timeout_ms": GROUPED_TIMEOUT_MS,
            },
            "confirmation_zero": {
                "target_total": CONFIRMATION_ZERO_TARGET,
                "per_join_target": CONFIRMATION_ZERO_TARGET // 5,
                "join_counts": [0, 1, 2, 3, 4],
                "random_seed": CONFIRMATION_ZERO_SEED,
                "direct_timeout_ms": DIRECT_TIMEOUT_MS,
                "grouped_timeout_ms": 30_000,
            },
            "excluded_prior_workloads": [
                "train_90k (data/train.csv[0:90000])",
                "val_10k (data/train.csv[90000:100000])",
                *ALL_8_WORKLOADS,
            ],
            "prior_workload_fingerprints": {
                w: wl_meta["workloads"][w]["fingerprint"] for w in ALL_8_WORKLOADS
            },
        },
        "statistical_protocol": {
            "unit_of_observation": "query",
            "seeds": [1, 2, 3],
            "seed_aggregation": "mean across seeds of per-seed slice metrics; sample std (ddof=1)",
            "paired_bootstrap_resamples": DEFAULT_BOOTSTRAP_RESAMPLES,
            "paired_permutations": DEFAULT_PERMUTATIONS,
            "random_seed": STAT_SEED,
            "alpha": 0.05,
            "multiple_comparison_correction": "Holm-Bonferroni across the 7 global primary endpoints (H1, H2, H3-empty, H3-zero, H4, H5, H6) AND separately within each hypothesis's full test family.",
            "train_max_cardinality": TRAIN_MAX_CARDINALITY,
        },
        "hypotheses": HYPOTHESIS_SPECS,
    }

    # Validate every focus model & hypothesis model key exists in frozen_models before writing
    for k in KEY_MODELS_FOCUS:
        assert k in frozen_models, f"Unknown focus model key: {k}"
    for hid, hspec in HYPOTHESIS_SPECS.items():
        for ts in hspec["tests"]:
            assert ts["model_a"] in frozen_models, f"{hid}: unknown model_a {ts['model_a']}"
            assert ts["model_b"] in frozen_models, f"{hid}: unknown model_b {ts['model_b']}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes((json.dumps(protocol, indent=2) + "\n").encode("utf-8"))
    return protocol


def verify_frozen_assets(protocol: dict[str, Any], store: SampleStore, nested_store: NestedSampleStore) -> dict[str, Any]:
    """Assert every single frozen checkpoint SHA-256 and sample fingerprint matches protocol.json."""
    assert store.fingerprint == protocol["frozen_samples"]["sample_1k_fingerprint"], (
        f"1k sample fingerprint drift: {store.fingerprint} != {protocol['frozen_samples']['sample_1k_fingerprint']}"
    )
    assert nested_store.fingerprint == protocol["frozen_samples"]["nested_100k_fingerprint"], (
        f"Nested 100k sample fingerprint drift: {nested_store.fingerprint} != {protocol['frozen_samples']['nested_100k_fingerprint']}"
    )
    verified_ckpts = 0
    for mid, mspec in protocol["frozen_estimators"].items():
        for sk, cinfo in mspec["checkpoints"].items():
            p = ROOT / cinfo["relpath"]
            assert p.exists(), f"Missing frozen checkpoint: {p}"
            actual_sha = sha256_file(p)
            assert actual_sha == cinfo["sha256"], (
                f"Frozen checkpoint SHA-256 mismatch for {mid} seed {sk}: {actual_sha} != {cinfo['sha256']}"
            )
            verified_ckpts += 1
    assert verified_ckpts == int(protocol["frozen_checkpoint_count"]), (
        f"Verified {verified_ckpts} checkpoints != expected {protocol['frozen_checkpoint_count']}"
    )
    return {
        "verified_checkpoints": verified_ckpts,
        "sample_1k_verified": True,
        "nested_100k_verified": True,
    }


def load_all_prior_canonical_signatures() -> tuple[set[tuple], dict[str, int]]:
    """Collect canonical signatures from train_90k, val_10k, and all 8 prior benchmark workloads."""
    train_sigs, val_sigs = load_train_val_signatures()
    all_sigs: set[tuple] = set(train_sigs) | set(val_sigs)
    counts: dict[str, int] = {
        "train_90k_unique": len(train_sigs),
        "val_10k_unique": len(val_sigs),
    }
    for w in ALL_8_WORKLOADS:
        wl_path = ARTIFACTS_DIR / "workloads" / f"{w}.json.gz"
        with gzip.open(wl_path, "rt", encoding="utf-8") as f:
            recs = json.load(f)
        w_sigs = set()
        for r in recs:
            sig = canonicalize_parsed(parse_sql(r["raw_sql"])).signature
            w_sigs.add(sig)
        counts[f"{w}_unique"] = len(w_sigs)
        all_sigs |= w_sigs
    counts["total_prior_unique_signatures"] = len(all_sigs)
    return all_sigs, counts


def _summarize_rejections(rejections: list[dict[str, Any]]) -> dict[str, Any]:
    by_reason = collections.Counter(r.get("reason", "unknown") for r in rejections)
    timeouts = [r for r in rejections if r.get("reason") == "timeout"]
    errors = [r for r in rejections if r.get("reason") in ("sql_error", "implementation_error", "unsupported_sql")]
    return {
        "total_rejected": len(rejections),
        "by_reason": dict(sorted(by_reason.items())),
        "timeout_count": len(timeouts),
        "error_count": len(errors),
        "sample_timeouts": timeouts[:10],
        "sample_errors": errors[:10],
    }


def _generate_confirmation_figures(
    cpub: dict[str, Any],
    b11_pub: dict[str, Any],
    fig_dir: Path,
) -> list[str]:
    """Generate publication-quality comparison figures for Branch 14 confirmation results."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Figure 1: Original independent_test (n=1,000) vs Fresh confirmation_pos (n=2,500) for key models
    focus = [
        ("E0_postgres", "E0 PG"),
        ("E1_mscn_stable", "E1 MSCN"),
        ("E2_mscn_matched", "E2 MSCN-M"),
        ("E3_attn_stable", "E3 Attn"),
        ("E4_stat_pairwise", "E4 Stat"),
        ("E5_stat_hybrid", "E5 Hybrid"),
        ("E10b_mscn_matched_residual", "E10b M-Res"),
        ("E11_attn_residual", "E11 A-Res"),
        ("E12_comb_attn", "E12 C-Attn"),
        ("E12b_comb_mscn", "E12b C-MSCN"),
        ("E12c_comb_all5", "E12c All5"),
    ]
    orig_ov = b11_pub["workloads"]["independent_test"]["leakage_filtered"]["overall"]
    conf_ov = cpub["workloads"]["confirmation_pos"]["overall"]

    x = np.arange(len(focus))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=180)
    for ax, metric, title in (
        (axes[0], "geo_mean", "Geometric Mean Q-Error (log scale)"),
        (axes[1], "p95", "P95 Q-Error (log scale)"),
    ):
        y_orig = [float(orig_ov[k][metric]["mean"]) for k, _ in focus]
        y_conf = [float(conf_ov[k][metric]["mean"]) for k, _ in focus]
        ax.bar(x - w / 2, y_orig, width=w, label="Original independent_test (n=1,000)", color="#5b8db8", alpha=0.9)
        ax.bar(x + w / 2, y_conf, width=w, label="Fresh confirmation_pos (n=2,500)", color="#d95f02", alpha=0.9)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in focus], rotation=35, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Q-Error (lower is better)")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=8.5)
    fig.suptitle("Branch 14 Fresh Confirmation vs Original independent_test (11 Focus Estimators)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig_14_confirmation_vs_original.{ext}"
        fig.savefig(p, bbox_inches="tight")
        saved.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    plt.close(fig)

    # Figure 2: Forest plot of H1-H6 Primary Hypothesis Ratios with 95% Query-Clustered Bootstrap CIs
    primary_rows = cpub["global_primary_family"]
    fig, ax = plt.subplots(figsize=(11.0, 5.4), dpi=180)
    y_pos = np.arange(len(primary_rows))[::-1]
    for idx, row in enumerate(primary_rows):
        y = y_pos[idx]
        r = float(row["ratio"])
        lo = float(row["ratio_ci_low"])
        hi = float(row["ratio_ci_high"])
        p_h = float(row["p_holm_global"])
        col = "#1b9e77" if (p_h < 0.05 and r < 1.0) else ("#d95f02" if (p_h < 0.05 and r > 1.0) else "#7570b3")
        ax.errorbar(r, y, xerr=[[max(0.0, r - lo)], [max(0.0, hi - r)]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=7)
        ax.text(
            max(hi, r) * 1.04,
            y,
            f"ratio={r:.3f} [{lo:.3f}, {hi:.3f}], p_Holm={p_h:.4f}",
            va="center",
            fontsize=8.2,
        )
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.1, alpha=0.75)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([row["short_label"] for row in primary_rows], fontsize=8.8)
    ax.set_xlabel("Metric Ratio (Model A / Model B; < 1.0 favors Model A, log scale)")
    ax.set_title("Pre-Registered Primary Hypothesis Tests (H1-H6) — 95% Bootstrap CIs & Global Holm p-values", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    # Expand xlim slightly for text labels
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin * 0.85, xmax * 3.4)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig_14_hypotheses_forest.{ext}"
        fig.savefig(p, bbox_inches="tight")
        saved.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    plt.close(fig)

    # Figure 3: E12 vs E12b by Join Count (0..4) — Geo-Mean & P95 on confirmation_pos (500 queries/join)
    bj = cpub["workloads"]["confirmation_pos"]["by_joins"]
    joins = [0, 1, 2, 3, 4]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
    for ax, metric, title in (
        (axes[0], "geo_mean", "Geo-Mean Q-Error by Join Count (500 queries/bin)"),
        (axes[1], "p95", "P95 Q-Error by Join Count (500 queries/bin)"),
    ):
        for mk, lbl, col, mkr in (
            ("E0_postgres", "E0 PostgreSQL", "#7f7f7f", "^"),
            ("E3_attn_stable", "E3 Attention", "#e7298a", "s"),
            ("E12_comb_attn", "E12 Comb-Attn", "#1b9e77", "o"),
            ("E12b_comb_mscn", "E12b Comb-MSCN", "#d95f02", "D"),
            ("E12c_comb_all5", "E12c All-5", "#7570b3", "v"),
        ):
            ys = [float(bj[str(j)]["metrics"][mk][metric]["mean"]) for j in joins]
            ax.plot(joins, ys, marker=mkr, linewidth=2.0, markersize=6, label=lbl, color=col)
        ax.set_yscale("log")
        ax.set_xticks(joins)
        ax.set_xlabel("Number of Joins")
        ax.set_ylabel("Q-Error (log scale)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(fontsize=8.2)
    fig.suptitle("Confirmation Benchmark Scaling Across Join Counts (n=500 per join count)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig_14_join_scaling.{ext}"
        fig.savefig(p, bbox_inches="tight")
        saved.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    plt.close(fig)

    return saved


def run_confirmation_benchmark(
    pg_cfg: PGConfig,
    *,
    seeds: list[int] = [1, 2, 3],
    reuse_generated_pos: bool = False,
) -> dict[str, Any]:
    """Execute the complete pre-registered Branch 14 confirmation benchmark."""
    t_all = time.time()
    assert PROTOCOL_PATH.exists(), f"Pre-registered protocol missing: {PROTOCOL_PATH}. Run --write-protocol first!"
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    protocol_sha = sha256_file(PROTOCOL_PATH)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Branch 14] Running frozen confirmation benchmark on device={dev}", flush=True)
    print(f"[Branch 14] Protocol SHA-256: {protocol_sha}", flush=True)

    # 1. Load frozen samples & verify ALL 51 frozen checkpoints against protocol.json
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    nested_store = NestedSampleStore.load(ADAPTIVE_SAMPLES_DIR / f"seed{store.seed}", base_store=store)
    freeze_check = verify_frozen_assets(protocol, store, nested_store)
    print(
        f"[Branch 14] Verified {freeze_check['verified_checkpoints']} frozen checkpoints + 1k/100k sample fingerprints.",
        flush=True,
    )

    # 2. Load frozen schema & training-only join statistics
    tables_tr, joins_tr, preds_tr, labels_tr = _read_csv(ROOT / "data" / "train")
    schema = _build_schema(
        tables_tr[:TRAIN_SPLIT_SIZE],
        joins_tr[:TRAIN_SPLIT_SIZE],
        preds_tr[:TRAIN_SPLIT_SIZE],
        labels_tr[:TRAIN_SPLIT_SIZE],
    )
    join_stats = extract_join_statistics_from_training()
    stat_pair = StatisticalFanoutEstimator(join_stats, mode="pairwise", empty_alpha=0.5)
    stat_indep = StatisticalFanoutEstimator(join_stats, mode="independence", empty_alpha=0.5)

    # 3. Load ALL prior canonical signatures (train_90k + val_10k + all 8 prior workloads)
    train_sigs, val_sigs = load_train_val_signatures()
    prior_sigs, prior_sig_counts = load_all_prior_canonical_signatures()
    forbidden_sigs = set(prior_sigs)
    print(
        f"[Branch 14] Loaded {len(forbidden_sigs):,} unique canonical signatures across all 10 prior workloads for strict exclusion.",
        flush=True,
    )

    # 4. Generate fresh confirmation_pos (2,500) and confirmation_zero (250) on live IMDb PostgreSQL
    CONF_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    CONF_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    est_keys = [row[0] for row in EXPERIMENT_MATRIX]

    t_gen = time.time()
    with connect_pg(pg_cfg, readonly=True, timeout_ms=60_000) as conn:
        pg_meta = collect_pg_cache_metadata(conn)
        pg_digest = compute_pg_metadata_digest(pg_meta)
        pools = _sample_value_pools(conn)
        grouped_cache = GroupedStarCountCache(conn)

        pos_saved = CONF_ARTIFACTS_DIR / "confirmation_pos.json.gz"
        pos_rej_saved = CONF_ARTIFACTS_DIR / "confirmation_pos_rejections.json.gz"
        if reuse_generated_pos and pos_saved.exists() and pos_rej_saved.exists():
            print(f"[Branch 14] Reusing already-generated {pos_saved} (verifying invariants)...", flush=True)
            with gzip.open(pos_saved, "rt", encoding="utf-8") as f:
                pos_raw = json.load(f)
            with gzip.open(pos_rej_saved, "rt", encoding="utf-8") as f:
                pos_rej = json.load(f)
            for r in pos_raw:
                forbidden_sigs.add(canonicalize_parsed(parse_sql(r["raw_sql"])).signature)
            print(f"[Branch 14] Loaded {len(pos_raw)} positive queries + {len(pos_rej)} rejection logs.", flush=True)
        else:
            print(
                f"[Branch 14] Generating confirmation_pos ({CONFIRMATION_PER_JOIN * 5} queries = {CONFIRMATION_PER_JOIN}/join, seed={CONFIRMATION_POS_SEED})...",
                flush=True,
            )
            pos_raw, pos_rej = _generate_one_positive_split(
                "confirmation_pos",
                conn,
                store,
                pools,
                forbidden_sigs,
                per_join_count=CONFIRMATION_PER_JOIN,
                seed=CONFIRMATION_POS_SEED,
                direct_timeout_ms=DIRECT_TIMEOUT_MS,
                grouped_timeout_ms=GROUPED_TIMEOUT_MS,
                grouped_cache=grouped_cache,
            )

        zero_saved = CONF_ARTIFACTS_DIR / "confirmation_zero.json.gz"
        zero_rej_saved = CONF_ARTIFACTS_DIR / "confirmation_zero_rejections.json.gz"
        if reuse_generated_pos and zero_saved.exists() and zero_rej_saved.exists():
            print(f"[Branch 14] Reusing already-generated {zero_saved} (verifying invariants)...", flush=True)
            with gzip.open(zero_saved, "rt", encoding="utf-8") as f:
                zero_raw = json.load(f)
            with gzip.open(zero_rej_saved, "rt", encoding="utf-8") as f:
                zero_rej = json.load(f)
        else:
            print(
                f"[Branch 14] Generating confirmation_zero ({CONFIRMATION_ZERO_TARGET} queries = {CONFIRMATION_ZERO_TARGET // 5}/join, seed={CONFIRMATION_ZERO_SEED})...",
                flush=True,
            )
            zero_raw, zero_rej = _generate_one_zero_split(
                "confirmation_zero",
                conn,
                store,
                pools,
                forbidden_sigs,
                target_count=CONFIRMATION_ZERO_TARGET,
                seed=CONFIRMATION_ZERO_SEED,
                direct_timeout_ms=DIRECT_TIMEOUT_MS,
                grouped_timeout_ms=30_000,
                grouped_cache=grouped_cache,
            )
        gen_seconds = round(time.time() - t_gen, 2)
        print(
            f"[Branch 14] Generation finished in {gen_seconds:.1f}s "
            f"(pos_rejected={len(pos_rej)}, zero_rejected={len(zero_rej)}).",
            flush=True,
        )

        # Verify ZERO canonical overlap against all 10 prior workloads and between pos & zero!
        pos_sigs = {canonicalize_parsed(parse_sql(r["raw_sql"])).signature for r in pos_raw}
        zero_sigs = {canonicalize_parsed(parse_sql(r["raw_sql"])).signature for r in zero_raw}
        assert len(pos_sigs) == len(pos_raw) == CONFIRMATION_PER_JOIN * 5
        assert len(zero_sigs) == len(zero_raw) == CONFIRMATION_ZERO_TARGET
        assert len(pos_sigs & prior_sigs) == 0, "Canonical duplicate found against prior workloads in confirmation_pos!"
        assert len(zero_sigs & prior_sigs) == 0, "Canonical duplicate found against prior workloads in confirmation_zero!"
        assert len(pos_sigs & zero_sigs) == 0, "Canonical overlap between confirmation_pos and confirmation_zero!"

        # 5. Evaluate ALL 21 frozen estimators across seeds 1..3 on both confirmation workloads
        workloads_raw = {
            "confirmation_pos": (pos_raw, pos_rej),
            "confirmation_zero": (zero_raw, zero_rej),
        }
        conf_wl_meta: dict[str, Any] = {}
        conf_pub_workloads: dict[str, Any] = {}
        exported_data: dict[str, tuple[list[dict[str, Any]], dict[int, dict[str, np.ndarray]]]] = {}

        for w, (raw_rows, rej_rows) in workloads_raw.items():
            t_w = time.time()
            parsed = [parse_sql(r["raw_sql"]) for r in raw_rows]
            canons = [canonicalize_parsed(pq) for pq in parsed]
            bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]
            tables_list = [pq.tables for pq in parsed]
            joins_list = [pq.joins for pq in parsed]
            preds_list = [pq.predicates for pq in parsed]
            n_joins = np.array([pq.num_joins for pq in parsed])

            base6 = encode_parsed_queries(parsed, bms, schema)
            mt, mp, mj = base6[0].shape[1], base6[1].shape[1], base6[2].shape[1]
            rel_t = build_relation_batch(tables_list, preds_list, joins_list, mt, mp, mj)
            _, w_afeats, w_rcnts, w_sused, _ = extract_adaptive_detailed(
                tables_list, preds_list, nested_store, threshold=0, max_tier=100_000
            )
            st_pair_batch = stat_pair.estimate_batch(tables_list, bms)
            st_indep_batch = stat_indep.estimate_batch(tables_list, bms)

            # Build rich reproducible workload records matching Branch 11 schema
            wl_records: list[dict[str, Any]] = []
            for i, (q, pq, cq, bm) in enumerate(zip(raw_rows, parsed, canons, bms)):
                actual = int(q["actual"])
                in_tr = cq.signature in train_sigs
                in_va = cq.signature in val_sigs
                matching = {tbl: int(bm[ti].sum()) for ti, tbl in enumerate(pq.tables)}
                empty_tbls = [tbl for tbl, cnt in matching.items() if cnt == 0]
                wl_records.append({
                    "query_id": q["query_id"],
                    "workload": w,
                    "raw_sql": q["raw_sql"],
                    "canonical_sql": cq.canonical_sql,
                    "canonical_hash": cq.query_hash,
                    "actual": actual,
                    "num_joins": pq.num_joins,
                    "num_tables": len(pq.tables),
                    "num_predicates": pq.num_predicates,
                    "ground_truth_method": q["ground_truth_method"],
                    "ground_truth_exec_ms": q.get("ground_truth_exec_ms"),
                    "direct_timed_out": bool(q.get("direct_timed_out", False)),
                    "profile": q.get("profile"),
                    "in_train_90k": in_tr,
                    "in_val_10k": in_va,
                    "in_train_or_val": in_tr or in_va,
                    "matching_samples": matching,
                    "empty_bitmap_tables": empty_tbls,
                    "any_empty_bitmap": len(empty_tbls) > 0,
                    "adaptive_counts": {tbl: int(w_rcnts[i][ti]) for ti, tbl in enumerate(pq.tables)},
                    "adaptive_sizes": {tbl: int(w_sused[i][ti]) for ti, tbl in enumerate(pq.tables)},
                    "exceeds_train_max": actual > TRAIN_MAX_CARDINALITY,
                })

            wl_fp = compute_workload_fingerprint(wl_records)
            wl_rel = f"confirmation/{w}.json.gz"
            _write_gzip_json(ARTIFACTS_DIR / wl_rel, wl_records)

            rej_rel = f"confirmation/{w}_rejections.json.gz"
            _write_gzip_json(ARTIFACTS_DIR / rej_rel, rej_rows)

            # Evaluate PostgreSQL EXPLAIN via v2 metadata-validated cache
            pg_est = make_postgres_estimator(
                conn,
                name="E0_postgres",
                cache_path=pg_cache_dir / f"{w}.json",
                workload_name=w,
                workload_fingerprint=wl_fp,
                db_metadata=pg_meta,
            )
            pg_preds = np.array(
                [
                    max(float(pg_est.predict_single(pq, bm, {"query_id": r["query_id"], "canonical_query": cq})[0]), 1.0)
                    for r, pq, cq, bm in zip(wl_records, parsed, canons, bms)
                ],
                dtype=np.float64,
            )
            pg_est.metadata["flush_cache"]()

            # Evaluate all 21 estimators across seeds 1..3
            preds_by_seed: dict[int, dict[str, np.ndarray]] = {}
            for s in seeds:
                pmap: dict[str, np.ndarray] = {
                    "E0_postgres": pg_preds,
                    "E4_stat_pairwise": st_pair_batch["cardinality"],
                    "E4b_stat_indep": st_indep_batch["cardinality"],
                }
                for key, _, fam, folder in EXPERIMENT_MATRIX:
                    if fam in ("postgres", "stat", "hybrid"):
                        continue
                    pc, _ = _predict_single_family_batch(
                        fam, folder, s, parsed, bms, w_afeats, base6, rel_t, store, nested_store, models_root, dev
                    )
                    pmap[key] = np.asarray(pc, dtype=np.float64)
                hyb_cards, _ = hybrid_combine(
                    st_pair_batch["cardinality"],
                    pmap["E3_attn_stable"],
                    n_joins,
                    st_pair_batch["used_empty_fallback"],
                )
                pmap["E5_stat_hybrid"] = np.asarray(hyb_cards, dtype=np.float64)
                preds_by_seed[s] = pmap

            # Export full-precision raw predictions CSV.gz
            pred_rows: list[list[Any]] = []
            for key in est_keys:
                if key in DETERMINISTIC_ESTIMATORS:
                    arr = preds_by_seed[seeds[0]][key]
                    for i, rec in enumerate(wl_records):
                        pv = max(float(arr[i]), 1.0)
                        pred_rows.append([w, rec["query_id"], key, "deterministic", store.seed, rec["actual"], f"{pv:.12g}"])
                else:
                    for s in seeds:
                        arr = preds_by_seed[s][key]
                        for i, rec in enumerate(wl_records):
                            pv = max(float(arr[i]), 1.0)
                            pred_rows.append([w, rec["query_id"], key, str(s), store.seed, rec["actual"], f"{pv:.12g}"])

            pred_rel = f"confirmation/{w}_predictions.csv.gz"
            _write_gzip_csv(
                ARTIFACTS_DIR / pred_rel,
                ["workload", "query_id", "model_id", "train_seed", "sample_seed", "actual", "predicted"],
                pred_rows,
            )
            exported_data[w] = (wl_records, preds_by_seed)

            # Aggregate summary tables (overall + all stratifications, ddof=1)
            per_seed_summaries: dict[int, dict[str, Any]] = {}
            for s in seeds:
                recs_s = []
                for i, rec in enumerate(wl_records):
                    actual = rec["actual"]
                    preds_i, qerrs_i, sqerrs_i, sles_i, dirs_i = {}, {}, {}, {}, {}
                    for en in est_keys:
                        pv = max(float(preds_by_seed[s][en][i]), 1.0)
                        preds_i[en] = pv
                        qe, sqe = compute_qerror(pv, actual)
                        qerrs_i[en] = float(qe) if qe is not None else None
                        sqerrs_i[en] = float(sqe)
                        sles_i[en] = signed_log_error(pv, actual)
                        dirs_i[en] = error_direction(pv, actual)
                    recs_s.append({
                        **rec,
                        "predictions": preds_i,
                        "qerrors": qerrs_i,
                        "shifted_qerrors": sqerrs_i,
                        "signed_log_errors": sles_i,
                        "error_directions": dirs_i,
                    })
                per_seed_summaries[s] = summarize_per_query_records(recs_s, est_keys)

            r0 = per_seed_summaries[seeds[0]]
            w_pub: dict[str, Any] = {
                "total_queries": r0["total_queries"],
                "positive_queries": r0["positive_queries"],
                "zero_cardinality_queries": r0["zero_cardinality_queries"],
                "overall": {
                    en: aggregate_seed_dicts(
                        [per_seed_summaries[s]["overall"][en] for s in seeds],
                        keys=("median", "mean", "geo_mean", "p90", "p95", "p99", "max", "under_rate", "over_rate", "exact_rate", "mean_signed_log_err"),
                        ddof=1,
                    )
                    for en in est_keys
                },
            }
            for grp in ("by_joins", "by_predicates", "by_actual_range", "by_bitmap", "by_train_range"):
                w_pub[grp] = {
                    gk: {
                        "n": r0[grp][gk][est_keys[0]]["n"],
                        "metrics": {
                            en: aggregate_seed_dicts(
                                [per_seed_summaries[s][grp][gk][en] for s in seeds],
                                keys=("median", "mean", "geo_mean", "p90", "p95", "p99", "max", "under_rate", "over_rate"),
                                ddof=1,
                            )
                            for en in est_keys
                        },
                    }
                    for gk in r0[grp].keys()
                }
            z0 = r0["zero_cardinality"]
            if z0["n"] > 0:
                w_pub["zero_cardinality"] = {
                    "n": z0["n"],
                    "convention": z0["convention"],
                    "shifted_qerror": {
                        en: aggregate_seed_dicts(
                            [per_seed_summaries[s]["zero_cardinality"]["shifted_qerror"][en] for s in seeds],
                            keys=("median", "mean", "geo_mean", "p90", "p95", "p99", "max"),
                            ddof=1,
                        )
                        for en in est_keys
                    },
                }
            conf_pub_workloads[w] = w_pub

            gt_methods = collections.Counter(r["ground_truth_method"] for r in wl_records)
            by_join_counts = collections.Counter(int(r["num_joins"]) for r in wl_records)
            conf_wl_meta[w] = {
                "workload_file": wl_rel,
                "predictions_file": pred_rel,
                "rejections_file": rej_rel,
                "n_queries": len(wl_records),
                "n_positive": sum(1 for r in wl_records if r["actual"] >= 1),
                "n_zero": sum(1 for r in wl_records if r["actual"] == 0),
                "n_empty_1k_bitmap": sum(1 for r in wl_records if r["any_empty_bitmap"]),
                "n_exceeds_train_max": sum(1 for r in wl_records if r["exceeds_train_max"]),
                "overlap_prior_workloads": 0,
                "by_joins": {str(k): int(by_join_counts[k]) for k in sorted(by_join_counts)},
                "ground_truth_methods": dict(sorted(gt_methods.items())),
                "direct_timed_out_fallback_count": sum(1 for r in wl_records if r["direct_timed_out"]),
                "rejections_summary": _summarize_rejections(rej_rows),
                "fingerprint": wl_fp,
                "prediction_rows": len(pred_rows),
                "eval_seconds": round(time.time() - t_w, 2),
            }
            print(
                f"[Branch 14] Evaluated {w} (n={len(wl_records)}, empty_1k={conf_wl_meta[w]['n_empty_1k_bitmap']}, "
                f">train_max={conf_wl_meta[w]['n_exceeds_train_max']}, methods={dict(gt_methods)}) in {time.time() - t_w:.1f}s",
                flush=True,
            )

    # 6. Execute ALL pre-registered H1-H6 paired statistical tests
    print("[Branch 14] Running pre-registered paired bootstrap (B=10,000) & permutation (R=10,000) tests for H1-H6...", flush=True)
    pos_recs, pos_preds = exported_data["confirmation_pos"]
    zero_recs, zero_preds = exported_data["confirmation_zero"]

    slice_defs: dict[str, tuple[str, list[int], bool]] = {
        "all_positive": ("confirmation_pos", list(range(len(pos_recs))), False),
        "beyond_train_max": ("confirmation_pos", [i for i, r in enumerate(pos_recs) if int(r["actual"]) > TRAIN_MAX_CARDINALITY], False),
        "empty_1k_bitmap": ("confirmation_pos", [i for i, r in enumerate(pos_recs) if bool(r["any_empty_bitmap"])], False),
        "joins_3": ("confirmation_pos", [i for i, r in enumerate(pos_recs) if int(r["num_joins"]) == 3], False),
        "joins_4": ("confirmation_pos", [i for i, r in enumerate(pos_recs) if int(r["num_joins"]) == 4], False),
        "joins_3_and_4": ("confirmation_pos", [i for i, r in enumerate(pos_recs) if int(r["num_joins"]) in (3, 4)], False),
        "zero_cardinality_shifted": ("confirmation_zero", list(range(len(zero_recs))), True),
    }

    def _qmat(wname: str, idxs: list[int], model_key: str, *, shifted: bool) -> np.ndarray:
        recs_w, p_by_s = exported_data[wname]
        act = np.array([int(recs_w[i]["actual"]) for i in idxs], dtype=np.float64)
        rows = []
        for s in seeds:
            pv = np.maximum(np.array([float(p_by_s[s][model_key][i]) for i in idxs], dtype=np.float64), 1.0)
            if shifted:
                rows.append(pv)
            else:
                rows.append(np.maximum(pv / act, act / pv))
        return np.stack(rows, axis=0)

    hypotheses_out: dict[str, Any] = {}
    global_primary_entries: list[dict[str, Any]] = []

    for hid, hspec in HYPOTHESIS_SPECS.items():
        tests_out: dict[str, Any] = {}
        raw_results_for_family: dict[str, dict[str, Any]] = {}
        for tspec in hspec["tests"]:
            sw, s_idxs, is_sh = slice_defs[tspec["slice"]]
            ma, mb = tspec["model_a"], tspec["model_b"]
            res = paired_bootstrap_comparison(
                _qmat(sw, s_idxs, ma, shifted=is_sh),
                _qmat(sw, s_idxs, mb, shifted=is_sh),
                n_bootstrap=DEFAULT_BOOTSTRAP_RESAMPLES,
                n_permutations=DEFAULT_PERMUTATIONS,
                seed=STAT_SEED,
                include_per_query_geomean=False,
            )
            raw_results_for_family[tspec["name"]] = res
            tests_out[tspec["name"]] = {
                "model_a": ma,
                "model_b": mb,
                "slice": tspec["slice"],
                "n_queries": len(s_idxs),
                "shifted": is_sh,
                "primary_metric": tspec["primary_metric"],
                "is_primary": bool(tspec["is_primary"]),
                "result": res,
            }

        # Apply Holm-Bonferroni & BH within each hypothesis's full test family
        annotate_family_multiple_comparisons(raw_results_for_family)
        for tspec in hspec["tests"]:
            if tspec["is_primary"]:
                pm = tspec["primary_metric"]
                md = tests_out[tspec["name"]]["result"]["metrics"][pm]
                tag = hid if hid != "H3" else ("H3a (empty 1k)" if tspec["slice"] == "empty_1k_bitmap" else "H3b (zero card)")
                global_primary_entries.append({
                    "hypothesis": hid,
                    "test_name": tspec["name"],
                    "short_label": f"{tag}: {tspec['model_a'].split('_')[0]} vs {tspec['model_b'].split('_')[0]} ({pm})",
                    "model_a": tspec["model_a"],
                    "model_b": tspec["model_b"],
                    "slice": tspec["slice"],
                    "n_queries": tests_out[tspec["name"]]["n_queries"],
                    "metric": pm,
                    "model_val": md["model"],
                    "baseline_val": md["baseline"],
                    "ratio": md["ratio"],
                    "ratio_ci_low": md["ratio_ci_low"],
                    "ratio_ci_high": md["ratio_ci_high"],
                    "p_value_two_sided": md["p_value_two_sided"],
                    "cohens_dz": tests_out[tspec["name"]]["result"]["cohens_dz_log_qerror"],
                })

        hypotheses_out[hid] = {
            "question": hspec["question"],
            "primary_test": hspec["primary_test"],
            "primary_metric": hspec["primary_metric"],
            "directional_expectation_for_support": hspec["directional_expectation_for_support"],
            "tests": tests_out,
        }

    # Global Holm-Bonferroni across the 7 pre-registered primary endpoints
    p_global_raw = [float(e["p_value_two_sided"]) for e in global_primary_entries]
    p_global_holm = holm_bonferroni_adjust(p_global_raw)
    for e, ph in zip(global_primary_entries, p_global_holm):
        e["p_holm_global"] = round(float(ph), 6)
        e["significant_global_holm_0_05"] = bool(ph < 0.05)

    # 7. Save confirmation_published_summaries.json.gz & confirmation_metadata.json
    cpub_payload = {
        "format_version": 1,
        "source_branch": "14-confirmation-benchmark",
        "protocol_sha256": protocol_sha,
        "seeds": list(seeds),
        "sample_seed": store.seed,
        "train_max_cardinality": TRAIN_MAX_CARDINALITY,
        "std_ddof": 1,
        "paired_test_config": {
            "n_bootstrap": DEFAULT_BOOTSTRAP_RESAMPLES,
            "n_permutations": DEFAULT_PERMUTATIONS,
            "seed": STAT_SEED,
            "unit_of_observation": "query",
            "target_statistic": "seed_mean_of_metrics",
        },
        "workloads": conf_pub_workloads,
        "hypotheses": hypotheses_out,
        "global_primary_family": global_primary_entries,
    }
    _write_gzip_json(CONF_ARTIFACTS_DIR / "confirmation_published_summaries.json.gz", cpub_payload)

    # Generate comparison figures
    with gzip.open(ARTIFACTS_DIR / "metadata" / "published_summaries.json.gz", "rt", encoding="utf-8") as f:
        b11_pub = json.load(f)
    fig_paths = _generate_confirmation_figures(cpub_payload, b11_pub, CONF_RESULTS_DIR / "figures")

    cmeta_payload = {
        "format_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_file": "confirmation/protocol.json",
        "protocol_sha256": protocol_sha,
        "frozen_verification": freeze_check,
        "git_at_execution": git_metadata(),
        "postgres": {
            "metadata_digest": pg_digest,
            "server_version": pg_meta["server_version"],
        },
        "prior_deduplication": prior_sig_counts,
        "generation_seconds": gen_seconds,
        "total_elapsed_seconds": round(time.time() - t_all, 2),
        "slice_counts": {k: len(v[1]) for k, v in slice_defs.items()},
        "figures": fig_paths,
        "workloads": conf_wl_meta,
    }
    (CONF_ARTIFACTS_DIR / "confirmation_metadata.json").write_bytes(
        (json.dumps(cmeta_payload, indent=2) + "\n").encode("utf-8")
    )

    # Print concise summary of H1-H6 primary outcomes
    print("\n=== BRANCH 14 PRE-REGISTERED PRIMARY HYPOTHESIS RESULTS ===", flush=True)
    for e in global_primary_entries:
        print(
            f"  {e['short_label']:38s} | n={e['n_queries']:4d} | A={e['model_val']:.3f} vs B={e['baseline_val']:.3f} | "
            f"ratio={e['ratio']:.4f} [{e['ratio_ci_low']:.4f}, {e['ratio_ci_high']:.4f}] | "
            f"p={e['p_value_two_sided']:.4f} | p_Holm={e['p_holm_global']:.4f} | d_z={e['cohens_dz']:+.3f}",
            flush=True,
        )
    print(f"\nCompleted Branch 14 confirmation benchmark in {time.time() - t_all:.1f}s.", flush=True)
    return {"metadata": cmeta_payload, "global_primary_family": global_primary_entries}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-protocol", action="store_true", help="Freeze protocol.json before workload generation.")
    ap.add_argument("--run", action="store_true", help="Execute confirmation generation, evaluation, and hypothesis tests.")
    ap.add_argument("--reuse-generated-pos", action="store_true", help="Reuse already-generated confirmation_pos.json.gz on disk.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    add_pg_args(ap)
    args = ap.parse_args(argv)
    if args.write_protocol:
        proto = write_frozen_protocol()
        print(
            f"Wrote frozen pre-registration protocol to {PROTOCOL_PATH} "
            f"({proto['frozen_estimator_count']} estimators, {proto['frozen_checkpoint_count']} checkpoints, "
            f"SHA-256={sha256_file(PROTOCOL_PATH)}).",
            flush=True,
        )
    if args.run:
        run_confirmation_benchmark(
            pg_config_from_args(args),
            seeds=args.seeds,
            reuse_generated_pos=args.reuse_generated_pos,
        )
    if not args.write_protocol and not args.run:
        ap.print_help()


if __name__ == "__main__":
    main()
