"""Shared research infrastructure for controlled learned cardinality estimation."""
from __future__ import annotations

from pathlib import Path

from lca.config import ROOT
from lca.db import DB_ARTIFACTS_DIR

RESEARCH_WORKLOADS_DIR: Path = DB_ARTIFACTS_DIR / "research_workloads"
RESEARCH_MODELS_DIR: Path = DB_ARTIFACTS_DIR / "research_models"
RESEARCH_RUNS_DIR: Path = DB_ARTIFACTS_DIR / "research_runs"
ADAPTIVE_SAMPLES_DIR: Path = DB_ARTIFACTS_DIR / "adaptive_samples"

DOCS_RESEARCH_DIR: Path = ROOT / "docs" / "research"
MANIFESTS_DIR: Path = DOCS_RESEARCH_DIR / "manifests"
RESEARCH_RESULTS_DIR: Path = DOCS_RESEARCH_DIR / "results"

# Maximum true cardinality in data/train.csv (used to split within vs beyond train range).
TRAIN_MAX_CARDINALITY: int = 460_456_073
TRAIN_SPLIT_SIZE: int = 90_000
VAL_SPLIT_START: int = 90_000

__all__ = [
    "ADAPTIVE_SAMPLES_DIR",
    "DOCS_RESEARCH_DIR",
    "MANIFESTS_DIR",
    "RESEARCH_MODELS_DIR",
    "RESEARCH_RESULTS_DIR",
    "RESEARCH_RUNS_DIR",
    "RESEARCH_WORKLOADS_DIR",
    "TRAIN_MAX_CARDINALITY",
    "TRAIN_SPLIT_SIZE",
    "VAL_SPLIT_START",
]
