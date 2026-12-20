"""Branch 14 confirmation benchmark integrity, deduplication, and offline verification tests."""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from lca.config import ROOT
from lca.db.parser import parse_sql
from lca.research.canonicalize import canonicalize_parsed
from lca.research.workloads import compute_workload_fingerprint

ARTIFACTS = ROOT / "research_artifacts"
CONF_DIR = ARTIFACTS / "confirmation"
VERIFY_SCRIPT = ROOT / "scripts" / "verify_research_results.py"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_confirmation_protocol_matches_execution_metadata() -> None:
    proto_p = CONF_DIR / "protocol.json"
    meta_p = CONF_DIR / "confirmation_metadata.json"
    assert proto_p.exists(), "protocol.json missing"
    assert meta_p.exists(), "confirmation_metadata.json missing"

    proto = json.loads(proto_p.read_text(encoding="utf-8"))
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta["protocol_sha256"] == _sha256(proto_p)
    assert proto["frozen_estimator_count"] == 21
    assert proto["frozen_checkpoint_count"] == 51
    assert meta["frozen_verification"]["verified_checkpoints"] == 51
    assert meta["frozen_verification"]["sample_1k_verified"] is True
    assert meta["frozen_verification"]["nested_100k_verified"] is True
    assert set(proto["hypotheses"].keys()) == {"H1", "H2", "H3", "H4", "H5", "H6"}


def test_confirmation_workload_sizes_stratification_and_fingerprints() -> None:
    meta = json.loads((CONF_DIR / "confirmation_metadata.json").read_text(encoding="utf-8"))

    with gzip.open(CONF_DIR / "confirmation_pos.json.gz", "rt", encoding="utf-8") as f:
        pos = json.load(f)
    with gzip.open(CONF_DIR / "confirmation_zero.json.gz", "rt", encoding="utf-8") as f:
        zero = json.load(f)

    assert len(pos) == 2500
    assert all(int(r["actual"]) >= 1 for r in pos)
    pos_joins = collections.Counter(int(r["num_joins"]) for r in pos)
    assert pos_joins == {0: 500, 1: 500, 2: 500, 3: 500, 4: 500}
    assert compute_workload_fingerprint(pos) == meta["workloads"]["confirmation_pos"]["fingerprint"]

    assert len(zero) == 250
    assert all(int(r["actual"]) == 0 for r in zero)
    zero_joins = collections.Counter(int(r["num_joins"]) for r in zero)
    assert zero_joins == {0: 50, 1: 50, 2: 50, 3: 50, 4: 50}
    assert compute_workload_fingerprint(zero) == meta["workloads"]["confirmation_zero"]["fingerprint"]


def test_confirmation_zero_canonical_overlap_against_all_prior_workloads() -> None:
    with gzip.open(CONF_DIR / "confirmation_pos.json.gz", "rt", encoding="utf-8") as f:
        pos = json.load(f)
    with gzip.open(CONF_DIR / "confirmation_zero.json.gz", "rt", encoding="utf-8") as f:
        zero = json.load(f)

    # Zero train/val overlap recorded per query
    assert all(not r["in_train_or_val"] for r in pos)
    assert all(not r["in_train_or_val"] for r in zero)

    # Canonical uniqueness and zero overlap across all 8 prior exported workloads
    pos_hashes = {r["canonical_hash"] for r in pos}
    zero_hashes = {r["canonical_hash"] for r in zero}
    assert len(pos_hashes) == 2500
    assert len(zero_hashes) == 250
    assert len(pos_hashes & zero_hashes) == 0

    for wl_file in sorted((ARTIFACTS / "workloads").glob("*.json.gz")):
        with gzip.open(wl_file, "rt", encoding="utf-8") as f:
            prior = json.load(f)
        prior_hashes = {r["canonical_hash"] for r in prior}
        assert len(pos_hashes & prior_hashes) == 0, f"Overlap between confirmation_pos and {wl_file.name}"
        assert len(zero_hashes & prior_hashes) == 0, f"Overlap between confirmation_zero and {wl_file.name}"

    # Spot-verify canonicalization consistency on first 50 positive queries
    for r in pos[:50]:
        cq = canonicalize_parsed(parse_sql(r["raw_sql"]))
        assert cq.query_hash == r["canonical_hash"]


def test_confirmation_rejections_and_prediction_coverage() -> None:
    meta = json.loads((CONF_DIR / "confirmation_metadata.json").read_text(encoding="utf-8"))
    for w, expected_n in (("confirmation_pos", 2500), ("confirmation_zero", 250)):
        with gzip.open(CONF_DIR / f"{w}_rejections.json.gz", "rt", encoding="utf-8") as f:
            rejs = json.load(f)
        assert len(rejs) == meta["workloads"][w]["rejections_summary"]["total_rejected"]
        reasons = {r.get("reason", "") for r in rejs}
        # Confirm no PostgreSQL or learned-model estimator filtering occurred
        assert all("postgres" not in rsn.lower() and "pg_est" not in rsn.lower() for rsn in reasons)

        with gzip.open(CONF_DIR / f"{w}_predictions.csv.gz", "rt", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == expected_n * 57


def test_offline_verifier_passes_on_confirmation_metrics() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(VERIFY_SCRIPT),
            "--workloads",
            "job-light",
            "--confirmation",
            "--skip-paired",
            "--skip-inventory",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Offline verifier failed:\n{proc.stdout}\n{proc.stderr}"
    assert "PASSED" in proc.stdout
    assert "confirmation_pos" in proc.stdout
    assert "confirmation_zero" in proc.stdout
