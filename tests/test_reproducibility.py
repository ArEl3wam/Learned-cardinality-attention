"""Tests for Branch 11 offline reproducibility artifacts and independent verification script."""
from __future__ import annotations

import csv
import gzip
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from lca.config import ROOT

VERIFY_SCRIPT = ROOT / "scripts" / "verify_research_results.py"
ARTIFACTS_DIR = ROOT / "research_artifacts"


def _write_gz_json(path: Path, payload) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f)


def _write_gz_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _copy_mini_artifacts(tmp_path: Path, workload: str = "job-light") -> Path:
    """Create a minimal copy of `research_artifacts` containing one workload for tamper tests."""
    dest = tmp_path / "research_artifacts"
    (dest / "metadata").mkdir(parents=True)
    (dest / "workloads").mkdir(parents=True)
    (dest / "predictions").mkdir(parents=True)

    for mf in ("models_metadata.json", "workloads_metadata.json", "published_summaries.json.gz"):
        shutil.copy2(ARTIFACTS_DIR / "metadata" / mf, dest / "metadata" / mf)
    shutil.copy2(ARTIFACTS_DIR / "workloads" / f"{workload}.json.gz", dest / "workloads" / f"{workload}.json.gz")
    shutil.copy2(ARTIFACTS_DIR / "predictions" / f"{workload}.csv.gz", dest / "predictions" / f"{workload}.csv.gz")
    return dest


def test_verify_script_has_zero_lca_or_heavy_imports():
    """Confirm scripts/verify_research_results.py depends ONLY on stdlib + numpy."""
    src = VERIFY_SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("import torch", "from torch", "import psycopg", "from psycopg", "from lca", "import lca"):
        assert forbidden not in src, f"Forbidden dependency found in verifier: {forbidden}"


def test_verify_script_passes_on_real_job_light_and_zero_workloads():
    res = subprocess.run(
        [
            sys.executable,
            str(VERIFY_SCRIPT),
            "--workloads", "job-light", "independent_test_zero",
            "--skip-inventory",
            "--skip-paired",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Verifier failed:\n{res.stdout}\n{res.stderr}"
    assert "Status:** `PASSED`" in res.stdout


def test_verify_script_detects_missing_predictions(tmp_path: Path):
    dest = _copy_mini_artifacts(tmp_path, "job-light")
    p_csv = dest / "predictions" / "job-light.csv.gz"
    with gzip.open(p_csv, "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    # Drop one prediction row
    _write_gz_csv(p_csv, rows[0], rows[1:-1])

    res = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--artifacts-dir", str(dest), "--workloads", "job-light", "--skip-inventory", "--skip-paired"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "missing" in res.stdout.lower()


def test_verify_script_detects_duplicate_query_id(tmp_path: Path):
    dest = _copy_mini_artifacts(tmp_path, "job-light")
    p_csv = dest / "predictions" / "job-light.csv.gz"
    with gzip.open(p_csv, "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    # Duplicate first data row
    _write_gz_csv(p_csv, rows[0], [rows[1]] + rows[1:])

    res = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--artifacts-dir", str(dest), "--workloads", "job-light", "--skip-inventory", "--skip-paired"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "duplicate" in res.stdout.lower()


def test_verify_script_detects_corrupted_label_and_fingerprint(tmp_path: Path):
    dest = _copy_mini_artifacts(tmp_path, "job-light")
    wl_p = dest / "workloads" / "job-light.json.gz"
    with gzip.open(wl_p, "rt", encoding="utf-8") as f:
        recs = json.load(f)
    recs[0]["actual"] = int(recs[0]["actual"]) + 999
    _write_gz_json(wl_p, recs)

    res = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--artifacts-dir", str(dest), "--workloads", "job-light", "--skip-inventory", "--skip-paired"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "fingerprint mismatch" in res.stdout.lower()
    assert "mismatched actual" in res.stdout.lower()


def test_verify_script_detects_published_metric_discrepancy(tmp_path: Path):
    dest = _copy_mini_artifacts(tmp_path, "job-light")
    pub_p = dest / "metadata" / "published_summaries.json.gz"
    with gzip.open(pub_p, "rt", encoding="utf-8") as f:
        pub = json.load(f)
    pub["workloads"]["job-light"]["leakage_filtered"]["overall"]["E12b_comb_mscn"]["p95"]["mean"] += 5.0
    _write_gz_json(pub_p, pub)

    res = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--artifacts-dir", str(dest), "--workloads", "job-light", "--skip-inventory", "--skip-paired"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "Discrepancies" in res.stdout or "discrepancy" in res.stdout.lower()
