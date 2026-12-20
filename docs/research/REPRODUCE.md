# Reproducing and Independently Auditing Research Results

This guide explains how an external researcher can verify **all numerical results** in this repository directly from GitHub with **no PostgreSQL database, no PyTorch, no GPU, and no trained checkpoints**, as well as how to re-run full live-database training/evaluation if desired.

---

## 1. Quick Offline Verification (GitHub Only — Zero DB / GPU / PyTorch)

### Prerequisites

- Git
- Python `>= 3.11`
- `numpy` (`pip install numpy`)

*(No PostgreSQL, no PyTorch, no CUDA, no checkpoints, and no imports from `lca` are required.)*

### Step-by-Step Commands

```bash
# 1. Clone the repository at the target research branch (e.g. 11-reproducibility or 14-confirmation-benchmark)
git clone --branch 11-reproducibility https://github.com/ArEl3wam/Learned-cardinality-attention.git
cd Learned-cardinality-attention

# 2. Run complete offline verification (all 8 benchmark workloads + paired bootstrap/permutation tests + SHA-256 inventory)
python scripts/verify_research_results.py --all
```

### Expected Behavior

- Verifies SHA-256 checksums and byte sizes of every file listed in `research_artifacts/artifact_inventory.json`.
- Recomputes every workload's cryptographic SHA-256 fingerprint directly from `research_artifacts/workloads/*.json.gz` and confirms exact match against frozen manifests.
- Checks for duplicate query IDs, missing predictions, incorrect `actual` labels, and inconsistent model/seed coverage across all 21 estimators (`E0`–`E12c`).
- Independently recomputes all aggregate metrics (`median`, `geo_mean`, `mean`, `p90`, `p95`, `p99`, `max`, `under_rate`, `over_rate`), all stratifications (join count, predicate count, cardinality range, empty vs. non-empty 1k bitmap, within vs. beyond `train_max = 460,456,073`, and zero-cardinality shifted Q-error), unbiased multi-seed aggregation (`ddof=1`), and query-clustered paired bootstrap CIs ($B=10{,}000$) + paired sign-flip permutation $p$-values ($R=10{,}000$).
- Exits **`0`** on full verification (`Status: PASSED`, `0` integrity errors, `0` numerical discrepancies) and exits **nonzero (`1`)** on any discrepancy exceeding documented tolerances (`1e-3` absolute / `1e-4` relative for metrics; `5e-3` ratio / `2e-3` p-value / `2e-2` CI for resampled comparisons).

### Fast Verification Options

```bash
# Fast integrity + all 87,192 aggregate/stratified metric checks (~3 seconds, skipping bootstrap/permutation resamples)
python scripts/verify_research_results.py --all --skip-paired

# Verify specific workloads only (including paired tests)
python scripts/verify_research_results.py --workloads independent_test independent_test_zero

# Save fresh machine-readable JSON and human-readable Markdown reports to a custom path
python scripts/verify_research_results.py --all --out-json /tmp/verify.json --out-md /tmp/verify.md
```

---

## 2. Inspecting Raw Artifacts Directly

All compact artifacts live in `research_artifacts/`:

- **Exact queries (`research_artifacts/workloads/<workload>.json.gz`):**
  ```python
  import gzip, json
  with gzip.open("research_artifacts/workloads/independent_test.json.gz", "rt") as f:
      queries = json.load(f)
  print(len(queries), queries[0].keys())
  ```
- **Raw predictions (`research_artifacts/predictions/<workload>.csv.gz`):**
  Columns: `workload,query_id,model_id,train_seed,sample_seed,actual,predicted`
  ```python
  import csv, gzip
  with gzip.open("research_artifacts/predictions/independent_test.csv.gz", "rt") as f:
      rows = list(csv.DictReader(f))
  print(len(rows), rows[0])
  ```
- **Model configs & checkpoint SHA-256s:** `research_artifacts/metadata/models_metadata.json`
- **Environment, PG settings, hardware, Git commits:** `research_artifacts/metadata/environment_metadata.json`

---

## 3. Full Live-Database Reproduction (Optional, Requires IMDb PostgreSQL 16 + PyTorch)

If you have the IMDb dataset loaded in PostgreSQL 16 (see `docs/DATABASE_INTEGRATION.md`):

```bash
# Install full environment with uv
uv sync

# Verify live IMDb database & run full automated test suite
uv run pytest tests/ -v

# Re-run Branch 10 evaluation corrections (Q59, paired tests, PG v2 cache, runtime benchmark)
uv run python -m lca.research.branch10_corrections

# Re-export Branch 11 reproducibility artifacts from frozen checkpoints
uv run python -m lca.research.branch11_export

# Verify exported artifacts completely offline
uv run python scripts/verify_research_results.py --all
```
