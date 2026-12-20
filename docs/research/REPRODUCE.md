# Reproducing and Independently Auditing Research Results

This guide explains how an external researcher can verify **all numerical results** (all 8 historical workloads plus the Branch `14` fresh confirmation suite) directly from GitHub with **no PostgreSQL database, no PyTorch, no GPU, and no trained checkpoints**, as well as how to re-run live-database evaluation if desired.

---

## 1. Quick Offline Verification (GitHub Only — Zero DB / GPU / PyTorch)

### Prerequisites

- Git
- Python `>= 3.11`
- `numpy` (`pip install numpy`)

*(No PostgreSQL, no PyTorch, no CUDA, no `.pt` checkpoints, and no imports from `lca` are required.)*

### Step-by-Step Commands

To verify the complete frozen corpus — all **8 historical workloads** (`synthetic`, `scale`, `job-light`, `legacy_unseen`, `independent_dev`, `independent_dev_zero`, `independent_test`, `independent_test_zero`) **plus** the **2 fresh confirmation workloads** (`confirmation_pos`, `confirmation_zero`) and pre-registered hypotheses **`H1`–`H6`** — clone either **`15-final-stabilization`** (final documentation-stabilized branch) or **`14-confirmation-benchmark`** (identical frozen raw artifacts):

```bash
# 1. Clone the final stabilization branch (or 14-confirmation-benchmark)
git clone --branch 15-final-stabilization https://github.com/ArEl3wam/Learned-cardinality-attention.git
cd Learned-cardinality-attention

# 2. Run complete offline verification (all 10 workloads + paired tests + H1-H6 + 34-file SHA-256 inventory)
python scripts/verify_research_results.py --all
```

*(Note: Cloning `11-reproducibility` verifies only the 8 historical workloads — `87,192` metric checks + `2,160` paired checks = `89,352` checks — because the confirmation benchmark was added on `14-confirmation-benchmark`.)*

### Expected Behavior

- Verifies SHA-256 checksums and byte sizes of all **`34`** files listed in `research_artifacts/artifact_inventory.json`.
- Recomputes every workload's cryptographic SHA-256 fingerprint directly from `research_artifacts/workloads/*.json.gz` and `research_artifacts/confirmation/confirmation_*.json.gz` and confirms exact match against frozen manifests.
- Checks for duplicate query IDs, missing predictions, incorrect `actual` labels, and inconsistent model/seed coverage across all 21 estimators (`E0`–`E12c`, `57` model-seed series per query = `559,000` rows across the 10 workloads plus `486` Branch `01` legacy baseline rows).
- Independently recomputes all aggregate metrics (`median`, `geo_mean`, `mean`, `p90`, `p95`, `p99`, `max`, `under_rate`, `over_rate`), all stratifications (join count, predicate count, cardinality range, empty vs. non-empty 1k bitmap, within vs. beyond `train_max = 460,456,073`, and zero-cardinality shifted Q-error), unbiased multi-seed aggregation (`ddof=1`), and query-clustered paired bootstrap CIs (`B = 10,000`, seed `42`) + two-sided paired sign-flip permutation p-values (`R = 10,000`, Phipson–Smyth floor `0.0001`).
- Expected counts on `15-final-stabilization` / `14-confirmation-benchmark`:
  - Inventory files checksum-verified: **`34`**
  - Independent aggregate/stratified metric checks: **`92,778`** (`87,192` historical + `5,586` confirmation)
  - Independent paired bootstrap/permutation checks: **`2,736`** (`2,160` historical + `576` confirmation `H1`–`H6`)
  - Total independent checks: **`95,514`** (`Status: PASSED`, `0` integrity errors, `0` discrepancies, exit code `0`).
- Exits **nonzero (`1`)** on any integrity error or discrepancy exceeding documented tolerances (`1e-3` absolute / `1e-4` relative for metrics; `5e-3` ratio / `2e-3` p-value / `2e-2` CI for resampled comparisons).

### Fast Verification Options

```bash
# Fast integrity + SHA-256 inventory + all 92,778 aggregate/stratified metric checks (~4 seconds, skipping resamples)
python scripts/verify_research_results.py --all --skip-paired

# Verify the Branch 14 confirmation suite (confirmation_pos, confirmation_zero, H1-H6) plus job-light
python scripts/verify_research_results.py --workloads job-light --confirmation

# Verify specific historical workloads only (including paired tests)
python scripts/verify_research_results.py --workloads independent_test independent_test_zero

# Save fresh machine-readable JSON and human-readable Markdown reports to a custom path
python scripts/verify_research_results.py --all --out-json /tmp/verify.json --out-md /tmp/verify.md
```

---

## 2. Inspecting Raw Artifacts Directly

All compact version-controlled artifacts live under `research_artifacts/` (`34` files, `7.284 MB` total; `.gitattributes` enforces exact binary byte preservation across Windows, macOS, and Linux):

- **Historical workloads (`research_artifacts/workloads/<workload>.json.gz`) & predictions (`research_artifacts/predictions/<workload>.csv.gz`):**
  ```python
  import csv, gzip, json
  with gzip.open("research_artifacts/workloads/independent_test.json.gz", "rt") as f:
      queries = json.load(f)
  with gzip.open("research_artifacts/predictions/independent_test.csv.gz", "rt") as f:
      preds = list(csv.DictReader(f))
  print(len(queries), len(preds), preds[0])
  ```
- **Fresh confirmation workloads, rejection logs, and raw predictions (`research_artifacts/confirmation/`):**
  ```python
  import csv, gzip, json
  with gzip.open("research_artifacts/confirmation/confirmation_pos.json.gz", "rt") as f:
      conf_queries = json.load(f)
  with gzip.open("research_artifacts/confirmation/confirmation_pos_rejections.json.gz", "rt") as f:
      conf_rejections = json.load(f)
  with gzip.open("research_artifacts/confirmation/confirmation_pos_predictions.csv.gz", "rt") as f:
      conf_preds = list(csv.DictReader(f))
  print(len(conf_queries), len(conf_rejections), len(conf_preds))
  ```
- **Frozen protocol, model configs, and checkpoint SHA-256 checksums:**
  - `research_artifacts/confirmation/protocol.json` (SHA-256 `ffad4a12147d27e12a0fb00cd268407362750a0fa1b2d0fc976052d56af193a3`, frozen in commit `786c31e`)
  - `research_artifacts/metadata/models_metadata.json` (all 21 model configs and all 51 unique `.pt` SHA-256 checksums)
  - `research_artifacts/metadata/environment_metadata.json` (Python/dependency versions, PostgreSQL 16.8 settings, hardware, Git commits)

---

## 3. Automated Test Suite & Full Live-Database Reproduction (Optional)

If you install the full development environment (see `docs/DATABASE_INTEGRATION.md` for loading IMDb into PostgreSQL 16):

```bash
# Install dependencies with uv
uv sync

# Run the complete automated test suite (107 tests: canonicalization, models, corrections, tamper detection, confirmation integrity)
uv run pytest tests/ -v

# Optional live-DB re-execution (requires local IMDb PostgreSQL 16.8 + local frozen checkpoints):
uv run python -m lca.research.branch10_corrections
uv run python -m lca.research.branch11_export
uv run python -m lca.research.branch14_confirmation --run

# Verify exported artifacts completely offline
python scripts/verify_research_results.py --all
```
