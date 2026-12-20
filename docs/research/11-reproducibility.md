# Branch 11 — Offline Reproducibility Package and Independent Verification

> [!NOTE]
> **Historical Branch 11 Record — Extended on Branches 14 & 15:** Preserved intact below. On Branch `11`, `research_artifacts/` contained `25` files (`5.328 MB`) covering the 8 historical workloads (`89,352` offline checks) and `51` unique `.pt` checkpoint SHA-256 hashes (plus `3` `E5` references to `E3` = `54` neural/hybrid series). Branches `14-confirmation-benchmark` and `15-final-stabilization` extend `research_artifacts/` to `34` files (`7.284 MB`, `95,514` offline checks including `confirmation_pos`, `confirmation_zero`, and `H1`–`H6`). Use [`REPRODUCE.md`](REPRODUCE.md) on `15-final-stabilization` (or `14-confirmation-benchmark`) to verify the complete corpus.

**Branch:** `11-reproducibility`  
**Parent branch:** `10-evaluation-corrections` (`ef57f78`)  
**Objective:** Package all exact evaluated workloads, full-precision raw predictions for all 21 estimators across all seeds, complete experiment/checkpoint/environment metadata, test execution evidence, and a standalone zero-dependency offline verification script into GitHub (`research_artifacts/`, `5.33 MB` total across `25` tracked files) so any external researcher can independently audit every numerical result using only a fresh Git clone — without PostgreSQL, PyTorch, GPU hardware, or trained `.pt` checkpoints.

---

## 1. Reproducibility Architecture

Prior branches excluded generated workloads (`db_artifacts/research_workloads/`), checkpoints (`db_artifacts/research_models/`), and per-query prediction logs (`db_artifacts/research_runs/`, `*.jsonl`) via `.gitignore` to keep the repository lightweight. While that protected Git from large binary `.pt` files and the IMDb database, it prevented an independent reviewer on GitHub from recomputing summary metrics or statistical tests from raw per-query predictions.

Branch 11 solves this cleanly via a dedicated, compact, version-controlled directory `research_artifacts/` (**`5.328 MB`** total, gzip-compressed deterministic JSON/CSV with `.gitattributes` binary byte-preservation across OSes) alongside a completely independent verifier `scripts/verify_research_results.py`:

```text
research_artifacts/
├── artifact_inventory.json                  # File sizes + SHA-256 checksums for all 25 artifacts
├── workloads/                               # Exact evaluated queries for all 8 workloads (.json.gz)
│   ├── synthetic.json.gz                    (5,000 queries)
│   ├── scale.json.gz                        (500 queries)
│   ├── job-light.json.gz                    (70 queries)
│   ├── legacy_unseen.json.gz                (162 queries: 150 pos + 12 zero)
│   ├── independent_dev.json.gz              (250 queries; frozen fp 928990cb...)
│   ├── independent_dev_zero.json.gz         (25 queries; frozen fp cc28f2f5...)
│   ├── independent_test.json.gz             (1,000 queries; frozen fp d759a469...)
│   └── independent_test_zero.json.gz        (50 queries; frozen fp 24629deb...)
├── predictions/                             # Raw full-precision predictions for all 21 estimators (.csv.gz)
│   ├── synthetic.csv.gz                     (285,000 rows)
│   ├── scale.csv.gz                         (28,500 rows)
│   ├── job-light.csv.gz                     (3,990 rows)
│   ├── legacy_unseen.csv.gz                 (9,234 rows — 21 estimators from frozen checkpoints)
│   ├── legacy_unseen_branch01_baselines.csv.gz (486 rows — original Branch 01 3-baseline logs)
│   ├── independent_dev.csv.gz               (14,250 rows)
│   ├── independent_dev_zero.csv.gz          (1,425 rows)
│   ├── independent_test.csv.gz              (57,000 rows)
│   └── independent_test_zero.csv.gz         (2,850 rows)
├── metadata/
│   ├── models_metadata.json                 # Configs, params, epochs, train times, all 54 checkpoint SHA-256s
│   ├── workloads_metadata.json              # Frozen SHA-256 fingerprints, overlap stats, provenance
│   ├── environment_metadata.json            # Python/dependency versions, PG config, hardware, Git commits
│   └── published_summaries.json.gz          # Canonical aggregate + paired tables cross-checked by verifier
└── evidence/
    ├── test_execution_summary.json          # Complete pytest summary (102 passed, 0 failed, 0 skipped)
    ├── test_execution.log                   # Full verbose pytest output
    ├── verification_report.json             # Machine-readable offline verification report
    └── verification_summary.md              # Human-readable offline verification summary
```

---

## 2. Provenance & Numerical Precision Guarantees

1. **Zero workload regeneration:** All four original frozen workloads (`independent_dev`, `independent_dev_zero`, `independent_test`, `independent_test_zero`) are exported verbatim from disk and verified bit-for-bit against the Branch 01 cryptographic SHA-256 fingerprints in `docs/research/manifests/workloads_manifest.json`.
2. **Full-precision prediction export & cross-check against Branch 09:** Every prediction in `research_artifacts/predictions/*.csv.gz` is stored at 12-significant-digit floating-point precision (`%.12g`) directly from the frozen Branches 02–08 checkpoints, analytical fanout estimators, and metadata-validated PostgreSQL v2 cache. Cross-checking all 7 Branch 09 workloads (`6,895` queries × `57` model-seed series) against `db_artifacts/research_runs/09-final-evaluation/seed{1,2,3}/*.jsonl` yields **`0` mismatches** (`max_abs_diff = 5e-5`, exact half-ULP of Branch 09's 4-decimal JSONL rounding).
3. **`legacy_unseen` provenance:** Branch 09 did not evaluate the 21 estimators on `legacy_unseen` (162 queries: 150 positive + 12 zero). On Branch 11, we evaluated all 21 frozen estimators across seeds `1, 2, 3` on `legacy_unseen` (stored in `predictions/legacy_unseen.csv.gz`) AND preserved Branch 01's original 3-baseline logs (`postgres`, `mscn_s1`, `attn_s1`) in `predictions/legacy_unseen_branch01_baselines.csv.gz`.
4. **Rounding sensitivity note caught during verification:** During Branch 11 development, comparing full-precision recomputation against Branch 10's paired permutation p-values (computed from Branch 09's 4-decimal rounded `qerrors`) caught a `0.0051` shift on `synthetic` `E12` vs `E12b` `median` (`0.1687` from 4-decimal JSONL vs `0.1636` from exact float64 predictions) due to discrete integer-ratio ties near the median (`1.033`). Computing `published_summaries.json.gz` directly from the exact exported full-precision predictions eliminates rounding drift across all `89,352` verification checks (`0` discrepancies).

---

## 3. Independent Offline Verification Results

Running `python scripts/verify_research_results.py --all` (using ONLY Python `3.12.11` stdlib + NumPy `2.5.5`, zero `lca`, PyTorch, or PostgreSQL imports) produces:

- **Status:** **`PASSED`** (exit code `0`)
- **Total aggregate & stratified metric checks:** **`87,192`** across all 8 workloads (original + leakage-filtered; overall, by joins, by predicates, by actual range, by 1k bitmap emptiness, within vs. beyond `460,456,073`, and zero-cardinality shifted Q-error; seed mean + unbiased sample `ddof=1` std)
- **Total paired statistical checks ($B=10{,}000$ bootstrap + $R=10{,}000$ permutation):** **`2,160`** across all 5 positive workloads, 5 `independent_test` strata, and `independent_test_zero`
- **Integrity errors:** **`0`** (all 8 workload SHA-256 fingerprints verified, 0 missing predictions, 0 duplicate query IDs, 0 label mismatches, 100% estimator/seed coverage)
- **Numerical discrepancies exceeding tolerance:** **`0`**

Tamper-detection tests in `tests/test_reproducibility.py` verify that `scripts/verify_research_results.py` exits nonzero and flags missing predictions, duplicate query IDs, corrupted `actual` labels, workload fingerprint mismatches, and metric tampering.

---

## 4. Test Suite & Fresh-Checkout Verification

- **Complete repository test suite (`pytest tests/ -v`):** **`102 passed, 0 failed, 0 skipped`** (`33.22 s`), archived in `research_artifacts/evidence/test_execution.log` and `test_execution_summary.json`.
- **Fresh Git checkout test:** After committing and pushing `11-reproducibility`, a clean temporary clone containing **only tracked GitHub files** (no `db_artifacts/`, no `.pt` checkpoints, no PostgreSQL connection) executes `python scripts/verify_research_results.py --all` and exits `0` with all `25` artifact SHA-256 checksums and all `89,352` numerical checks passing.

See [REPRODUCE.md](REPRODUCE.md) for step-by-step reviewer instructions and [ARTIFACT_INDEX.md](ARTIFACT_INDEX.md) for the complete file-by-file inventory with sizes and SHA-256 checksums.
