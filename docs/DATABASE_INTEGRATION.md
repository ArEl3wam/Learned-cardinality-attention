# Real PostgreSQL Integration for Learned Cardinality Estimation

This document describes the end-to-end PostgreSQL integration built under `lca/db/`, connecting real SQL queries on a live IMDb relational database to both **MSCN** and **AttentionMSCN** and comparing them directly against **PostgreSQL's native query optimizer** and **actual `COUNT(*)` execution**.

All existing datasets (`data/`), workloads (`workloads/`), experiments (`results/`), figures (`figures/`), and model architectures (`lca/models/`) are preserved completely untouched. All new database artifacts, materialized samples, regenerated bitmaps, retrained checkpoints, benchmark tables, and comparison plots live under `db_artifacts/` (and git-ignored `db_local/` for raw IMDb data / local DB files).

---

## 1. Architecture

```text
Raw SQL (`SELECT COUNT(*) ...`)
   │
   ├──► lca/db/parser.py      (SQLGlot AST parser, alias & join normalization, validation)
   │       │
   │       ├──► AST `SELECT *`   ──► PostgreSQL `EXPLAIN (FORMAT JSON, SUMMARY true)` ──► PG Estimate
   │       ├──► AST `COUNT(*)`   ──► PostgreSQL Read-Only Execution (`--execute`)     ──► Actual Cardinality
   │       │
   │       ▼
   ├──► lca/db/bitmaps.py     (Evaluate local predicates on in-memory 1,000-row samples with SQL NULL logic)
   │       ▲
   │       └── lca/db/samples.py  (Deterministic 1,000-row uniform samples + SHA-256 fingerprint)
   │       │
   │       ▼
   ├──► lca/data.py           (Reused `_encode` & `_pad`: 1006-dim samples, 13-dim predicates, 6-dim joins)
   │       │
   │       ▼
   └──► lca/db/predict.py     (Loads fingerprint-verified `mscn-stable` & `attn-stable` checkpoints)
                               ──► MSCN Estimate, AttentionMSCN Estimate, Q-error, Stage Timings
```

### Module Layout

| File | Responsibility |
|---|---|
| `docker-compose.yml`, `db/init/01_roles.sql` | PostgreSQL 16 Docker Compose service + read-only `imdb_ro` role initialization |
| `lca/db/__init__.py` | Shared IMDb schema metadata, canonical aliases/joins, `PGConfig`, read-only connection helper |
| `lca/db/setup.py` | Phase 1: download/extract `imdb.tgz`, create schema, `COPY` import, indexes, `ANALYZE`, validation, optional local portable PG helper |
| `lca/db/samples.py` | Phase 2: uniform 1,000-row sampling, deterministic `sample_id` `0..999`, `.npz`/`.csv`/manifest + SHA-256 fingerprint, PG `lca_samples` materialization |
| `lca/db/parser.py` | Phase 3: SQLGlot AST parser, alias/join normalization, strict unsupported-SQL rejection, AST rewrite for `EXPLAIN` |
| `lca/db/bitmaps.py` | Phase 4: dynamic bitmap generation (SQL NULL semantics), Kipf binary `.bitmaps` I/O, `lca/data.py` tensor encoding |
| `lca/db/dataset.py` | Phase 5: vectorized bitmap regeneration for `train` + workloads, retraining `mscn-stable` & `attn-stable`, fingerprint-stamped checkpoints |
| `lca/db/predict.py` | Phase 6: inference CLI (`--sql`, `--sql-file`, `--models`, `--execute`, `--inspect`, `--no-pg`, `--json`) |
| `lca/db/benchmark.py` | Phase 7: comparative evaluation (PostgreSQL vs MSCN vs AttentionMSCN) on `synthetic`, `scale`, `job-light`, and unseen SQL + plots |
| `tests/test_db_integration.py` | 37 unit and live-PostgreSQL integration tests |

---

## 2. Database Setup & Validation

### PostgreSQL via Docker Compose (Primary Workflow)

Start PostgreSQL 16 with Docker Compose:

```bash
docker compose up -d
```

This provisions PostgreSQL 16 on `127.0.0.1:5432`, creates database `imdb` (admin user `imdb` / password `imdb`), initializes the read-only role `imdb_ro` (`default_transaction_read_only = on`, `SELECT`-only grants), and tunes `shared_buffers`, `work_mem`, and `maintenance_work_mem` for IMDb workloads.

> **Environment note (portable PostgreSQL fallback):** On hosts where Docker/WSL is not installed (such as the Windows development machine used to run the experiments in this repository), `lca/db/setup.py` also provides an optional self-contained helper (`uv run python -m lca.db.setup local-pg install|start|serve|stop`) that downloads the official EnterpriseDB PostgreSQL 16 Windows binaries into git-ignored `db_local/pgsql/` with the exact same port, credentials, schema, and `imdb_ro` role.

### Reproducible IMDb Setup

Only the six Join Order Benchmark (JOB) tables used by MSCN are loaded: `title`, `movie_companies`, `cast_info`, `movie_info`, `movie_info_idx`, and `movie_keyword`.

```bash
uv run python -m lca.db.setup all
```

Or step-by-step:

1. **Download & extract:** `uv run python -m lca.db.setup download` fetches `https://bonsai.cedardb.com/job/imdb.tgz` (1.17 GiB) into `db_local/imdb/` and extracts only the 6 required CSV files (2.62 GiB total).
2. **Schema & roles:** `uv run python -m lca.db.setup schema` creates the 6 tables with the official JOB `schematext.sql` column definitions and configures `imdb_ro`.
3. **Bulk import:** `uv run python -m lca.db.setup import` stream-loads all 6 CSVs via PostgreSQL `COPY ... FROM STDIN WITH (FORMAT csv, DELIMITER ',', NULL '', QUOTE '"', ESCAPE '\')` (62,121,470 total rows loaded in ~40s).
4. **Indexes:** `uv run python -m lca.db.setup indexes` adds primary keys on `id` for all 6 tables, B-tree join indexes on `movie_id`, and B-tree indexes on all 9 predicate columns (20 indexes in ~82s).
5. **Statistics:** `uv run python -m lca.db.setup analyze` runs `ANALYZE` on all 6 tables (~6s).
6. **Validation:** `uv run python -m lca.db.setup verify` validates table/column statistics against `data/column_min_max_vals.csv`, runs all 70 `workloads/job-light.sql` queries, and spot-checks 30 random `data/train.csv` queries.

### Dataset Validation Findings

Executed against live **PostgreSQL 16.8** (`db_artifacts/validation/db_validation.json`):

| Table | Loaded Rows | Expected (`column_min_max_vals.csv`) | Match |
|---|---:|---:|:---:|
| `title` | 2,528,312 | 2,528,312 | Exact |
| `movie_companies` | 2,609,129 | 2,609,129 | Exact |
| `cast_info` | 36,244,344 | 36,244,344 | Exact |
| `movie_info` | 14,835,720 | 14,835,720 | Exact |
| `movie_info_idx` | 1,380,035 | 1,380,035 | Exact |
| `movie_keyword` | 4,523,930 | 4,523,930 | Exact |

- **Column statistics:** All **19 / 19** columns match `data/column_min_max_vals.csv` on `min`, `max`, and `cardinality`.
- **Single minor metadata discrepancy investigated:** `t.production_year` reports `num_unique_values = 133` in `data/column_min_max_vals.csv`, while SQL `COUNT(DISTINCT production_year)` returns `132` because `title.production_year` contains **72,094 `NULL` rows** (the original CSV counted `NULL` as 1 additional distinct value: `132 + 1 = 133`). All other 18 columns have 0 `NULL`s and exact `num_unique_values` parity.
- **JOB-light ground truth:** **70 / 70 exact matches** against `workloads/job-light.csv` (Query #1 returns **`715`**, matching expected `715`). Note that 65/70 queries completed via direct `SELECT COUNT(*)` under the 15s statement timeout, while the 5 largest 3–4 join star queries (493M to 9.54B joined tuples) were validated to the exact single integer via an algebraically identical per-table `GROUP BY movie_id` star-count SQL query on PostgreSQL.
- **Training label spot-check:** **30 / 30 exact matches** on a random sample of `data/train.csv` queries.
- **Conclusion:** Our PostgreSQL IMDb database is bit-for-bit consistent with Kipf et al.'s IMDb snapshot, confirming that existing ground-truth cardinalities in `data/train.csv` and `workloads/*.csv` can be safely reused without re-executing all 100,000 training queries.

---

## 3. Sampling Strategy

Following Sections 3.4 and 3.5 of Kipf et al. (CIDR 2019), `lca/db/samples.py` materializes one fixed uniform sample of **1,000 rows without replacement** for each of the 6 base tables:

- **Deterministic uniform sampling:** Given a global `--seed` (default `42`), a per-table 64-bit seed is derived via `SHA-256(f"{seed}:{table}")`. Because all six IMDb primary keys `id` are contiguous `1..N`, we sample 1,000 distinct IDs via `numpy.random.Generator.choice(N, 1000, replace=False) + 1` and fetch those exact rows by primary key in milliseconds (with exact uniform rejection-sampling fallback for tables with ID gaps). Rows are ordered by `id` and assigned deterministic `sample_id` values `0..999`.
- **Persistence:** Saved under `db_artifacts/samples/seed42/` as:
  - `samples.npz`: typed `int64` value arrays and `bool` `is_null` masks for all 19 tracked numeric columns (loads into RAM in < 3 ms).
  - `<table>.csv`: human-readable CSVs for inspection.
  - `manifest.json`: table metadata, NULL counts (20 NULLs in sampled `title.production_year`), per-table SHA-256 hashes, and an overall deterministic **`fingerprint`** (`21221a1d017099d2fe8b800c86f1449f61b860ebc31d3ce045af484fe423b668` for `seed=42`).
- **PostgreSQL sample tables:** Passing `--materialize-pg` also loads the exact same 1,000-row samples into `lca_samples.sample_<table>` in PostgreSQL so automated tests can verify in-memory NumPy bitmaps bit-for-bit against SQL queries on the sample tables.
- **Fingerprint safety:** Every retrained checkpoint embeds `sample_fingerprint`. `load_checkpoint_model()` strictly refuses to run inference (`SampleFingerprintMismatchError`) if a checkpoint and sample store have different fingerprints.

---

## 4. SQL Parsing

`lca/db/parser.py` parses raw SQL with **SQLGlot** (`sqlglot.parse(sql, read="postgres")`) — no regex SQL parsing is used.

- **Supported subset:**
  - `SELECT COUNT(*)` over 1 to 6 of the IMDb tables.
  - Explicit `INNER JOIN` / `JOIN ... ON`, implicit comma-separated `FROM a, b WHERE ...`, or mixed joins.
  - Optional custom table aliases (e.g., `FROM title AS movies`) or unaliased table names, normalized to the training vocabulary (`title t`, `movie_companies mc`, `cast_info ci`, `movie_info mi`, `movie_info_idx mi_idx`, `movie_keyword mk`).
  - Join equality predicates normalized in direction (e.g., `mc.movie_id = t.id` → `t.id=mc.movie_id`).
  - Numerical filter predicates using `=`, `<`, `>` (including flipped literal order like `2000 < t.production_year` → `t.production_year > 2000` and negative/float literals) combined with arbitrarily nested `AND`.
  - Queries with zero joins and/or zero filter predicates.
- **Strict rejection (`UnsupportedSQLError`):** Clearly rejects non-`SELECT` statements, multi-statement input, `SELECT *` / `COUNT(col)` / `COUNT(DISTINCT ...)`, `OR`, `NOT`, `IN`, `BETWEEN`, `LIKE`/`ILIKE`, `IS NULL`, `<=`, `>=`, `!=`, `LEFT`/`RIGHT`/`FULL`/`CROSS` joins, `USING`, subqueries, CTEs, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, self-joins, Cartesian products, unknown tables, and out-of-vocabulary columns.
- **Pre-aggregation PostgreSQL rewrite:** From the validated AST, `parse_sql()` produces both `count_sql` (`SELECT COUNT(*) ...`) and `explain_sql` (the exact AST with its projection replaced by `SELECT *`), ensuring PostgreSQL `EXPLAIN` estimates the pre-aggregation relation/join row count rather than the 1-row `Aggregate` output.
- **Verification:** Verified with **0 mismatches** across all 5,570 SQL queries in `workloads/synthetic.sql`, `workloads/scale.sql`, and `workloads/job-light.sql`.

---

## 5. Dynamic Bitmap Generation & Feature Encoding

`lca/db/bitmaps.py` generates **one 1,000-element binary (`uint8`) bitmap per participating table** in the exact order of `parsed.tables`:

1. Initialize each table's mask to all ones (`np.ones(1000, dtype=bool)`), so tables with no local filtering predicates automatically receive an all-ones bitmap (`sum = 1000`).
2. Evaluate every local predicate `(col, op, val)` on its owning table's in-memory sample using SQL three-valued NULL semantics:
   - `valid = ~col_sample.is_null`
   - Any `NULL` entry evaluates to `False` (`0`) under `=`, `<`, and `>`.
   - Multiple predicates on the same table (e.g., `t.production_year > 2000 AND t.production_year < 2010`) are bitwise-ANDed into that table's single bitmap.
3. Join conditions (`t.id = mc.movie_id`) are **never** evaluated on local samples; they are encoded solely in the join feature tensor.
4. **Binary `.bitmaps` compatibility:** `write_bitmaps()` writes a 4-byte little-endian `uint32` table count `n` followed by `np.packbits(bm, axis=-1, bitorder="big")` (`n × 125` bytes per query), verified byte-for-byte compatible with `lca.data._read_bitmaps()`.
5. **Feature encoding:** `encode_parsed_queries()` directly reuses `lca.data._encode()` and `lca.data._pad()`, producing identical `(1006, 13, 6)` feature dimensions and padding masks (verified by unit tests for both encoding parity and single-query vs. batched padding invariance).

---

## 6. Dataset Regeneration & Retraining

Because Kipf et al.'s original materialized 1,000-row sample tuples are unavailable, models trained on `data/train.bitmaps` cannot be paired with bitmaps generated from new samples. `lca/db/dataset.py` therefore:

1. Verifies `db_artifacts/validation/db_validation.json` confirmed label compatibility (`compatible_with_existing_labels: true`).
2. Regenerates `.bitmaps` for `train` (100,000 queries in **2.28s** via cached vectorized evaluation), `synthetic` (5,000 in 0.20s), `scale` (500 in 0.02s), and `job-light` (70 in <0.01s) under `db_artifacts/datasets/seed42/` — leaving `data/` and `workloads/` untouched.
3. Runs a 2-epoch / 3,000-query smoke test first (`--set queries=3000 epochs=2`), then retrains both **`mscn-stable`** (657,665 params, 4.4 min on RTX 3060 Ti, best epoch 98) and **`attn-stable`** (1,185,537 params, 5.6 min on RTX 3060 Ti, best epoch 95) for 100 epochs on all 100k queries using their exact configs from `experiments/experiments.toml` and `lca/run.py`'s `train_model()`.
4. Saves self-contained checkpoints (`db_artifacts/models/seed42/{mscn-stable,attn-stable}/seed1.pt`) containing `model_state`, `config`, `feats`, full `schema` encoding dictionaries, `col_mm`, `min_val`/`max_val`, and `sample_fingerprint`.

### Retrained Models vs. Original Paper Bitmaps (`seed=1`)

| Model | Workload | Median | P90 | P95 | P99 | Mean |
|---|---|---:|---:|---:|---:|---:|
| `mscn-stable` (retrained, `seed42` samples) | validation | 1.16 | 4.00 | 8.57 | 36.60 | 3.03 |
| `attn-stable` (retrained, `seed42` samples) | validation | **1.09** | **3.58** | **7.80** | 37.00 | **2.86** |
| `mscn-stable` (retrained, `seed42` samples) | synthetic | 1.16 | 3.69 | 7.34 | **31.01** | 3.10 |
| `attn-stable` (retrained, `seed42` samples) | synthetic | **1.09** | **3.33** | **6.60** | 32.00 | **2.93** |
| `mscn-stable` (retrained, `seed42` samples) | scale | 1.43 | 48.59 | 201.03 | 920.19 | 43.37 |
| `attn-stable` (retrained, `seed42` samples) | scale | **1.18** | **40.10** | **181.15** | **591.73** | **34.23** |
| `mscn-stable` (retrained, `seed42` samples) | job-light | 2.71 | 39.76 | 269.17 | **737.30** | **41.88** |
| `attn-stable` (retrained, `seed42` samples) | job-light | **2.09** | **31.32** | **169.11** | 1,953.03 | 94.40 |

The retrained models closely reproduce the original repository's `results/SUMMARY.md` accuracy on fresh materialized samples.

---

## 7. Inference CLI

```bash
# Basic estimation (MSCN + AttentionMSCN + PostgreSQL EXPLAIN, no query execution)
uv run python -m lca.db.predict \
    --sql "SELECT COUNT(*) FROM title t WHERE t.production_year > 2005"

# Multi-table unseen query with actual COUNT(*) execution and full feature/bitmap inspection
uv run python -m lca.db.predict \
    --sql "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id WHERE t.production_year > 2000 AND t.production_year < 2010 AND mc.company_type_id = 2" \
    --execute --inspect

# Batch inference from a SQL file (JSON output, offline neural-only mode)
uv run python -m lca.db.predict --sql-file workloads/job-light.sql --no-pg --json
```

### Example Live Output

```text
=== Cardinality Estimation ===
SQL        : SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id WHERE t.production_year > 2000 AND t.production_year < 2010 AND mc.company_type_id = 2
Tables     : title t, movie_companies mc
Joins      : t.id=mc.movie_id
Predicates : t.production_year > 2000, t.production_year < 2010, mc.company_type_id = 2
Samples    : title t: 332/1000, movie_companies mc: 528/1000

Estimator              Estimate         Actual      Q-error        Latency
--------------------------------------------------------------------------
MSCN                    569,389        381,320        1.493       3.191 ms
AttentionMSCN           401,496        381,320        1.053       3.756 ms
PostgreSQL              470,005        381,320        1.233       4.875 ms

Timings    : parse=1.307 ms | bitmaps=0.087 ms | encode=0.463 ms | mscn_nn=1.335 ms | attn_nn=1.900 ms | pg_explain=4.875 ms
GroundTruth: actual=381,320 | execution_time=238.537 ms (timed separately)
```

Safety features enforced on every inference call:
- Connects as read-only role `imdb_ro` AND executes `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY`.
- Validates input SQL via SQLGlot before issuing any database call.
- Applies configurable `--timeout-ms` (`SET statement_timeout`, default 30,000 ms).
- Extracts PostgreSQL's pre-aggregation estimate using `EXPLAIN (FORMAT JSON, SUMMARY true)` on the AST-rewritten `SELECT *` query (never returning the 1-row `Aggregate` estimate).
- Keeps optional `--execute` (`SELECT COUNT(*)`) strictly separate from prediction timing.

---

## 8. Experimental Evaluation & Results

Executed via `uv run python -m lca.db.benchmark --device cpu --timeout-ms 10000` (CPU single-query inference, matching an in-process database optimizer without batch-size-1 GPU launch overhead). Full artifacts are saved in `db_artifacts/results/` (`benchmark_results.json`, `benchmark_summary.csv`, `benchmark_latency.csv`, `BENCHMARK_SUMMARY.md`, `unseen_queries.sql`, `unseen_ground_truth.json`) and `db_artifacts/figures/fig_db1..4.{png,pdf}`.

### 8.1 Overall Q-Error (Positive-Cardinality Queries, `true >= 1`)

| Workload | Estimator | n | Median | Mean | P90 | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **synthetic** | PostgreSQL 16 | 5,000 | 2.08 | 23.06 | 13.46 | 31.02 | 255.50 | 33,122.0 |
| | MSCN | 5,000 | 1.16 | 3.10 | 3.69 | 7.34 | **31.01** | **1,472.9** |
| | AttentionMSCN | 5,000 | **1.09** | **2.93** | **3.33** | **6.60** | 32.00 | 1,518.6 |
| **scale** (0–4 joins) | PostgreSQL 16 | 500 | 2.65 | 568.83 | 194.86 | 562.83 | 1,719.90 | 233,863.0 |
| | MSCN | 500 | 1.43 | 43.37 | 48.59 | 201.03 | 920.19 | 4,279.2 |
| | AttentionMSCN | 500 | **1.18** | **34.23** | **40.10** | **181.15** | **591.73** | **2,946.1** |
| **job-light** (1–4 joins) | PostgreSQL 16 | 70 | 6.90 | 154.81 | 153.27 | 772.92 | 2,861.33 | 3,378.2 |
| | MSCN | 70 | 2.71 | **41.88** | 39.76 | 269.17 | **737.30** | **741.6** |
| | AttentionMSCN | 70 | **2.09** | 94.40 | **31.32** | **169.11** | 1,953.03 | 4,921.4 |
| **unseen** (0–4 joins, new SQL) | PostgreSQL 16 | 150 | 3.10 | 793.51 | 150.78 | 572.91 | 28,779.07 | 51,812.0 |
| | MSCN | 150 | 1.70 | **8.41** | **21.35** | **35.19** | **69.71** | **220.6** |
| | AttentionMSCN | 150 | **1.62** | 24.74 | 35.85 | 73.38 | 382.78 | 1,480.1 |

**Key findings:**
- Both learned estimators drastically outperform PostgreSQL 16 across every multi-join workload: by **4.7×** (synthetic), **3.1×** (scale), **4.6×** (JOB-light), and **7.8×–16.3×** (unseen) at the 95th percentile!
- **AttentionMSCN** achieves the **lowest median Q-error on all four workloads** (`1.09`, `1.18`, `2.09`, `1.62`) and the lowest P95 Q-error on `synthetic` (`6.60`), `scale` (`181.15`, including 4-join P95 `731.1` vs MSCN `1,114.6` vs PG `1,774.2`), and `job-light` (`169.11`).
- On the newly generated `unseen` workload (which includes high-cardinality point equality predicates on `company_id`, `keyword_id`, and `person_id` paired with 3–4 OOD joins), **MSCN** produces a tighter upper tail (P95 `35.19` vs AttentionMSCN `73.38`), while both dramatically beat PostgreSQL (`572.91` P95, `28,779` P99).

### 8.2 Q-Error Grouped by Number of Joins (Median / P95)

| Workload | Joins | n | PostgreSQL 16 | MSCN | AttentionMSCN |
|---|---:|---:|---:|---:|---:|
| scale | 0 | 115 | 1.03 / 7.53 | 1.15 / **3.67** | 1.08 / 4.14 |
| scale | 1 | 115 | 1.36 / 7.63 | 1.25 / 3.77 | **1.06 / 3.27** |
| scale | 2 | 107 | 3.07 / 18.89 | 1.19 / **2.43** | **1.08** / 2.49 |
| scale | 3 (OOD) | 88 | 19.99 / 335.09 | 5.77 / 57.42 | **5.58 / 39.32** |
| scale | 4 (OOD) | 75 | 207.60 / 1,774.21 | 85.56 / 1,114.59 | **84.75 / 731.09** |
| unseen | 0 | 30 | **1.02 / 6.61** | 1.21 / 9.68 | 1.12 / 7.17 |
| unseen | 1 | 30 | 1.18 / **3.64** | 1.23 / 5.51 | **1.12** / 4.90 |
| unseen | 2 | 30 | 3.43 / 61.09 | 1.41 / 3.33 | **1.40 / 2.48** |
| unseen | 3 (OOD) | 30 | 9.32 / 289.09 | **4.33 / 18.61** | 4.94 / 59.56 |
| unseen | 4 (OOD) | 30 | 108.64 / 30,498.22 | **20.25 / 70.48** | 28.02 / 223.18 |

*(Full per-join and per-predicate tables across all 4 workloads are in `db_artifacts/results/BENCHMARK_SUMMARY.md` and `benchmark_summary.csv`.)*

### 8.3 Performance When No Sampled Rows Qualify

When at least one participating table has **0 matching rows out of 1,000** in its sample bitmap (selective equality or tight range predicates), accuracy degrades relative to queries where all tables match `>= 1` sample row, yet the learned models still beat PostgreSQL by an order of magnitude via their predicate-column encodings:

| Workload | Zero-Sample-Match (`n`) | PG Median / P95 | MSCN Median / P95 | Attn Median / P95 |
|---|---:|---:|---:|---:|
| synthetic | 1,039 | 5.21 / 246.00 | 2.99 / **28.37** | **2.80** / 30.72 |
| scale | 62 | 6.31 / 613.63 | 4.22 / 62.20 | **3.88 / 41.47** |
| job-light | 12 | 7.97 / 2,966.19 | 5.12 / **501.50** | **2.51** / 2,363.84 |
| unseen | 29 | 10.00 / 32,647.16 | **5.46 / 69.77** | 7.39 / 394.06 |

Compare against `nonzero_sample_match` on `synthetic` (`n=3,961`): AttentionMSCN reaches **1.06 median / 1.61 P95** (MSCN: `1.11 / 1.95`; PostgreSQL: `1.81 / 12.89`).

### 8.4 Zero-Cardinality Queries (`true == 0`)

**Convention:** Standard Q-error `max(pred / true, true / pred)` is undefined when `true == 0`. All zero-cardinality queries (`12` queries in `unseen`, `0` in `synthetic`/`scale`/`job-light`) are excluded from the positive-cardinality tables above and reported separately using **shifted Q-error** `max(pred, 1) / max(true, 1) = max(pred, 1)`:

| Workload | Estimator | n | Median Shifted Q-err | Mean Shifted Q-err | P95 Shifted Q-err | Max Shifted Q-err |
|---|---|---:|---:|---:|---:|---:|
| unseen (`true=0`) | PostgreSQL 16 | 12 | **1.00** | 1,054.67 | 5,690.65 | 12,641.0 |
| unseen (`true=0`) | MSCN | 12 | 120.50 | **733.17** | **2,953.20** | 3,523.0 |
| unseen (`true=0`) | AttentionMSCN | 12 | 103.50 | 902.25 | 3,051.80 | **3,109.0** |

PostgreSQL excels on single-table impossible filters (`median = 1.00`) using exact min/max/MCV catalog statistics, whereas on multi-table correlated empty joins its independence assumption causes up to `12,641×` error. Both neural models were trained exclusively on positive-cardinality (`>= 1`) training labels, so they rarely predict `1` on empty queries (median `103–120`), though their worst-case error stays 3.6×–4.1× lower than PostgreSQL's.

### 8.5 Warm vs. Cold Latency Breakdown

- **Cold-start loading** (1,000-row sample store + both checkpoints on CPU): **`26.0 ms`**.
- **Warm per-query single-query median latency (ms, CPU):**

| Workload | SQL Parse | Bitmaps | Encode | MSCN NN | Attn NN | MSCN Total | Attn Total | PG EXPLAIN (wall) | PG Plan (reported) | Actual `COUNT(*)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synthetic | 1.050 | 0.039 | 0.078 | 0.411 | 0.761 | **1.568** | **1.909** | 0.498 | 0.185 | 234.28 *(n=50)* |
| scale | 1.168 | 0.041 | 0.085 | 0.439 | 0.800 | **1.764** | **2.121** | 0.663 | 0.326 | 267.00 *(n=50)* |
| job-light | 1.463 | 0.070 | 0.128 | 0.654 | 0.998 | **2.354** | **2.723** | 1.113 | 0.578 | 742.51 *(65/70; 5 >10s)* |
| unseen | 1.367 | 0.046 | 0.090 | 0.441 | 0.826 | **2.014** | **2.431** | 0.791 | 0.382 | 165.83 *(n=162)* |

**Takeaway:**
- In-memory bitmap generation takes just **0.04–0.07 ms** and tensor encoding takes **0.08–0.13 ms**.
- Warm neural inference takes **0.41–0.65 ms** for MSCN and **0.76–1.00 ms** for AttentionMSCN (~0.35 ms attention overhead).
- Pure Python SQLGlot parsing accounts for ~60% of end-to-end learned latency (`1.05–1.46 ms`); in a real DBMS integration, the parsed query tree already exists inside the C/C++ optimizer, bringing total learned estimation down to **~0.5–1.2 ms** — competitive with PostgreSQL's planner (`0.19–0.58 ms`) and **100×–300× faster** than actual execution!

### Comparison Plots

Generated in `db_artifacts/figures/` (both `.png` and `.pdf`):
- `fig_db1_qerror_overview.png` — Median, P95, and P99 Q-error across all 4 workloads
- `fig_db2_qerror_by_joins.png` — P95 Q-error scaling across 0–4 joins on `scale` and `unseen`
- `fig_db3_predicates_and_zero_samples.png` — P95 Q-error by predicate count and zero-sample-match analysis
- `fig_db4_latency_breakdown.png` — Warm estimation stage breakdown vs PostgreSQL `EXPLAIN` and actual execution

---

## 9. Step-by-Step Reproducible Example (Fresh Checkout)

```bash
# 1. Install dependencies (PyTorch, SQLGlot, psycopg, pytest, matplotlib)
uv sync

# 2. Start PostgreSQL 16 (Docker Compose)
docker compose up -d
#    (Alternative on Windows without Docker:)
#    uv run python -m lca.db.setup local-pg start

# 3. Download IMDb, create schema, import 6 tables, build indexes, ANALYZE, and validate
uv run python -m lca.db.setup all

# 4. Generate deterministic 1,000-row materialized samples (+ PG sample tables for tests)
uv run python -m lca.db.samples generate --seed 42 --materialize-pg

# 5. Regenerate train + workload bitmaps using the fixed samples
uv run python -m lca.db.dataset regenerate

# 6. Run a quick retraining smoke test, then full 100-epoch training
uv run python -m lca.db.dataset train --experiments mscn-stable attn-stable --seeds 1 --set queries=3000 epochs=2 --as-suffix _smoke
uv run python -m lca.db.dataset train --experiments mscn-stable attn-stable --seeds 1

# 7. Estimate cardinality for any supported unseen SQL query and compare with PG + ground truth
uv run python -m lca.db.predict \
    --sql "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id WHERE t.production_year > 2000 AND t.production_year < 2010 AND mc.company_type_id = 2" \
    --execute --inspect

# 8. Run the full test suite (37 unit + live PostgreSQL tests)
uv run pytest tests/test_db_integration.py -v

# 9. Run the comparative benchmark across all 4 workloads and generate comparison plots
uv run python -m lca.db.benchmark --device cpu --timeout-ms 10000
```

---

## 10. Known Limitations

1. **Supported SQL subset:** Only single-block `SELECT COUNT(*)` queries over the 6 IMDb tables with star equijoins (`t.id = <other>.movie_id`) and numerical `=`, `<`, `>` predicates combined with `AND` are supported. String predicates (`LIKE`), disjunctions (`OR`), `<=`/`>=`/`IN`/`BETWEEN`, `IS NULL`, outer joins, subqueries, and `GROUP BY` are rejected explicitly rather than silently misencoded.
2. **Static snapshots & samples:** Materialized samples and trained model weights assume a static database snapshot. Data insertions/updates would require refreshing samples and retraining (or fine-tuning) the models.
3. **Sigmoid output ceiling:** Both `mscn-stable` and `attn-stable` retain their original `sigmoid` output head capped at the training maximum (`460,456,073`), which bounds predictions on multi-billion-row 4-join queries in `scale` and `job-light` (see `attn-unbounded` in `docs/ANALYSIS.md`).
4. **Zero-cardinality training distribution:** Because `data/train.csv` contains only positive-cardinality queries (`true >= 1`), neural estimates on empty queries (`true == 0`) are higher than PostgreSQL's single-table catalog estimates.
5. **Single-seed retraining in prototype:** To keep end-to-end reproduction fast (~10 min on an RTX 3060 Ti), the default prototype checkpoints are trained with `seed=1`; `lca.db.dataset train --seeds 1 2 3` supports multi-seed runs out of the box.
6. **Python parsing overhead:** SQLGlot parsing dominates warm single-query latency (~1.1–1.5 ms in Python), whereas bitmap evaluation + encoding + neural inference take ~0.5–1.2 ms combined.
7. **Docker verification on this host:** `docker-compose.yml` and `db/init/01_roles.sql` follow standard PostgreSQL 16 Docker conventions, but Docker Desktop / WSL was not installed on the Windows test machine, so all live experiments were verified against identical PostgreSQL 16.8 binaries managed locally via `lca.db.setup local-pg`.
