# Branch 01 — Benchmark Corrections and Experimental Infrastructure

**Branch:** `01-benchmark-corrections` (parent: `lca_db_integration`)  
**Objective:** Eliminate train/evaluation semantic query overlap, remove PostgreSQL estimator-based benchmark selection bias, freeze independent development and test workloads, persist per-query JSONL evaluation logs, and establish reproducible shared research infrastructure.

---

## 1. Research Motivation

Before evaluating new learned cardinality estimation methods, an independent audit of the `lca_db_integration` baseline revealed four methodological threats to experimental validity:

1. **Syntactic vs. semantic leakage detection:** `lca/db/benchmark.py`'s `_canonical_signature` only sorted raw string tuples. Queries with duplicate predicates (`x < 6 AND x < 6`), redundant bounds (`x < 2 AND x < 98`), equality-absorbed inequalities (`x = 2 AND x > 1`), or singleton integer intervals (`year > 1991 AND year < 1993` $\equiv$ `year = 1992`) bypassed string deduplication and leaked into evaluation workloads.
2. **Pre-existing overlap in Kipf et al.'s workloads:** Both `workloads/scale.csv` (181/500 queries) and `workloads/job-light.csv` (10/70 queries) contain exact semantic matches in the first 90,000 rows of `data/train.csv`. Reporting only aggregate metrics mixes memorized training queries with unseen generalization queries.
3. **Estimator-dependent selection bias:** `generate_unseen_workload()` previously rejected any candidate query where PostgreSQL's `EXPLAIN` estimated more than `150,000,000` rows. Filtering evaluation queries using one of the evaluated estimators (`PostgreSQL`) systematically excludes large multi-way join fan-out queries (especially those exceeding `train_max = 460,456,073`) and distorts comparative tail metrics.
4. **Discarded per-query diagnostics & destructive setup defaults:** `evaluate_workload()` discarded per-query predictions after computing summaries, preventing paired bootstrap significance testing, directional error auditing, and failure analysis. Meanwhile, `lca/db/setup.py` executed `DROP TABLE` and `TRUNCATE TABLE` without an explicit opt-in guard.

---

## 2. Research Hypothesis

- **H1.1 (Leakage inflation):** Removing semantic overlaps with `data/train.csv[:90000]` significantly increases reported 0–2 join Q-errors on `scale` and `job-light`, showing that unfiltered metrics overstate in-distribution accuracy.
- **H1.2 (Selection bias distortion):** Replacing the `pg_est <= 150M` cutoff with exact grouped star-join ground-truth execution recovers realistic large-cardinality 3–4 join queries (`actual > 460.5M`), exposing much harder OOD tail errors than the capped legacy unseen set.

---

## 3. Mathematical Formulation

### 3.1 Semantic Canonicalization over Integer Columns (with SQL NULL Semantics)

All nine predicate columns in the IMDb JOB schema (`t.kind_id`, `t.production_year`, `mc.company_id`, `mc.company_type_id`, `ci.person_id`, `ci.role_id`, `mi.info_type_id`, `mi_idx.info_type_id`, `mk.keyword_id`) are SQL `integer` columns (with `t.production_year` containing 72,094 `NULL` rows).

For any column $c$ with a non-empty conjunction of predicates $\{(o_m, v_m)\}_{m=1}^M$ where $o_m \in \{=, <, >\}$ and $v_m \in \mathbb{R}$, we reduce the predicates to an exact closed integer interval $[L_c, U_c] \subseteq \mathbb{Z}$:

- $c > v \iff c \ge \lfloor v \rfloor + 1 \implies L_c \leftarrow \max(L_c, \lfloor v \rfloor + 1)$
- $c < v \iff c \le \lceil v \rceil - 1 \implies U_c \leftarrow \min(U_c, \lceil v \rceil - 1)$
- $c = v$: if $v \notin \mathbb{Z}$ then contradictory; else $L_c \leftarrow \max(L_c, v),\; U_c \leftarrow \min(U_c, v)$

Reduction outcomes:
1. If $L_c > U_c$: the query is logically **contradictory** (`FALSE` for all tuples, including `NULL`).
2. If $L_c = U_c \in \mathbb{Z}$: emit single equality $(c, =, L_c)$.
3. If $L_c < U_c$: emit $(c, >, L_c - 1)$ if $L_c > -\infty$ and $(c, <, U_c + 1)$ if $U_c < +\infty$.

**SQL NULL preservation:** Under SQL three-valued logic, every finite predicate `c = v`, `c < v`, `c > v` evaluates to `UNKNOWN` (filtered out by `WHERE`) whenever `c IS NULL`. Because every non-empty constraint set on $c$ reduces to either a contradiction (`FALSE`) or 1–2 finite predicates on $c$, `NULL` rows are never erroneously admitted.

A query's semantic canonical signature is the sorted tuple:
$$\text{sig}(Q) = \big(\text{sort}(\text{tables}_{\text{canon}}),\; \text{sort}(\text{unique}(\text{joins}_{\text{canon}})),\; \text{sort}(\text{preds}_{\text{canon}})\big)$$

### 3.2 Algebraically Exact Star-Join Ground Truth

For any star join rooted at `title` (where `title.id` is a `PRIMARY KEY`),
$$\text{COUNT}(*) = \sum_{m \in T_{\text{filt}}} \prod_{i=1}^{k} c_i(m), \qquad c_i(m) = \big|\{r \in R_i : r.\text{movie\_id} = m \land P_i(r)\}\big|.$$
When direct `SELECT COUNT(*)` times out under `statement_timeout`, computing per-table `GROUP BY movie_id` counts in PostgreSQL and summing exact arbitrary-precision integer products recovers the exact integer cardinality even for 4-way joins exceeding $6 \times 10^{11}$ rows.

### 3.3 Metrics and Paired Comparisons

For positive-cardinality queries (`actual >= 1`):
- $\text{Q-error}(\hat{y}, y) = \max\!\big(\frac{\max(\hat{y}, 1)}{y},\; \frac{y}{\max(\hat{y}, 1)}\big)$
- $\text{Signed log error} = \ln(\max(\hat{y}, 1)) - \ln(y)$ (negative = underestimation, positive = overestimation)
- Paired bootstrap 95% CIs (2,000 resamples) over paired per-query Q-errors report win/tie/loss rates and confidence intervals on metric differences and ratios.

For zero-cardinality queries (`actual == 0`), standard Q-error is undefined (`null`) and reported separately via **shifted Q-error** $\max(\hat{y}, 1) / \max(y, 1) = \max(\hat{y}, 1)$.

---

## 4. Architecture

New modular package `lca/research/` (leaving original `data/`, `workloads/`, `results/`, `lca/models/` intact):

| Module | Responsibility |
|---|---|
| `lca/research/__init__.py` | Shared paths (`db_artifacts/research_*`, `docs/research/{manifests,results}`) and constants (`TRAIN_MAX_CARDINALITY = 460,456,073`) |
| `lca/research/canonicalize.py` | Integer/real interval canonicalizer, SQL NULL-preserving normalizer, train/val overlap auditor |
| `lca/research/metrics.py` | Q-error, geometric mean, signed log error, directionality, stratified groupings, paired bootstrap CIs |
| `lca/research/workloads.py` | Unbiased exact ground-truth executor (`direct_count_star` + `exact_grouped_star_count` with timeout/error separation), independent dev/test/zero workload generator, SHA-256 workload fingerprinting |
| `lca/research/runner.py` | GPU-vectorized deterministic training (`train_model_fast`), multi-estimator evaluator, per-query JSONL writer, original + leakage-filtered reports, experiment manifests |
| `lca/research/branch01_eval.py` | Reproducible Branch 01 audit and baseline comparison script |

---

## 5. Implementation Details

- **`lca/db/setup.py` safety guard:** `create_schema()` and `import_tables()` now inspect `pg_tables` and table emptiness before any destructive DDL/DML and raise `RuntimeError` unless `--allow-destructive` / `allow_destructive=True` is explicitly provided.
- **`lca/db/benchmark.py` fixes:** Replaced raw string `_canonical_signature` with `canonicalize_query`, removed `if pg_est > 150_000_000: return False`, routed expensive star joins through `execute_exact_cardinality`, logged every rejected candidate to `unseen_rejections.jsonl`, and persisted per-query JSONL files alongside both original and leakage-filtered summaries.
- **Artifact isolation (`.gitignore`):** Large generated workloads (`db_artifacts/research_workloads/`), checkpoints (`db_artifacts/research_models/`), per-query JSONLs (`db_artifacts/research_runs/`, `*.jsonl`), and adaptive samples stay outside Git while cryptographic manifests (`docs/research/manifests/`), compact summaries, and plots (`docs/research/results/<branch>/`) are tracked in per-branch directories.

---

## 6. Differences from Parent Branch (`lca_db_integration`)

- Added `lca/research/` shared experimental framework.
- Added semantic canonicalization and train/val leakage auditing.
- Removed `pg_est > 150M` selection bias and added exact grouped star-join ground-truth execution (`GroupedStarCountCache` + `_grouped_star_count_sql`) with explicit rejection logging and timeout/SQL-error/implementation-error separation.
- Generated and froze independent dev (`n=250` positive + `25` zero) and test (`n=1,000` positive + `50` zero) workloads with SHA-256 manifests.
- Added per-query JSONL persistence with all required fields.
- Guarded destructive database setup operations behind explicit opt-in.
- Added 15 new automated unit and live-PostgreSQL tests (`tests/test_benchmark_corrections.py`); all 52 tests pass.

---

## 7. Experimental Setup

- **Database:** Local PostgreSQL 16.8 with IMDb 6-table snapshot (62,121,470 rows, verified exact).
- **Samples:** Existing `db_artifacts/samples/seed42` (1,000 rows/table, fingerprint `21221a1d017099d2...`).
- **Models evaluated for Branch 01 verification:** Existing `seed42` `seed1` checkpoints (`mscn-stable`, `attn-stable`) and PostgreSQL 16 native `EXPLAIN`.
- **Frozen independent workloads (generated prior to any architecture tuning):**
  - `independent_dev`: 50 queries × 5 join counts = 250 positive (`seed=202601`, fp `928990cb81c4cdd1...`), plus 25 zero-card (`seed=202701`, fp `cc28f2f5bb97c19e...`).
  - `independent_test`: 200 queries × 5 join counts = 1,000 positive (`seed=202602`, fp `d759a46951a942fc...`), plus 50 zero-card (`seed=202702`, fp `24629deb4c17656f...`).

---

## 8. Reproduction Commands

```bash
# Run full test suite (52 unit + live PostgreSQL tests)
uv run pytest tests/ -v

# Generate and freeze independent dev & test workloads
uv run python -m lca.research.workloads generate --dev-per-join 50 --dev-zero 25 --test-per-join 200 --test-zero 50
uv run python -m lca.research.workloads verify

# Run Branch 01 semantic overlap audit and original vs leakage-filtered evaluation
uv run python -m lca.research.branch01_eval --device cpu
```

---

## 9. Results

### 9.1 Verified Semantic Overlap Audit (`docs/research/manifests/overlap_audit.json`)

| Dataset / Workload | Total | Unique | Redundant Preds | Overlap `train[:90k]` | Overlap `val[90k:]` | Leakage-Free |
|---|---:|---:|---:|---:|---:|---:|
| `data/train[:90k]` | 90,000 | 90,000 | 0 | — | 0 | — |
| `data/train[90k:]` (val) | 10,000 | 10,000 | 0 | 0 | — | 10,000 |
| `synthetic` | 5,000 | 5,000 | 0 | **0** | 0 | 5,000 |
| `scale` | 500 | 500 | 0 | **181** (78/66/37/0/0 for 0–4j) | 0 | 319 |
| `job-light` | 70 | 70 | 0 | **10** (all 2-join) | 0 | 60 |
| `legacy_unseen` (positive) | 150 | 149 | 44 | **7** (semantic) | 0 | 143 |

Every reported overlap count from the independent audit is independently reproduced to the single query (`synthetic` 0/5,000, `scale` 181/500, `job-light` 10/70, `legacy_unseen` 7/150). Furthermore, 44/150 legacy unseen queries contained redundant predicates and 1 was an internal semantic duplicate.

### 9.2 Frozen Independent Workload Characteristics (`docs/research/manifests/workloads_manifest.json`)

| Workload | Count | Joins (0/1/2/3/4) | Direct / Grouped GT | Empty Bitmap (`seed42`) | `> 460.5M` | Max Actual | Rejections (overlap / zero-pos / timeout / errors) |
|---|---:|---|---|---|---|---:|---|
| `independent_dev` | 250 | 50/50/50/50/50 | 170 / 80 | 68 (27.2%) | 36 (14.4%) | 674.1B | 123 / 85 / 1 / 0 |
| `independent_dev_zero` | 25 | 5/5/5/5/5 | 25 / 0 | 24 (96.0%) | 0 | 0 | 0 / 1 / 0 / 0 |
| `independent_test` | 1,000 | 200/200/200/200/200 | 679 / 321 | 243 (24.3%) | 135 (13.5%) | 672.3B | 418 / 355 / 8 / 0 |
| `independent_test_zero` | 50 | 10/10/10/10/10 | 50 / 0 | 50 (100%) | 0 | 0 | 1 / 3 / 0 / 0 |

Zero SQL errors and zero implementation errors occurred during generation; the 1 (dev) and 8 (test) rejected timeouts were cleanly logged as ordinary `QueryCanceled` execution timeouts.

### 9.3 Original vs. Leakage-Filtered Comparison (`seed42`, `seed1` reference checkpoints)

| Workload | Mode | n | PostgreSQL Med / Geo / P95 | MSCN-s1 Med / Geo / P95 | Attn-s1 Med / Geo / P95 |
|---|---|---:|---|---|---|
| `synthetic` | Original = Clean | 5,000 | 2.08 / 2.96 / 31.02 | 1.16 / 1.53 / 7.34 | **1.09 / 1.45 / 6.60** |
| `scale` | Original | 500 | 2.65 / 5.98 / 562.83 | 1.43 / 3.35 / 201.03 | **1.18 / 3.03 / 181.15** |
| `scale` | **Leakage-filtered** | 319 | 6.25 / 12.49 / 919.22 | 3.50 / 5.67 / 251.70 | **3.00 / 5.15 / 244.22** |
| `scale` | Leaked-only (0–2j) | 181 | 1.10 / — / 7.97 | 1.23 / — / 2.23 | 1.08 / — / 1.96 |
| `job-light` | Original | 70 | 6.90 / 11.50 / 772.92 | 2.71 / 5.13 / 269.17 | **2.09 / 4.07 / 169.11** |
| `job-light` | **Leakage-filtered** | 60 | 9.43 / 14.69 / 1,039.91 | 3.73 / 6.57 / 312.57 | **2.53 / 5.11 / 235.70** |
| `job-light` | Leaked-only (2j) | 10 | 2.51 / — / 7.78 | 1.19 / — / 1.34 | 1.03 / — / 1.09 |
| `legacy_unseen` | Original (capped) | 150 | 3.10 / 6.73 / 572.91 | 1.70 / 3.04 / 35.19 | 1.62 / 3.40 / 73.38 |
| `legacy_unseen` | Leakage-filtered | 143 | 3.23 / 7.28 / 612.35 | 1.84 / 3.15 / 36.42 | 1.65 / 3.56 / 75.01 |
| `independent_dev` | Clean (unbiased) | 250 | 4.59 / 8.42 / 994.77 | 2.71 / 5.90 / 462.78 | **2.31 / 5.31 / 445.52** |

*(Per-query JSONL records for all workloads are persisted in `db_artifacts/research_runs/01-benchmark-corrections/`. `independent_test` is frozen and reserved strictly for final reporting, not tuning.)*

![Leakage effect and independent dev scaling](results/01-benchmark-corrections/figures/fig_01_leakage_and_independent_dev.png)

---

## 10. Failure Analysis

- **How semantic leakage passed the legacy filter:** All 7 leaked queries in `legacy_unseen` had syntactic differences that hid exact semantic equivalence to `data/train.csv[:90000]`, including `mi.info_type_id > 1 AND mi.info_type_id = 2` (equivalent to `= 2`), `mi.info_type_id < 6 AND mi.info_type_id < 6` (duplicate), `t.production_year > 1978 AND t.production_year > 1934` (dominated bound), and `m.production_year > 1991 AND m.production_year < 1993` (equivalent to `= 1992`).
- **Memorization on leaked `job-light` queries:** On the 10 leaked 2-join `job-light` queries, `attn_s1` achieves `1.03` median / `1.09` P95 Q-error versus `1.12` median / `2.92` P95 on the 22 clean 2-join `job-light` queries (`mscn_s1`: `1.34` vs. `14.12` P95).
- **Impact of removing the 150M PG cutoff:** On `independent_dev` 4-join queries (`n=50`, 26 exceeding `460.5M`), P95 Q-error reaches `2,672.7` for `attn_s1`, `4,339.2` for `mscn_s1`, and `6,046.5` for PostgreSQL — over an order of magnitude harder than the estimator-capped `legacy_unseen` 4-join P95 (`70.5`–`223.2`).

---

## 11. Limitations

- Canonicalization is purely logical over $\mathbb{Z}$ and does not collapse data-dependent domain-boundary equivalences (e.g., `mc.company_type_id > 1` is not treated as equivalent to `mc.company_type_id = 2`, because that depends on catalog domain bounds rather than SQL logic).
- The 8 timed-out candidate queries during `independent_test` generation occurred on unfiltered or very broad queries where PostgreSQL exceeded the grouped/direct timeout; recording them explicitly prevents silent bias, though extreme scan times remain bounded by `grouped_timeout_ms = 60s`.

---

## 12. Conclusions

Both hypotheses **H1.1** and **H1.2** are confirmed. All subsequent branches (`02` through `09`) will report both original and leakage-filtered metrics on standard benchmarks, tune exclusively on `validation` and `independent_dev`, preserve per-query JSONLs, and evaluate final generalization on the frozen, unbiased `independent_test` (`n=1,000`) and `independent_test_zero` (`n=50`) workloads.
