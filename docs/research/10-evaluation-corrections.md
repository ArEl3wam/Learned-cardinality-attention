# Branch 10 — Evaluation Corrections and Methodological Audit

> [!NOTE]
> **Historical Branch 10 Record — Stabilized Clarifications (`15-final-stabilization`):** Preserved intact below. Four minor clarifications were stabilized on Branch `15` to match raw artifacts verbatim: (1) for JOB-light #59's `13` tokens, the uniform attention baseline is `1/13 = 7.69%` for a single token (`T:mc` alone: `47.99% ± 6.59%` 3-seed mean) and `2/13 = 15.38%` for two tokens combined (`T:mc + P:mc.company_id=22956`: `69.35%` 3-seed mean); (2) exact PostgreSQL 16.8 medians in `runtime_benchmark_corrected.json` are `0.3185 ms` (planning) and `0.5461 ms` (`EXPLAIN` wall time); (3) across the 21 estimators, there are `51` unique `.pt` neural checkpoints (`17` standalone trained models × `3` seeds) plus `3` `E5_stat_hybrid` references to `E3_attn_stable` (`54` neural/hybrid series); and (4) all Q59 counterfactuals are reported as empirical model-response diagnostics rather than causal proof. See [`INDEPENDENT_REVIEW.md`](INDEPENDENT_REVIEW.md).

**Branch:** `10-evaluation-corrections`  
**Parent branch:** `09-final-evaluation` (`1e795bf`)  
**Scope:** Independent correctness audit and remediation of the Branch 01–09 evaluation pipeline without introducing new model architectures or overwriting historical `docs/research/results/01..09/` artifacts. All corrected outputs are stored under `docs/research/results/10-evaluation-corrections/`.

---

## Executive Summary of Corrections

An independent audit of Branches 01–09 identified four major correctness issues and six secondary methodological or reporting risks. All issues were fixed in code, re-executed against the live IMDb PostgreSQL 16.8 database and frozen 3-seed checkpoints, and protected by 15 new regression tests (`tests/test_evaluation_corrections.py`):

1. **JOB-light Query #59 predicate substitution bug (Critical):** `lca/research/branch09_final.py` manually wrote `t.production_year > 2000 AND t.production_year < 2005` in single-table selectivity queries, 1–3 join chain queries, and four predicate-removal counterfactuals, even though line 59 of `workloads/job-light.sql` actually contains `t.production_year > 2010`. Fixed programmatically via `lca/research/counterfactuals.py` with strict preservation assertions.
   - `title` true selectivity changed from `0.1082` (`273,528`) → **`0.1549` (`391,666`)** (now matching sample selectivity `155/1,000 = 0.155`).
   - Incremental join chain changed from `10 → 277 (×27.7) → 1,752 (×6.32) → 191,935 (×109.55)` → **`37 → 430 (×11.62) → 2,967 (×6.90) → 191,935 (×64.69)`**.
   - True overall cross-table correlation multiplier changed from `1.648×` → **`1.151×`** (almost uncorrelated overall; `t ⋈ mc` alone has a `2.41×` positive correlation).
   - Counterfactual predictions changed by up to **65×** (`E11` on `drop_mk_table_3joins`: `1.0 → 65.0`; `E8`: `7.0 → 276.0`; `E11` on `drop_mi_info_type_id`: `46.0 → 2,003.0`).
   - Attention token count corrected from a misstated **`14 tokens` (`Uniform 1/14`)** in prose and plot labels to the true **`13 tokens` (`Uniform 1/13 = 0.0769`)**, extended to all 3 seeds, and explicitly qualified as **observational diagnostics (not proof of causality)**.
2. **Broken statistical significance test (`paired_bootstrap_comparison`) & metric mismatch (Critical):**
   - `lca/research/metrics.py` previously computed `2 * min(mean(diffs < 0), mean(diffs > 0))`, returning **`p = 0.0`** for two identical arrays (e.g., `[1, 2, 5, 13, 144]` vs `[1, 2, 5, 13, 144]`).
   - Branch 09's Table 9.5 computed P95 ratios on **per-query 3-seed geometric-mean Q-errors** rather than the headline table's **3-seed mean of per-seed P95**, causing ratio discrepancies (e.g., `E12/E12b` P95 ratio reported as `1.137` vs headline `62.39/52.24 = 1.194`), used only `B = 2,000` resamples without finite-resampling correction, applied no multiple-comparison adjustment, and used `ddof=0` population standard deviation across 3 seeds.
   - Replaced with query-clustered multi-seed bootstrap CIs ($B = 10{,}000$, fixed seed `42`, unit of observation = query) and paired query-level sign-flip permutation tests ($R = 10{,}000$, Phipson-Smyth `(1 + k)/(R + 1)` floor `0.0001`, exact tie handling, exact order-swap invariance, Holm-Bonferroni & Benjamini-Hochberg adjustments, and Cohen's $d_z$ effect sizes), aligned directly to `seed_mean_of_metrics` while reporting `per_query_seed_geomean` separately.
   - **Unsupported claims removed:** Stratified tests on `independent_test` show that `E12` (Combined Attention) does **not** achieve statistically significant P95 improvement over `E12b` (Combined MSCN) on 3-join queries (`30.3` vs `32.4`, `p = 0.633`, `p_Holm = 1.000`) or 4-join queries (`184.4` vs `215.4`, `p = 0.393`, `p_Holm = 1.000`), while `E12b` significantly outperforms `E12` on 4-join geometric mean (`24.15` vs `28.97`, `p = 0.0001`, `p_Holm = 0.0004`).
3. **Test set history correction (Important):** Branch 09 stated that `independent_test` and `independent_test_zero` were "unsealed for the first and only time". In reality, Branch 01 (`cb70e51`) had already evaluated `postgres`, `mscn_s1`, and `attn_s1` on both workloads and saved those summaries in `docs/research/results/01-benchmark-corrections/summary.json`. Branches 02–08 never accessed `independent_test*`. Full provenance is documented honestly below.
4. **PostgreSQL EXPLAIN cache invalidation & runtime benchmark fixes:** Upgraded `pg_cache/*.json` from query-ID-only v1 to metadata-validated v2 (validating canonical SQL, explain SQL, workload SHA-256 fingerprint, PostgreSQL server version, planner GUCs, and IMDb catalog statistics) with `0` drift across all `7,057` queries. Fixed 4 runtime benchmark bugs (uniform warmup across all families, moved in-loop import out of timing, per-query `E3` timings for `E5`, and directly benchmarked `E10b_mscn_matched_residual`).

---

## 1. JOB-light Query #59 Failure Analysis — Before vs. After

### 1.1 Root Cause of the Error

Line 59 of `workloads/job-light.sql` (0-based index `58`, `query_id = job-light_0059`, exact ground-truth cardinality `191,935`) is:

```sql
SELECT COUNT(*)
FROM title t, movie_info mi, movie_companies mc, cast_info ci, movie_keyword mk
WHERE t.id=mi.movie_id AND t.id=mc.movie_id AND t.id=ci.movie_id AND t.id=mk.movie_id
  AND ci.role_id=2 AND mi.info_type_id=16 AND t.production_year>2010 AND mc.company_id=22956;
```

In `lca/research/branch09_final.py` (prior to Branch 10), lines 584, 601–603, and 668–692 manually substituted `t.production_year > 2000 AND t.production_year < 2005` (which actually appears in JOB-light Query #69, not #59). The same wrong predicate was also echoed in `docs/research/08-combined-model.md` (Section 10) and `docs/research/09-final-evaluation.md` (Section 10.1).

**Fix:** Created `lca/research/counterfactuals.py` to derive all single-table queries, incremental star-join chains, and leave-one-out predicate/table counterfactuals programmatically from `parse_sql(q59_sql)`. Every counterfactual passes `validate_counterfactual_preservation(...)`, which canonicalizes the query and raises `AssertionError` if any non-target predicate, table, or join is altered or substituted.

### 1.2 Single-Table Selectivities, Join Chain, and Cross-Table Correlation (Before vs. After)

| Quantity | Branch 09 (Wrong `2000 < year < 2005`) | Branch 10 (Corrected `year > 2010`) | Change / Interpretation |
|---|---:|---:|---|
| `title` filtered rows / total (`2,528,312`) | `273,528` (`0.1082`) | **`391,666` (`0.1549`)** | **+43.2%**; now matches 1k/10k/100k sample selectivity (`0.155 / 0.1503 / 0.1532`) |
| `movie_info` (`mi.info_type_id=16`) | `3,036,719 / 14,835,720` (`0.2047`) | `3,036,719 / 14,835,720` (`0.2047`) | Unchanged |
| `movie_companies` (`mc.company_id=22956`) | `99 / 2,609,129` (`3.794e-5`) | `99 / 2,609,129` (`3.794e-5`) | Unchanged (`0/1k`, `1/10k`, `5/100k`) |
| `cast_info` (`ci.role_id=2`) | `7,451,973 / 36,244,344` (`0.2056`) | `7,451,973 / 36,244,344` (`0.2056`) | Unchanged |
| `movie_keyword` (unfiltered) | `4,523,930 / 4,523,930` (`1.0000`) | `4,523,930 / 4,523,930` (`1.0000`) | Unchanged (tier display fixed to `1k/1k`, `10k/10k`, `100k/100k`) |
| Step 1: `t ⋈ mc` | `10` | **`37`** | **3.7× larger**; `t ⋈ mc` correlation = `37 / (99 × 0.1549) = 2.41×` |
| Step 2: `t ⋈ mc ⋈ mi` (multiplier) | `277` (`×27.70`) | **`430` (`×11.62`)** | Multiplier was overstated 2.4× |
| Step 3: `t ⋈ mc ⋈ mi ⋈ ci` (multiplier) | `1,752` (`×6.32`) | **`2,967` (`×6.90`)** | 3-join ground truth is `2,967`, not `1,752` |
| Step 4: Full 5-way `⋈ mk` (multiplier) | `191,935` (`×109.55` *mixed SQL!*) | **`191,935` (`×64.69`)** | `109.55×` was an artifact of dividing `year>2010` full count by `2000<year<2005` 3-join count! |
| Exact unfiltered 5-way star join | `674,076,224,290` | `674,076,224,290` | Unchanged (pairwise heuristic = `6.49B`, `103.9×` below exact) |
| Exact unfiltered × true selectivities | `116,451.95` | **`166,748.09`** | **+43.2%** |
| **True cross-table correlation factor** | `1.6482×` | **`1.1510×`** | Overall query is nearly uncorrelated given exact 5-way fanout (`+15.1%`) |

### 1.3 Programmatic Predicate-Removal Counterfactuals (Before vs. After, Seed 1 + Exact Ground Truth)

All counterfactuals below remove **only** the listed predicate/table while preserving `t.production_year > 2010` and every other predicate verbatim (`docs/research/results/10-evaluation-corrections/q59_corrected_failure_analysis.json`):

| Counterfactual | Exact PG Actual | PG `E0` | `E3` Attn (Old → **New**) | `E4` Pairwise (Old → **New**) | `E8` Attn+Adp (Old → **New**) | `E11` Attn+Res (Old → **New**, log res) | `E12` Comb-Attn (Old → **New**, log res) | `E12b` Comb-MSCN (Old → **New**, log res) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_query` | `191,935` | `106` | `42` → **`42`** | `21,271` → **`21,271`** | `486` → **`486`** | `180` → **`180`** (`-4.77`) | `153` → **`153`** (`-3.32`) | `703` → **`703`** (`-1.80`) |
| `drop_mc_company_id` | `1,352,809,555` | `2,726,390` | `7.10M` → **`5.48M`** | `30.74M` → **`42.54M`** | `6.19M` → **`4.76M`** | `29.60M` → **`15.26M`** (`-1.03`) | `34.81M` → **`20.45M`** (`-0.73`) | `38.36M` → **`21.39M`** (`-0.69`) |
| `drop_ci_role_id` | `3,075,560` | `514` | `222` → **`225`** | `70,828` → **`98,021`** | `1,450` → **`2,568`** | `66` → **`2,416`** (`-3.70`, **36.6×**) | `1,551` → **`1,641`** (`-2.48`) | `10,352` → **`5,527`** (`-1.27`) |
| `drop_mi_info_type_id` | `683,030` | `526` | `167` → **`235`** | `78,819` → **`109,080`** | `889` → **`2,095`** | `46` → **`2,003`** (`-4.00`, **43.5×**) | `800` → **`1,497`** (`-2.68`) | `3,826` → **`2,606`** (`-2.13`) |
| `drop_t_production_year` | `1,135,407` | `696` | `272` → **`272`** | `137,229` → **`137,229`** | `2,766` → **`2,766`** | `71` → **`71`** (`-7.57`) | `616` → **`616`** (`-3.80`) | `4,887` → **`4,887`** (`-1.73`) |
| `drop_mk_table_3joins` | `2,967` | `59` | `4` → **`9`** | `2,352` → **`3,255`** | `7` → **`276`** (**39.4×**) | `1` → **`65`** (`-3.92`, **65.0×**) | `16` → **`90`** (`-1.98`, **5.6×**) | `69` → **`120`** (`-1.69`) |

*(Note: `drop_t_production_year` and `full_query` were unaffected because `full_query` used `q59_sql` and `drop_t_production_year` omitted `t.production_year` entirely; the other four counterfactuals were severely corrupted by the wrong range predicate.)*

### 1.4 Attention Token Count & Observational Attention Distributions (3 Seeds)

- **Corrected token count:** JOB-light #59 has **`5` tables + `4` predicates + `4` joins = `13` tokens** (`Uniform = 1/13 = 0.0769`), NOT `14` tokens (`1/14 = 0.0714`) as misstated in Branch 09 prose and `fig_09_job_light_q59_analysis`.
- **Multi-seed observational incoming attention weights (mean ± sample std across seeds 1, 2, 3):**

| Model | `T:mc` Received Mass (3-seed mean ± sd) | `P:mc.company_id=22956` Received Mass | Combined `mc` Mass | 3-Seed Mean Prediction (Actual `191,935`) |
|---|---:|---:|---:|---:|
| `E3_attn_stable` | `0.4799 ± 0.0659` *(s1: 0.5462, s2: 0.4792, s3: 0.4144)* | `0.2136 ± 0.0352` | `0.6935` | `41.3` |
| `E9_attn_relbias` | `0.4555 ± 0.0044` | `0.1498 ± 0.0261` | `0.6053` | `83.0` |
| `E9b_attn_relmask` | `0.1323 ± 0.0613` | `0.0809 ± 0.0372` | `0.2131` | `363.0` |
| `E11_attn_residual` | `0.2866 ± 0.0595` | `0.2028 ± 0.0666` | `0.4894` | `100.7` |
| `E12_comb_attn` | `0.4645 ± 0.0274` | `0.1086 ± 0.0185` | `0.5731` | `155.0` |

### 1.5 Re-Evaluation of Q59 Conclusions (What Holds vs. What Changes)

- **Retained conclusions:**
  1. Dropping `mc.company_id = 22956` causes a ~`130,000×` prediction jump in `E3` (`42 → 5.48M`; 3-seed mean `41.3 → 5.15M`), confirming via direct counterfactual intervention that the unseen `mc.company_id = 22956` equality filter + empty 1k bitmap drives the extreme underestimation.
  2. Pairwise unfiltered join fanout underestimates the exact 5-way join by `103.9×` (`6.49B` vs `674.1B`), explaining why statistical and residual models still underpredict even after adaptive sampling resolves `mc` (`1/10,000`, `5/100,000`).
  3. Architectural interventions (`E9b` hard masking raising 3-seed mean prediction `41.3 → 363.0`, and DeepSets `E12b` reaching `522.0` vs Attention `E12` `155.0`) provide interventional evidence that cross-token attention exacerbates empty-bitmap suppression on this query.
- **Corrected / Retracted conclusions:**
  1. **Attention weights are NOT proof of causality:** Branch 09's statement that attention extraction *"proved"* attention hijacking is retracted. High incoming attention on `T:mc` (`48.0%` 3-seed mean across 13 tokens) is an observational diagnostic consistent with — but not by itself proof of — the causal mechanism.
  2. **Branch 09's apparent collapse of `E11` to `1` on `drop_mk` and `46–66` on `drop_mi/drop_ci` was a bug artifact** caused by the spurious `2000 < year < 2005` range predicate. Under the real query, `E11` predicts `65`, `2,003`, and `2,416` respectively.
  3. **Fanout and correlation magnitudes revised:** `mk` adds a **`64.7×`** multiplier (not `109.6×`), and total cross-table correlation is only **`1.15×`** (not `1.65×`).

![Corrected JOB-light #59 join chain and 13-token observational attention mass](results/10-evaluation-corrections/figures/fig_10_job_light_q59_corrected.png)

---

## 2. Statistical Significance Corrections — Before vs. After

### 2.1 Bugs Found and Fixed in `lca/research/metrics.py`

1. **Identical-array `p = 0.0` bug:** Previously, `p_two_sided = min(1.0, 2.0 * min(mean(diffs < 0), mean(diffs > 0)))` returned `0.0` whenever `diffs == 0` everywhere (e.g., `a = b = [1, 2, 5, 13, 144]`). Fixed via paired query-level sign-flip permutation testing with Phipson-Smyth (2010) correction $p = (1 + \sum_{r=1}^R \mathbb{I}[|T_r| \ge |T_{\text{obs}}| - \text{tol}]) / (R + 1)$, which returns exact **`p = 1.0`** for identical/constant-equal arrays and enforces floor `1 / (R + 1) = 0.0001` at `R = 10,000`.
2. **Statistical quantity mismatch (Headline vs. Paired CIs):** Branch 09's headline tables reported the **3-seed mean of per-seed P95**, whereas Table 9.5 bootstrapped the **P95 of per-query 3-seed geometric-mean Q-errors**. Because collapsing seeds per query smooths variance, Table 9.5 reported systematically different P95 ratios (e.g., `E12/E12b = 1.137` instead of headline `62.39/52.24 = 1.1944`). Fixed by keeping each query's 3-seed vector together as one paired cluster (`unit_of_observation = "query"`, `n_queries = 1,000`, never `3,000`), targeting `seed_mean_of_metrics` directly as the primary quantity, and reporting `per_query_seed_geomean` separately.
3. **Resampling count, multiple comparisons, effect sizes, and `ddof=1`:** Increased resamples from `2,000` to **`B = 10,000` bootstrap + `R = 10,000` permutations** (fixed seed `42`), added Holm-Bonferroni (`p_Holm`) and Benjamini-Hochberg (`p_BH`) adjustments across each comparison family, added Cohen's $d_z$ on paired per-query log-Q-errors and net win advantage, and switched `aggregate_seed_dicts` to unbiased sample standard deviation (`ddof = 1`, increasing 3-seed stds by $\sqrt{3/2} \approx 1.225\times$ while preserving `std_ddof0` for traceability).

### 2.2 `independent_test` ($n = 1{,}000$, 22-Pair Family) — Before vs. After

| Pair ($A$ vs. $B$) | Cohen's $d_z$ | Geo Ratio [95% CI] | Geo $p_{\text{perm}}$ / $p_{\text{Holm}}$ *(Old $p$)* | Headline P95 Ratio [95% CI] *(Old PQ Ratio)* | P95 $p_{\text{perm}}$ / $p_{\text{Holm}}$ *(Old $p$)* |
|---|---:|---|---|---|---:|
| `E12b` vs `E0_postgres` | `-0.574` | `0.3838` [0.345, 0.426] | `0.0001` / **`0.0022`** *(0.0000)* | **`0.0511`** [0.038, 0.080] *(0.050)* | `0.0001` / **`0.0022`** *(0.0000)* |
| `E12b` vs `E3_attn_stable` | `-0.438` | `0.6263` [0.585, 0.669] | `0.0001` / **`0.0022`** *(0.0000)* | **`0.1521`** [0.120, 0.210] *(0.141)* | `0.0001` / **`0.0022`** *(0.0000)* |
| `E12b` vs `E5_stat_hybrid` | `-0.160` | `0.8606` [0.812, 0.911] | `0.0001` / **`0.0022`** *(0.0000)* | **`0.6077`** [0.486, 0.790] *(0.587)* | `0.0001` / **`0.0022`** *(0.0030)* |
| `E12b` vs `E10b_mscn_res` | `-0.151` | `0.9090` [0.874, 0.944] | `0.0001` / **`0.0022`** *(0.0000)* | `0.8560` [0.717, 0.964] *(0.809)* | `0.0138` / `0.0618` *(0.0440)* |
| `E12b` vs `E11_attn_res` | `-0.179` | `0.8882` [0.853, 0.924] | `0.0001` / **`0.0022`** *(0.0000)* | **`0.7524`** [0.637, 0.878] *(0.768)* | `0.0008` / **`0.0072`** *(0.0280)* |
| `E12` vs `E0_postgres` | `-0.556` | `0.4041` [0.365, 0.448] | `0.0001` / **`0.0022`** *(0.0000)* | **`0.0610`** [0.045, 0.097] *(0.057)* | `0.0001` / **`0.0022`** *(0.0000)* |
| `E12` vs `E3_attn_stable` | `-0.406` | `0.6594` [0.618, 0.703] | `0.0001` / **`0.0022`** *(0.0000)* | **`0.1817`** [0.147, 0.252] *(0.161)* | `0.0001` / **`0.0022`** *(0.0000)* |
| `E12` vs `E5_stat_hybrid` | `-0.108` | `0.9061` [0.856, 0.958] | `0.0007` / **`0.0028`** *(0.0040)* | `0.7258` [0.589, 0.960] *(0.668)* | `0.0117` / `0.0618` *(0.0140)* |
| `E12` vs `E11_attn_res` | `-0.112` | `0.9351` [0.900, 0.970] | `0.0004` / **`0.0022`** *(0.0000)* | `0.8987` [0.787, 1.045] *(0.874)* | `0.1498` / `0.1498` *(0.3330)* |
| `E12` vs `E12c_comb_all5` | `-0.134` | `0.9627` [0.946, 0.980] | `0.0001` / **`0.0022`** *(0.0000)* | **`0.8510`** [0.778, 0.981] *(0.787)* | `0.0023` / **`0.0184`** *(0.1040)* |
| `E12` vs `E12b_comb_mscn` | `+0.138` | **`1.0528`** [1.029, 1.078] | `0.0001` / **`0.0022`** *(0.0000)* | `1.1944` [1.048, 1.411] *(1.137)* | `0.0103` / `0.0618` *(0.0960)* |
| `E11` vs `E5_stat_hybrid` | `-0.040` | `0.9690` [0.922, 1.017] | `0.2103` / `0.4206` *(0.1950)* | `0.8076` [0.655, 1.031] *(0.764)* | `0.0387` / `0.1161` *(0.0400)* |
| `E11` vs `E10b_mscn_res` | `+0.054` | `1.0234` [0.997, 1.050] | `0.0863` / `0.2589` *(0.0850)* | `1.1377` [0.966, 1.298] *(1.053)* | `0.0501` / `0.1161` *(0.6900)* |
| `E3_attn` vs `E2_mscn_m` | `+0.011` | `1.0052` [0.977, 1.035] | `0.7330` / `0.7330` *(0.7290)* | **`1.2229`** [1.050, 1.458] *(1.265)* | `0.0062` / **`0.0434`** *(0.0500)* |

### 2.3 Key Stratified & Zero-Cardinality Paired Tests (`independent_test` & `independent_test_zero`)

| Stratum ($n$) | Comparison | Geo Ratio [95% CI] ($p_{\text{perm}}$ / $p_{\text{Holm}}$) | P95 Ratio [95% CI] ($p_{\text{perm}}$ / $p_{\text{Holm}}$) | Verdict |
|---|---|---|---:|---|
| 3-join (`200`) | `E12` vs `E12b` | `1.046` [0.977, 1.119] (`0.205` / `0.820`) | `0.934` [0.622, 1.520] (`0.633` / `1.000`) | **No significant difference** (prior claim of `E12` 3-join P95 advantage unsupported) |
| 4-join (`200`) | `E12` vs `E12b` | **`1.199`** [1.119, 1.287] (`0.0001` / **`0.0004`**) | `0.856` [0.658, 1.638] (`0.393` / `1.000`) | **`E12b` beats `E12` on Geo**; P95 difference is **not significant** |
| 3+4-join (`400`) | `E12` vs `E12b` | **`1.120`** [1.066, 1.175] (`0.0001` / **`0.0003`**) | `1.208` [0.894, 1.534] (`0.146` / `0.146`) | **`E12b` beats `E12` on Geo**; combined 3–4j P95 favors `E12b` (`100.7` vs `121.6`) |
| `>460.5M` (`135`) | `E12b` vs `E3` | **`0.120`** [0.105, 0.137] (`0.0001` / **`0.0005`**) | **`0.024`** [0.021, 0.057] (`0.0001` / **`0.0005`**) | Massive extrapolation improvement (`d_z = -2.724`) |
| `>460.5M` (`135`) | `E12b` vs `E12` | **`0.882`** [0.846, 0.917] (`0.0001` / **`0.0005`**) | `0.767` [0.664, 1.130] (`0.0002` / **`0.0005`**) | **`E12b` significantly beats `E12`** beyond `train_max` |
| Empty 1k (`243`) | `E12b` vs `E10b` | **`0.726`** [0.628, 0.840] (`0.0002` / **`0.0008`**) | `0.746` [0.394, 1.622] (`0.237` / `0.949`) | Adaptive sampling significantly improves empty-1k Geo (P95 CI wide) |
| Empty 1k (`243`) | `E12` vs `E11` | **`0.811`** [0.703, 0.936] (`0.0056` / **`0.0120`**) | `0.837` [0.394, 1.671] (`0.719` / `1.000`) | Adaptive sampling significantly improves empty-1k Geo |
| Zero-card (`50`, shifted) | `E12` vs `E11` | **`0.316`** [0.178, 0.545] (`0.0002` / **`0.0008`**) | **`0.017`** [0.008, 0.030] (`0.0001` / **`0.0006`**) | Adaptive sampling slashes zero-card shifted P95 by **58×** |
| Zero-card (`50`, shifted) | `E12b` vs `E10b` | **`0.299`** [0.161, 0.521] (`0.0002` / **`0.0008`**) | **`0.014`** [0.001, 0.098] (`0.0001` / **`0.0006`**) | Adaptive sampling slashes zero-card shifted P95 by **70×** |
| Zero-card (`50`, shifted) | `E12b` vs `E0` | **`2.930`** [2.153, 4.071] (`0.0001` / **`0.0006`**) | **`10.01`** [4.087, 36.68] (`0.0001` / **`0.0006`**) | PostgreSQL 16 remains significantly stronger on zero-cardinality queries |

### 2.4 Cross-Workload Corrections (`scale` and `job-light` Claims Adjusted After Holm Correction)

- On `scale` clean ($n = 319$), `E3_attn_stable` vs `E2_mscn_matched` Geo-mean (`ratio = 0.9620`, raw $p = 0.0295$) is **no longer significant after 22-pair Holm-Bonferroni correction (`p_Holm = 0.2360`)**.
- On `job-light` clean ($n = 60$), `E12b` vs `E3` Geo-mean (`ratio = 0.7842`) shifts from old `p = 0.0490` to raw `p = 0.0524` (`p_Holm = 0.6287`); with only 60 queries and heavy Q59 leverage, `job-light` lacks power for fine-grained model rankings, though `E12` vs `E12c` remains significant (`ratio = 0.9251`, $p = 0.0006$, $p_{\text{Holm}} = 0.0120$).
- On `synthetic` ($n = 5{,}000$), `E3_attn_stable` still significantly outperforms `E2_mscn_matched` (`Geo 0.9574`, $p_{\text{Holm}} = 0.0022$), while `E12` and `E12b` are statistically indistinguishable (`Geo 0.9993`, $p = 0.7703$).

![Corrected paired ratios and 95% confidence intervals on independent_test](results/10-evaluation-corrections/figures/fig_10_corrected_paired_cis.png)

---

## 3. Honest Test Set History and Contamination Audit

Auditing every branch script (`lca/research/branch01..09*.py`), every result directory (`docs/research/results/01..09/`), and every run directory (`db_artifacts/research_runs/01..09/`) establishes the exact provenance and access history of every workload:

| Workload | Generated On / Source | Query Count | Frozen SHA-256 Fingerprint | Branches That Evaluated It | Used For Model Selection / Tuning? | Contamination Risk Assessment |
|---|---|---:|---|---|---|---|
| `synthetic` | Kipf et al. (2019), initial commit | `5,000` | `8d663893a70eac40...` | All (`01`–`09`) | Reported as ID reference | 0 overlap with `train[:90k]`/`val[90k:]` |
| `scale` | Kipf et al. (2019), initial commit | `500` (`319` clean) | `da2f2536c3ea034d...` | All (`01`–`09`) | Reported (clean + orig) | **181/500 overlap with `train[:90k]`** (filtered in clean split) |
| `job-light` | Kipf et al. (2019), initial commit | `70` (`60` clean) | `9a01a1a5b3c7fbf0...` | All (`01`–`09`) | Reported (clean + orig) | **10/70 overlap with `train[:90k]`** (filtered in clean split) |
| `legacy_unseen` | `lca_db_integration` (`4af1fbf`) | `162` (`150` pos + `12` zero; `143` clean pos) | `69ee4f2dbb0ff0a8...` | `lca_db_integration`, `01` | No | **Estimator-biased (`pg_est <= 150M`)** + **7/150 overlap with `train[:90k]`** + 1 internal duplicate |
| `independent_dev` | `01-benchmark-corrections` (`cb70e51`, `2026-12-19T18:37:58Z`) | `250` (pos) | `928990cb81c4cdd1...` | `01`–`09` | **Yes** (loss, $\tau$, ablations, combined selection) | Designated development set; 0 overlap with train/val |
| `independent_dev_zero` | `01-benchmark-corrections` (`cb70e51`) | `25` (zero) | `cc28f2f5bb97c19e...` | `01`–`09` | Reported alongside dev | Designated zero-card dev set |
| **`independent_test`** | `01-benchmark-corrections` (`cb70e51`, `2026-12-19T18:37:58Z`) | `1,000` (pos) | `d759a46951a942fc...` | **`01` (`postgres`, `mscn_s1`, `attn_s1`)** and **`09` (all 21 estimators × 3 seeds)**; **NOT accessed in `02`–`08`** | **No automated tuning/selection**, *but* baseline numbers were written to `docs/research/results/01-benchmark-corrections/summary.json` | **Protocol breach of "first and only unsealing" claim.** Branch 01 evaluated 3 legacy baselines on it (`postgres` P95 `1,022.7`, `mscn_s1` `282.8`, `attn_s1` `366.6`), creating indirect human-awareness risk. Must be described honestly as a baseline-checked holdout, NOT a never-touched test set; fresh confirmation in Branch 14 is required. |
| **`independent_test_zero`** | `01-benchmark-corrections` (`cb70e51`) | `50` (zero) | `24629deb4c17656f...` | **`01` (`postgres`, `mscn_s1`, `attn_s1`)** and **`09` (all 21)**; **NOT accessed in `02`–`08`** | No automated tuning/selection | Same Branch 01 baseline-access disclosure applies. |

---

## 4. Full 10-Point Pipeline Correctness Audit

All checks were executed programmatically and archived in `docs/research/results/10-evaluation-corrections/pipeline_audit.json`:

| # | Risk Category | Finding | Severity | Correction Implemented |
|---|---|---|---|---|
| 1 | **Train / Val / Test Leakage** | (a) `independent_test*` was evaluated by 3 baselines on Branch 01 (contradicting Branch 09's "first and only" claim). (b) `_build_schema()` in `lca/data.py` & `lca/research/runner.py` read all `100,000` rows of `data/train.csv` rather than `[:90,000]`; programmatic verification confirms `min_val` (`0.0`), `max_val` (`ln(460,456,073)` at row index `421 < 90,000`), and all 4 vocab dicts are **100% identical** between `train[:90k]` and `train[:100k]` (zero numerical leakage). All normalizers (`StructuralNormalizer`, `AdaptiveNormalizer`, `StatContextNormalizer`) and `JoinStatistics` were fit strictly on `train[:90k]`. | Medium (history) / Low (schema) | Documented test set history honestly; Branch 14 generates a fresh, pre-registered confirmation benchmark. |
| 2 | **SQL Cardinality Extraction** | `parse_sql`, `_grouped_star_count_sql`, and `GroupedStarCountCache` verified exact against PostgreSQL. IMDb child tables have `0` NULL `movie_id`s and all `movie_id`s lie within `[1, 2,526,430] ⊂ [1, 2,528,312]`. However, `GroupedStarCountCache._get_child_counts` lacked an explicit `movie_id IS NOT NULL` / bounds guard. | Low | Added explicit `movie_id IS NOT NULL` filter and bounds check in `lca/research/workloads.py`. |
| 3 | **PostgreSQL EXPLAIN Cache Invalidation** | `make_postgres_estimator` keyed caches only by `query_id` with no SQL, workload fingerprint, or DB metadata validation. | High (silent staleness risk) | Upgraded to v2 cache validating `cache_format_version == 2`, `workload_fingerprint`, `db_metadata_digest` (PG version, 9 planner GUCs, `reltuples`/`relpages`/`last_analyze` across all 6 tables), plus per-entry `canonical_sql`, `canonical_hash`, and `explain_sql`. Migrated all 8 caches (`7,057` queries) with **`0` estimate drift**. Added 6 unit tests. |
| 4 | **Query-to-Prediction Alignment** | Verified `0` SQL-vs-CSV canonical mismatches across `synthetic` (`5,000`), `scale` (`500`), `job-light` (`70`) and `0` `query_id`/`actual` alignment mismatches across all 7 workloads × 3 seeds in Branch 09 JSONLs. Only misalignment was the manual Q59 predicate substitution bug. | Critical (Q59 only) | Fixed via `lca/research/counterfactuals.py` + regression tests. |
| 5 | **Sample Bitmap Consistency** | Verified `0` bit mismatches between disk `.bitmaps` (`seed42` datasets & research workloads) and dynamic `generate_bitmaps_for_parsed(store)` across all 7 workloads; `NestedSampleStore` prefix `[0:1000]` verified bit-for-bit identical. Fixed misleading display of `movie_keyword` count `1000` under `10000`/`100000` tiers in Q59 report. | Low (display) | Fixed tier display to report explicit `(matches, sample_size)` per tier. |
| 6 | **Multi-Seed Aggregation** | (a) `aggregate_seed_dicts` used population std (`ddof=0`) instead of unbiased sample std (`ddof=1`) across `n=3` seeds (understating std by `18.35%`). (b) Paired bootstrap targeted `per_query_seed_geomean` instead of headline `seed_mean_of_metrics`. | High | Switched `aggregate_seed_dicts` default to `ddof=1` (preserving `std_ddof0` for comparison); aligned primary paired comparisons directly to `seed_mean_of_metrics`. |
| 7 | **Zero-Cardinality Handling** | `compute_qerror(pred, 0)` cleanly returns `(None, max(pred, 1))`, isolating zero-card queries from standard Q-error. Documented explicitly that `signed_log_error(pred, 0)` shifts actual to `1.0` (`= ln(shifted_qerror)`) and `error_direction(pred, 0)` always reports `"over"` because all estimators floor predictions at `1.0`. Noted `legacy_unseen` has `150` pos + `12` zero (`162` total). | Low (documentation) | Documented conventions explicitly in `metrics.py` and reports. |
| 8 | **Runtime Measurement Consistency** | Found 4 bugs in `branch09_final.py` Phase C: (i) only `fam=="base"` ran CPU warmup; (ii) `from lca.research.combined import encode_combined_batch` sat inside the timed loop; (iii) `E5_stat_hybrid` substituted `E3`'s global scalar `mean_ms` instead of per-query `E3` timings; (iv) `E10b` (`1.21M` params) was never timed and `RESEARCH_SUMMARY.md` substituted `E10` (`667k` params). | Medium | Fixed all 4 bugs and reran runtime benchmark (`runtime_benchmark_corrected.json`; Section 5 below). |
| 9 | **Parameter Counts** | Verified `0` mismatches across all `54` checkpoints (`18 neural estimators × 3 seeds`) between reported parameter counts, checkpoint `params`, and exact `sum(t.numel() for t in model_state.values())`. Clarified non-trainable metadata (`21` exact `JoinStatistics` integers, z-score normalizer vectors, `0.23 MB` 1k or `22.80 MB` 100k materialized samples). | Verified OK | Documented trainable vs. non-trainable state explicitly. |
| 10 | **Unsupported Conclusions** | Removed/retracted: (a) attention weights as "proof" of Q59 causality; (b) `independent_test` "first and only unsealing"; (c) `p < 0.0001` from broken bootstrap; (d) `E12` standalone 3-join/4-join P95 superiority claim (actually $p = 0.633$ and $p = 0.393$); (e) "Primary Production Recommendation" framing (no optimizer integration / plan execution experiment performed). | High | Qualified all claims strictly to measured evidence; updated in final reports (Branch 14). |

---

## 5. Corrected Runtime Benchmark — Before vs. After

Measured on the same 200 stratified `independent_test` queries (40 per join count `0..4`) on warm CPU with uniform warmup across every model family, no in-loop imports, per-query `E3` timings for `E5`, and direct measurement of `E10b_mscn_matched_residual` (`docs/research/results/10-evaluation-corrections/runtime_benchmark_corrected.json`):

| Estimator | Branch 09 No-Parse (med ms) | **Branch 10 No-Parse (med / P95 ms)** | Branch 09 E2E (med ms) | **Branch 10 E2E (med ms)** | Notes |
|---|---:|---:|---:|---:|---|
| **E0** PostgreSQL `EXPLAIN` | `0.28` *(plan)* | `0.32` *(plan)* | `0.51` *(wall)* | `0.55` *(wall)* | Live PG 16.8 (`n=200`) |
| **E4** Stat Pairwise | `0.064` | **`0.060` / `0.079`** | `1.325` | **`1.244`** | No NN |
| **E1** MSCN-stable | `0.506` | **`0.417` / `0.542`** | `1.763` | **`1.650`** | Warmed |
| **E2** MSCN-matched | `0.550` | **`0.517` / `0.585`** | `1.821` | **`1.694`** | Warmed |
| **E3** Attn-stable | `0.864` | **`0.778` / `0.942`** | `2.139` | **`1.971`** | Warmed |
| **E5** Stat Hybrid | `0.842` *(mean subst.)* | **`0.732` / `0.927`** | `1.855` | **`1.674`** | Fixed per-query `E3` timing |
| **E7** Attn + struct | `1.186` | **`1.192` / `1.368`** | `2.428` | **`2.360`** | Added warmup |
| **E8** Attn + adaptive | `0.911` | **`0.952` / `1.170`** | `2.192` | **`2.159`** | Added warmup |
| **E9** RelAttn (bias) | `1.057` | **`1.018` / `1.178`** | `2.344` | **`2.205`** | Added warmup |
| **E10** MSCN + residual | `0.585` | **`0.518` / `0.662`** | `1.883` | **`1.740`** | Added warmup |
| **E10b** MSCN-M + residual | *Not measured (`E10` subst.)* | **`0.634` / `0.710`** | *Not measured* | **`1.815`** | **Directly measured** (`1.21M` params) |
| **E11** Attn + residual | `0.910` | **`1.000` / `1.329`** | `2.158` | **`2.196`** | Added warmup |
| **E12** Comb-Attn | `0.987` | **`1.030` / `1.250`** | `2.279` | **`2.199`** | Added warmup + removed in-loop import |
| **E12b** Comb-MSCN | `0.711` | **`0.711` / `0.961`** | `1.981` | **`1.917`** | Added warmup + removed in-loop import (**31% faster** no-parse than `E12`) |
| **E12c** Comb-All-5 | `1.482` | **`1.503` / `1.754`** | `2.780` | **`2.674`** | Added warmup + removed in-loop import |

*(Actual PostgreSQL native SQL execution on 50 stratified test queries with 10 s timeout: `38/50` completed, `12/50` timed out, `0` errors, completed median `164.0 ms`. Reflects PostgreSQL's native plans only; no execution speedup under learned estimates is claimed.)*

---

## 6. Seed Standard Deviation Correction (`ddof=1` vs `ddof=0`)

Representative `independent_test` (`n = 1,000`, 3 seeds) standard deviations before (`ddof=0`) vs. after (`ddof=1`, unbiased sample std):

| Estimator | Geo-Mean (`ddof=0` → **`ddof=1`**) | P95 (`ddof=0` → **`ddof=1`**) |
|---|---:|---:|
| `E1_mscn_stable` | `5.50 ± 0.04` → **`5.50 ± 0.05`** | `302.78 ± 6.14` → **`302.78 ± 7.52`** |
| `E2_mscn_matched` | `5.29 ± 0.11` → **`5.29 ± 0.14`** | `280.80 ± 21.03` → **`280.80 ± 25.76`** |
| `E3_attn_stable` | `5.32 ± 0.07` → **`5.32 ± 0.08`** | `343.38 ± 32.27` → **`343.38 ± 39.52`** |
| `E10b_mscn_matched_residual` | `3.67 ± 0.05` → **`3.67 ± 0.06`** | `61.02 ± 2.37` → **`61.02 ± 2.90`** |
| `E11_attn_residual` | `3.75 ± 0.09` → **`3.75 ± 0.12`** | `69.42 ± 4.46` → **`69.42 ± 5.46`** |
| `E12_comb_attn` | `3.51 ± 0.06` → **`3.51 ± 0.08`** | `62.39 ± 3.52` → **`62.39 ± 4.31`** |
| `E12b_comb_mscn` | `3.33 ± 0.03` → **`3.33 ± 0.04`** | `52.24 ± 3.69` → **`52.24 ± 4.52`** |
| `E12c_comb_all5` | `3.65 ± 0.12` → **`3.65 ± 0.15`** | `73.31 ± 13.40` → **`73.31 ± 16.41`** |

---

## 7. Reproduction & Verification

```powershell
# Re-run all Branch 10 evaluation corrections, statistical tests, PG cache v2 check, runtime benchmark, and figures
.\.venv\Scripts\python.exe -m lca.research.branch10_corrections

# Run complete test suite including all Branch 10 regression tests
.\.venv\Scripts\pytest.exe tests/ -v
```
