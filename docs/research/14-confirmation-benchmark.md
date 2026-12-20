# Branch 14 — Pre-Registered Fresh Confirmation Benchmark

**Branch:** `14-confirmation-benchmark`  
**Parent Branch:** `11-reproducibility` (`5dedf41da2fcad52244287df21db6b6b71c2993e`)  
**Pre-Registration Commit (before query generation):** `786c31e6521301151ad605c3884b4feec38b3559`  
**Protocol File:** [`research_artifacts/confirmation/protocol.json`](../../research_artifacts/confirmation/protocol.json) (SHA-256: `ffad4a12147d27e12a0fb00cd268407362750a0fa1b2d0fc976052d56af193a3`)  
**Protocol Specification:** [`docs/research/14-confirmation-protocol.md`](14-confirmation-protocol.md)  
**Database:** Live IMDb PostgreSQL 16.8 (`db_metadata_digest`: `eadf876d89a69f9175614f3920fe3537244212cfb3619a76b92865c942cffcbe`)

---

## 1. Executive Summary

To independently test whether the research findings from Branches `01`–`10` replicate on genuinely fresh, never-previously-accessed SQL queries, Branch `14` froze all 21 estimators, hyperparameters, and **51 unique neural checkpoints** in commit `786c31e` **prior to generating a single query**, then generated **2,500 positive-cardinality queries** (`500` per join count `0..4`, seed `202614`) and **250 zero-cardinality queries** (`50` per join count `0..4`, seed `202714`) on the live IMDb PostgreSQL 16.8 database with **zero canonical overlap** against all `106,857` unique canonical queries from the 10 prior training, validation, development, and evaluation workloads.

### Pre-Registered Primary Hypothesis Verdicts (`H1`–`H6`)

All ratios are `Model A / Model B` (`ratio < 1.0` favors `Model A`). Confidence intervals are 95% two-sided query-clustered paired bootstrap CIs (`B = 10,000`, seed `42`), p-values are two-sided paired query-level sign-flip permutation p-values (`R = 10,000`, Phipson–Smyth floor `0.0001`), and `p_Holm (Global)` applies Holm–Bonferroni correction across the `m = 7` pre-registered primary endpoints (`alpha = 0.05`).

| ID | Research Question | Primary Comparison (`A` vs `B`) | Slice (`n`) | Metric | `A` | `B` | Ratio `[95% CI]` | `p_perm` | `p_Holm` (Global) | Cohen's `d_z` | Verdict |
|---|---|---|---:|---|---:|---:|---|---:|---:|---:|---|
| **H1** | Does attention outperform parameter-matched MSCN? | `E3_attn_stable` vs `E2_mscn_matched` | `all_positive` (`2,500`) | `geo_mean` | `5.335` | `5.273` | `1.0119 [0.9930, 1.0311]` | `0.2319` | `0.2319` | `+0.024` | **NOT SUPPORTED** *(no geo benefit; P95 significantly worse for Attention, `1.244×`, `p=0.0001`)* |
| **H2** | Does statistical fanout + residual learning improve generalization beyond `train_max` (`>460.5M`)? | `E11_attn_residual` vs `E3_attn_stable` | `beyond_train_max` (`317`) | `geo_mean` | `21.850` | `160.643` | `0.1360 [0.1252, 0.1479]` | `0.0001` | **`0.0007`** | `-2.617` | **STRONGLY CONFIRMED** *(`7.35×` Geo reduction; `31.3×` P95 reduction)* |
| **H3a** | Does adaptive sampling improve empty-1k-bitmap positive queries? | `E8_attn_adaptive` vs `E3_attn_stable` | `empty_1k_bitmap` (`662`) | `geo_mean` | `4.769` | `6.752` | `0.7064 [0.6518, 0.7648]` | `0.0001` | **`0.0007`** | `-0.331` | **STRONGLY CONFIRMED** *(`29.4%` Geo reduction; `60.3%` P95 reduction)* |
| **H3b** | Does adaptive sampling improve zero-cardinality queries? | `E8_attn_adaptive` vs `E3_attn_stable` | `zero_cardinality_shifted` (`250`) | `geo_mean` | `3.524` | `18.428` | `0.1912 [0.1493, 0.2433]` | `0.0001` | **`0.0007`** | `-0.841` | **STRONGLY CONFIRMED** *(`5.23×` shifted Geo reduction; `71.4×` shifted P95 reduction)* |
| **H4** | Does Combined MSCN (`E12b`) outperform Combined Attention (`E12`) overall? | `E12b_comb_mscn` vs `E12_comb_attn` | `all_positive` (`2,500`) | `geo_mean` | `3.295` | `3.393` | `0.9709 [0.9564, 0.9858]` | `0.0005` | **`0.0015`** | `-0.075` | **CONFIRMED** *(`E12b` better on Geo `p_Holm=0.0015` and P95 `49.74` vs `60.96`, `p=0.0002`)* |
| **H5** | Does Combined Attention (`E12`) achieve better P95 Q-error on 3-join & 4-join queries? | `E12_comb_attn` vs `E12b_comb_mscn` | `joins_3_and_4` (`1,000`) | `p95` | `115.062` | `93.691` | `1.2281 [1.0536, 1.4083]` | `0.0005` | **`0.0015`** | `+0.185` | **CONTRADICTED** *(pooled 3+4-join & 4-join P95 favor `E12b`; 3-join alone inconclusive, `p=0.272`)* |
| **H6** | Does combining all enhancements (`E12c`) beat simpler combined models (`E12b`, `E12`)? | `E12c_comb_all5` vs `E12b_comb_mscn` | `all_positive` (`2,500`) | `geo_mean` | `3.574` | `3.295` | `1.0848 [1.0663, 1.1031]` | `0.0001` | **`0.0007`** | `+0.184` | **CONTRADICTED** *(`E12c` underperforms both `E12b` and `E12` across all tested slices)* |

**Headline Scientific Outcome:** The confirmation benchmark supports **H2, H3, and H4**, does not support **H1**, and contradicts **H5 and H6**. On the 2.5× larger fresh confirmation sample (`n = 500` per join bin, `n = 1,000` pooled), the earlier Branch `09` point-estimate advantage for `E12` on 3-join and 4-join P95 (`n = 200` per bin on `independent_test`) is not reproduced: pooled 3+4-join P95 (`p_Holm = 0.0015`) and 4-join P95 (`p = 0.0003`) statistically favor `E12b`, while the 3-join P95 comparison alone (`37.46` vs `30.45`, `p = 0.272`) remains statistically inconclusive.

---

## 2. Pre-Registration & Fresh Workload Audit

### 2.1 Frozen Asset Verification
Before executing inference, `lca/research/branch14_confirmation.py` cryptographically verified:
- **Protocol integrity:** `protocol.json` SHA-256 `ffad4a12147d27e12a0fb00cd268407362750a0fa1b2d0fc976052d56af193a3` matches pre-registration commit `786c31e`.
- **Checkpoints:** All **51 unique `.pt` checkpoints** (`17` standalone trained architectures × `3` training seeds `{1, 2, 3}`) matched their frozen SHA-256 checksums with `0` mismatches.
- **Samples:** Frozen base 1k sample store (`21221a1d...`) and nested `1k ⊂ 10k ⊂ 100k` sample store (`244e6fbf...`) verified with `0` drift.
- **No model tuning:** Zero weights, hyperparameters, routing thresholds, or selection rules were modified.

### 2.2 Workload Generation, Deduplication, Exact Ground Truth & Rejections
Neither PostgreSQL `EXPLAIN` estimates nor any learned model predictions were queried or used during candidate query generation, acceptance, or rejection.

| Property | `confirmation_pos` | `confirmation_zero` | Reference: `independent_test` |
|---|---:|---:|---:|
| Accepted queries | `2,500` (`500` per join `0..4`) | `250` (`50` per join `0..4`) | `1,000` (`200` per join `0..4`) |
| Generator random seed | `202614` | `202714` | `202602` *(zero split: `202702`)* |
| SHA-256 workload fingerprint | `144a6c91104565fc...952b8fcd` | `adacac6382b14997...ab4754c156` | `d759a46951a942fc...f0600756` |
| Prior canonical signatures excluded | `106,857` (all 10 prior workloads) | `106,857 + 2,500` (`confirmation_pos`) | `train_90k + val_10k + dev` |
| Canonical overlap with any prior workload | **`0`** | **`0`** | `0` |
| Empty 1k bitmap queries | `662` (`26.5%`) | `248` (`99.2%`) | `243` (`24.3%`) |
| Beyond `train_max` (`>460,456,073`) | `317` (`12.7%`: `99` 3-join, `218` 4-join) | `0` | `135` (`13.5%`: `42` 3-join, `93` 4-join) |
| Median / P95 / Max actual cardinality | `506,382` / `8.24B` / `672.31B` | `0` / `0` / `0` | `551,046` / `8.58B` / `672.31B` |
| Exact ground-truth: `direct_count_star` | `1,721` (`68.8%`) | `250` (`100.0%`) | `679` (`67.9%`) |
| Exact ground-truth: `exact_grouped_star_count` (fallback after `800 ms` direct timeout) | `779` (`31.2%`) | `0` (`0.0%`) | `321` (`32.1%`) |
| Generation wall time (live IMDb PG 16.8) | `3,112.6 s` (`50.7s + 410.0s + 554.7s + 943.6s + 1153.6s` for joins `0..4`) | `8.5 s` (`350` attempts) | — |

#### Complete Rejection Accounting (Archived in `confirmation_*_rejections.json.gz`)
- **`confirmation_pos` (`4,784` total attempts → `2,500` accepted, `2,284` rejected):**
  - `overlap_existing_dataset`: `1,319` candidates canonically matched one of the `106,857` prior queries (excluded before evaluation).
  - `zero_cardinality_in_positive_split`: `945` candidates returned exact `COUNT(*) = 0` and were rejected from the positive split.
  - `timeout`: `20` candidates (`0.42%` of attempts) — **all 20 were single-table (`0`-join) `cast_info` queries** that exceeded the `800 ms` direct `COUNT(*)` timeout (`Direct COUNT(*) exceeded 800 ms (not a star join).`). Because the grouped star-join fallback (`exact_grouped_star_count`) applies only to multi-table star joins (`num_joins >= 1`), it was inapplicable to these single-table queries. Zero multi-table star-join candidates timed out on the `60,000 ms` grouped fallback. All 20 rejections are logged in `confirmation_pos_rejections.json.gz`.
  - `sql_error` / `implementation_error` / `unsupported_sql`: `0`.
- **`confirmation_zero` (`350` total attempts → `250` accepted, `100` rejected):**
  - `duplicate_or_overlap`: `83` candidates matched prior workloads or earlier zero queries.
  - `positive_cardinality_in_zero_split`: `17` candidates returned exact `COUNT(*) > 0`.
  - `timeout` / `sql_error`: `0`.

---

## 3. Complete 21-Estimator Confirmation Results

All neural/hybrid models are evaluated across frozen seeds `{1, 2, 3}` (mean ± sample std `ddof=1`); `E0`, `E4`, and `E4b` are deterministic.

| ID | Estimator | `conf_pos` Median | `conf_pos` Geo-Mean (±std) | `conf_pos` Mean | `conf_pos` P90 | `conf_pos` P95 (±std) | `conf_pos` P99 | `conf_pos` Max | Under / Over | `conf_zero` Shifted Geo / P95 | Original `ind_test` Geo / P95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | `E0_postgres` | `4.11` | `9.61±0.00` | `2,404.56` | `378.37` | `1,491.88±0.00` | `13,537.36` | `4,139,089.0` | `71.6% / 28.0%` | **`1.47` / `14.00`** | `8.69` / `1,022.74` |
| **E1** | `E1_mscn_stable` | `2.54` | `5.49±0.02` | `97.08` | `115.90` | `302.56±6.32` | `2,355.50` | `9,608.5` | `68.0% / 31.8%` | `22.92` / `14,997.9` | `5.50` / `302.78` |
| **E2** | `E2_mscn_matched` | `2.48` | `5.27±0.15` | `88.15` | `111.58` | `281.13±24.73` | `2,153.23` | `8,173.7` | `66.4% / 33.5%` | `25.41` / `16,502.7` | `5.29` / `280.80` |
| **E3** | `E3_attn_stable` | `2.47` | `5.34±0.10` | `190.82` | `117.33` | `349.72±28.10` | `2,437.71` | `267,311.5` | `72.5% / 27.4%` | `18.43` / `13,629.2` | `5.32` / `343.38` |
| **E3b** | `E3b_attn_unbounded` | `2.34` | `4.98±0.04` | `66.74` | `91.40` | `252.58±10.01` | `1,830.97` | `4,218.6` | `69.5% / 30.2%` | `17.08` / `12,461.9` | `5.05` / `272.02` |
| **E4** | `E4_stat_pairwise` | `3.13` | `6.15±0.00` | `124.14` | `107.90` | `315.65±0.00` | `2,107.77` | `37,125.4` | `57.7% / 42.1%` | `38.29` / `43,584.1` | `5.74` / `207.04` |
| **E4b** | `E4b_stat_indep` | `6.64` | `13.06±0.00` | `611.25` | `453.38` | `1,415.51±0.00` | `9,064.47` | `178,763.8` | `67.3% / 32.5%` | `27.30` / `18,122.2` | `12.21` / `1,160.55` |
| **E5** | `E5_stat_hybrid` | `2.21` | `3.99±0.00` | `138.61` | `38.76` | `108.40±3.09` | `589.64` | `267,311.5` | `69.6% / 30.2%` | `18.43` / `13,629.2` | `3.87` / `85.96` |
| **E6** | `E6_mscn_struct` | `2.33` | `5.04±0.40` | `169.96` | `96.06` | `301.52±122.67` | `2,520.28` | `114,017.2` | `67.2% / 32.6%` | `18.90` / `22,524.8` | `5.14` / `277.48` |
| **E6b** | `E6b_mscn_matched_struct` | `2.37` | `5.40±0.17` | `186.83` | `121.07` | `395.77±40.63` | `3,137.38` | `121,368.5` | `68.2% / 31.6%` | `17.15` / `19,992.8` | `5.42` / `343.33` |
| **E7** | `E7_attn_struct` | `2.24` | `5.15±0.18` | `145.89` | `118.33` | `315.50±36.35` | `2,577.38` | `134,342.2` | `67.8% / 31.9%` | `20.17` / `11,390.6` | `5.25` / `312.90` |
| **E8** | `E8_attn_adaptive` | `2.02` | `4.71±0.08` | `81.46` | `96.72` | `296.90±19.08` | `2,320.02` | `7,400.6` | `71.0% / 28.6%` | `3.52` / `190.90` | `4.91` / `303.14` |
| **E8b** | `E8b_mscn_adaptive` | `2.13` | `4.81±0.13` | `111.13` | `96.27` | `277.72±18.84` | `2,260.17` | `55,798.9` | `68.4% / 31.4%` | `4.97` / `170.88` | `4.97` / `292.34` |
| **E9** | `E9_attn_relbias` | `2.45` | `5.50±0.08` | `131.04` | `127.39` | `397.88±20.40` | `2,806.82` | `87,425.2` | `71.8% / 28.0%` | `15.58` / `10,527.4` | `5.53` / `379.44` |
| **E9b** | `E9b_attn_relmask` | `2.43` | `5.38±0.04` | `93.73` | `113.70` | `332.36±48.96` | `2,293.52` | `22,807.6` | `71.1% / 28.6%` | `16.83` / `16,031.4` | `5.49` / `380.99` |
| **E10** | `E10_mscn_residual` | `2.35` | `3.77±0.07` | `24.07` | `32.92` | `69.36±5.47` | `319.02` | `12,127.4` | `70.0% / 29.8%` | `15.96` / `37,119.8` | `3.71` / `63.08` |
| **E10b** | `E10b_mscn_matched_residual` | `2.35` | `3.73±0.09` | `19.73` | `32.66` | `63.75±2.67` | `291.71` | `4,076.2` | `69.1% / 30.6%` | `17.92` / `35,570.8` | `3.67` / `61.02` |
| **E11** | `E11_attn_residual` | `2.28` | `3.77±0.07` | `26.66` | `36.92` | `70.28±7.11` | `393.91` | `9,491.2` | `69.6% / 30.1%` | `16.97` / `14,888.9` | `3.75` / `69.42` |
| **E12** | `E12_comb_attn` | **`1.91`** | `3.39±0.08` | `23.05` | `31.43` | `60.96±6.14` | `223.63` | `6,770.4` | `70.1% / 29.2%` | `4.01` / `161.57` | `3.51` / `62.39` |
| **E12b** | **`E12b_comb_mscn`** | `1.98` | **`3.29±0.05`** | **`14.27`** | **`27.80`** | **`49.74±2.92`** | **`158.79`** | **`2,447.4`** | `70.9% / 28.4%` | `4.00` / `176.93` | **`3.33` / `52.24`** |
| **E12c** | `E12c_comb_all5` | `1.98` | `3.57±0.17` | `28.72` | `35.71` | `74.70±4.34` | `328.56` | `8,072.0` | `72.6% / 26.7%` | `4.60` / `237.85` | `3.65` / `73.31` |

![Confirmation vs Original independent_test](results/14-confirmation-benchmark/figures/fig_14_confirmation_vs_original.png)

---

## 4. Stratified Confirmation Breakdown (Focus Estimators)

### 4.1 By Join Count (`n = 500` queries per join bin)

| Estimator | 0-Join Geo / P95 | 1-Join Geo / P95 | 2-Join Geo / P95 | 3-Join Geo / P95 | 4-Join Geo / P95 | 4-Join P99 |
|---|---:|---:|---:|---:|---:|---:|
| **E0** `postgres` | `2.17` / `33.74` | `2.16` / `13.00` | `4.99` / `42.13` | `20.24` / `552.49` | `172.93` / `9,046.30` | `82,323.15` |
| **E1** `mscn_stable` | `1.85` / `11.01` | `2.10` / `15.19` | `2.13` / `15.70` | `8.55` / `90.40` | `70.11` / `2,369.37` | `5,766.32` |
| **E2** `mscn_matched` | `1.82` / `10.79` | `2.06` / `12.40` | `2.08` / `14.26` | `8.16` / `91.19` | `64.22` / `2,158.33` | `5,445.49` |
| **E3** `attn_stable` | `1.82` / `10.64` | `1.90` / `13.36` | `2.00` / `13.66` | `8.49` / `79.15` | `73.77` / `2,367.53` | `4,041.09` |
| **E4** `stat_pairwise` | `4.16` / `426.97` | `2.54` / `42.23` | `3.99` / `243.24` | `6.63` / `85.06` | `31.52` / `835.19` | `7,916.44` |
| **E5** `stat_hybrid` | `1.82` / `10.64` | `1.90` / `13.36` | `2.00` / `13.66` | `5.60` / `48.58` | `26.05` / `392.16` | `1,571.32` |
| **E8** `attn_adaptive` | `1.51` / `5.52` | `1.55` / `5.82` | `1.72` / `8.66` | `8.00` / `75.05` | `72.24` / `2,331.01` | `4,136.99` |
| **E10b** `mscn_matched_res` | `1.78` / `10.53` | `1.79` / `12.54` | `1.91` / `15.42` | `5.02` / `32.08` | `23.59` / `183.22` | `806.34` |
| **E11** `attn_residual` | `1.78` / `11.13` | `1.69` / `10.71` | `1.85` / `18.00` | `5.22` / `43.13` | `26.26` / `231.22` | `1,520.66` |
| **E12** `comb_attn` | `1.43` / `4.88` | **`1.42` / `4.41`** | **`1.64`** / `8.75` | `4.89` / `37.46` | `27.55` / `201.88` | `1,582.97` |
| **E12b** **`comb_mscn`** | **`1.42` / `4.45`** | `1.47` / `4.88` | `1.68` / `8.41` | **`4.74` / `30.45`** | **`23.46` / `130.96`** | **`492.62`** |
| **E12c** `comb_all5` | `1.42` / `4.52` | `1.44` / `4.46` | `1.66` / `8.37` | `5.47` / `48.49` | `31.58` / `289.46` | `1,847.94` |

![Join scaling on confirmation_pos](results/14-confirmation-benchmark/figures/fig_14_join_scaling.png)

### 4.2 Extrapolation Beyond `train_max` (`>460.5M`) & Empty 1k Bitmap Stratification

| Estimator | Within `train_max` (`n=2,183`) Geo / P95 | Beyond `train_max` (`n=317`) Geo / P95 / Max | Empty 1k Bitmap (`n=662`) Geo / P95 | Non-Empty 1k Bitmap (`n=1,838`) Geo / P95 |
|---|---:|---:|---:|---:|
| **E0** `postgres` | `6.56` / `622.09` | `133.22` / `5,267.15` / `82,043.6` | `19.09` / `6,608.10` | `7.51` / `969.42` |
| **E2** `mscn_matched` | `3.18` / `52.79` | `170.34` / `4,176.46` / `8,173.7` | `6.24` / `173.15` | `4.96` / `323.16` |
| **E3** `attn_stable` | `3.25` / `62.13` | `160.64` / `3,294.91` / `267,311.5` | `6.75` / `283.43` | `4.90` / `372.53` |
| **E4** `stat_pairwise` | `4.92` / `284.09` | `28.86` / `376.10` / `3,912.4` | `24.37` / `1,389.54` | `3.75` / `84.24` |
| **E5** `stat_hybrid` | `2.99` / `49.46` | `28.71` / `358.24` / `267,311.5` | `6.75` / `283.43` | `3.30` / `73.42` |
| **E8** `attn_adaptive` | `2.82` / `46.42` | `161.61` / `3,492.03` / `7,329.5` | `4.77` / `112.43` | `4.69` / `351.64` |
| **E10b** `mscn_matched_res` | `2.93` / `47.05` | `19.46` / `96.73` / `2,882.0` | `6.55` / `163.20` | `3.04` / `51.51` |
| **E11** `attn_residual` | `2.92` / `50.28` | `21.85` / `105.34` / `3,039.4` | `6.25` / `153.96` | `3.14` / `54.35` |
| **E12** `comb_attn` | `2.59` / `39.40` | `21.94` / `105.86` / `3,000.1` | `4.57` / `97.94` | `3.05` / `51.36` |
| **E12b** **`comb_mscn`** | **`2.55` / `32.68`** | **`19.30` / `85.18` / `618.4`** | **`4.34` / `85.25`** | **`2.98` / `45.35`** |
| **E12c** `comb_all5` | `2.72` / `48.47` | `23.22` / `120.92` / `1,855.7` | `4.90` / `133.70` | `3.19` / `60.03` |

---

## 5. Detailed Hypothesis-by-Hypothesis Statistical Evaluation (`H1`–`H6`)

![H1-H6 Primary Hypothesis Forest Plot](results/14-confirmation-benchmark/figures/fig_14_hypotheses_forest.png)

### H1 — Does attention outperform parameter-matched MSCN?
- **Primary (`E3` vs `E2`, `all_positive`, `n=2,500`):** Geo-Mean `5.335` vs `5.273`, ratio `1.0119 [0.9930, 1.0311]`, `p = 0.2319`, `p_Holm (global) = 0.2319`, `d_z = +0.024`. On P95, Attention is **significantly worse**: `349.72` vs `281.13`, ratio `1.2440 [1.1225, 1.3481]`, `p = 0.0001`, `p_Holm (H1) = 0.0004`.
- **Residual control (`E11` vs `E10b`, `all_positive`, `n=2,500`):** Geo-Mean `3.770` vs `3.728`, ratio `1.0115 [0.9936, 1.0296]`, `p = 0.2145`, `p_Holm (H1) = 0.4290`; P95 `70.28` vs `63.75`, ratio `1.1023 [0.9950, 1.2157]`, `p = 0.0468`.
- **Combined control (`E12` vs `E12b`, `all_positive`, `n=2,500`):** Attention is **significantly worse** on both Geo-Mean (`3.393` vs `3.295`, ratio `1.0299 [1.0144, 1.0456]`, `p_Holm (H1) = 0.0020`) and P95 (`60.96` vs `49.74`, ratio `1.2256 [1.1104, 1.3557]`, `p_Holm (H1) = 0.0004`).
- **Unmatched-capacity reference (`E3` vs `E1`):** `E3` (`1.19M` params) slightly edges smaller `E1` (`658k` params) on Geo-Mean (`5.335` vs `5.486`, ratio `0.9725`, `p_Holm = 0.0159`) while still losing on P95 (`349.72` vs `302.56`, ratio `1.1559`, `p_Holm = 0.0004`).
- **Conclusion:** **H1 is NOT supported.** Once parameter count is matched, Transformer self-attention never outperforms DeepSets (`MSCN-matched`) on overall Geo-Mean or P95 at any stage (base, residual, or combined) and significantly underperforms in tail accuracy (`P95`, `P99`, `Max`).

### H2 — Does statistical fanout with residual learning improve generalization beyond `train_max` (`>460.5M`)?
- **Primary (`E11` vs `E3`, `beyond_train_max`, `n=317`):** Geo-Mean `21.850` vs `160.643`, ratio `0.1360 [0.1252, 0.1479]`, `p = 0.0001`, `p_Holm (global) = 0.0007`, `d_z = -2.617`, win rate `99.4%`; P95 drops **31.3×** (`3,294.91 → 105.34`, ratio `0.0320`).
- **MSCN control (`E10b` vs `E2`, `n=317`):** Geo-Mean `19.457` vs `170.339`, ratio `0.1142 [0.1039, 0.1255]`, `p_Holm (H2) = 0.0007`, `d_z = -2.508`, win rate `99.7%`; P95 drops **43.2×** (`4,176.46 → 96.73`).
- **Combined vs pure statistical/hybrid/PG (`n=317`):** `E12b` (`19.299` Geo, `85.18` P95, `618.4` Max) significantly outperforms `E2` (`ratio = 0.1133`, `100.0%` win rate), pure `E4_stat_pairwise` (`28.856` Geo, `ratio = 0.6688 [0.6077, 0.7357]`, `p_Holm = 0.0007`, `74.1%` win rate), `E5_stat_hybrid` (`28.706` Geo, `ratio = 0.6723`, `p_Holm = 0.0007`), and `E0_postgres` (`133.221` Geo, `ratio = 0.1449`, `p_Holm = 0.0007`).
- **Conclusion:** **H2 is strongly confirmed** across every backbone and baseline (`p_Holm = 0.0007`).

### H3 — Does adaptive sampling improve empty-bitmap and zero-cardinality performance?
- **Co-primary H3a (`E8` vs `E3`, `empty_1k_bitmap`, `n=662`):** Geo-Mean `4.769` vs `6.752`, ratio `0.7064 [0.6518, 0.7648]`, `p = 0.0001`, `p_Holm (global) = 0.0007`, `d_z = -0.331`; P95 drops **2.52×** (`283.43 → 112.43`).
- **Co-primary H3b (`E8` vs `E3`, `zero_cardinality_shifted`, `n=250`):** Shifted Geo-Mean `3.524` vs `18.428`, ratio `0.1912 [0.1493, 0.2433]`, `p = 0.0001`, `p_Holm (global) = 0.0007`, `d_z = -0.841`; shifted P95 drops **71.4×** (`13,629.2 → 190.90`).
- **Marginal gain on top of residual models:**
  - `E12` vs `E11`: `empty_1k_bitmap` Geo `4.566` vs `6.251` (`ratio = 0.7304`, `p_Holm = 0.0007`); `zero_cardinality_shifted` Geo `4.005` vs `16.966` (`ratio = 0.2361`, `p_Holm = 0.0007`, P95 `14,888.9 → 161.57`, **92× reduction**).
  - `E12b` vs `E10b`: `empty_1k_bitmap` Geo `4.338` vs `6.546` (`ratio = 0.6627`, `p_Holm = 0.0007`); `zero_cardinality_shifted` Geo `3.999` vs `17.920` (`ratio = 0.2232`, `p_Holm = 0.0007`, P95 `35,570.8 → 176.93`, **201× reduction**).
- **Important limitation vs PostgreSQL on zero-cardinality (`n=250`):** `E0_postgres` (`Z-geo = 1.467`, `Z-p95 = 14.00`) still significantly outperforms `E12b` (`Z-geo = 3.999`, `Z-p95 = 176.93`, `ratio = 2.7267 [2.2127, 3.4214]`, `p_Holm = 0.0007`).
- **Conclusion:** **H3 is strongly confirmed** on both empty-1k positive queries and zero-cardinality queries, with PostgreSQL retaining an exact-catalog advantage on `actual == 0`.

### H4 — Does Combined MSCN (`E12b`) outperform Combined Attention (`E12`) overall?
- **Primary (`E12b` vs `E12`, `all_positive`, `n=2,500`):** Geo-Mean `3.295` vs `3.393`, ratio `0.9709 [0.9564, 0.9858]`, `p = 0.0005`, `p_Holm (global) = 0.0015`, `d_z = -0.075`, win rate `52.6%`. On tail metrics, `E12b`'s margin widens substantially: P95 `49.74` vs `60.96` (`ratio = 0.8159 [0.7376, 0.9006]`, `p = 0.0002`), P99 `158.79` vs `223.63`, Max `2,447.4` vs `6,770.4`, Mean `14.27` vs `23.05`.
- **Against strong baselines (`n=2,500`):** `E12b` beats `E0_postgres` (`Geo ratio = 0.3427`, `P95 ratio = 0.0333`, **30.0× lower P95**, `p_Holm = 0.0005`), `E5_stat_hybrid` (`Geo ratio = 0.8262`, `P95 ratio = 0.4588`, `p_Holm = 0.0005`), and `E10b` (`Geo ratio = 0.8839`, `P95 ratio = 0.7802`, `p_Holm = 0.0005`).
- **Conclusion:** **H4 is confirmed.**

### H5 — Does Combined Attention (`E12`) achieve better P95 Q-error specifically on 3-join & 4-join queries?
- **Primary (`E12` vs `E12b`, `joins_3_and_4`, `n=1,000`):** P95 `115.062` vs `93.691`, ratio **`1.2281 [1.0536, 1.4083]`**, `p = 0.0005`, `p_Holm (global) = 0.0015`, `d_z = +0.185` (favoring `E12b`, win rate for `E12` only `40.4%`); Geo-Mean `11.608` vs `10.540` (`ratio = 1.1013 [1.0664, 1.1390]`, `p = 0.0001`).
- **Separate 3-join (`n=500`):** P95 `37.459` vs `30.453`, ratio `1.2301 [0.8717, 1.6852]`, `p = 0.2718`, `p_Holm (H5) = 0.2718`; Geo-Mean `4.894` vs `4.739`, ratio `1.0327 [0.9944, 1.0723]`, `p = 0.1006`. **The 3-join comparison alone remains statistically inconclusive.**
- **Separate 4-join (`n=500`):** P95 `201.879` vs `130.960`, ratio **`1.5415 [1.1386, 2.1858]`**, `p = 0.0003`, `p_Holm (H5) = 0.0009`; Geo-Mean `27.546` vs `23.456`, ratio **`1.1744 [1.1158, 1.2365]`**, `p = 0.0001`, `d_z = +0.273`.
- **Conclusion:** **H5 is contradicted.** `E12` does not achieve better P95 Q-error than `E12b` on 3-join and 4-join queries: the 3-join P95 comparison alone is statistically inconclusive (`p = 0.272`), whereas both the standalone 4-join (`p_Holm = 0.0009`) and pooled 3+4-join (`p_Holm = 0.0015`) P95 comparisons statistically favor `E12b`.

### H6 — Does combining all enhancements (`E12c`) provide measurable benefits over simpler combined architectures (`E12b`, `E12`)?
- **Primary (`E12c` vs `E12b`, `all_positive`, `n=2,500`):** Geo-Mean `3.574` vs `3.295`, ratio `1.0848 [1.0663, 1.1031]`, `p = 0.0001`, `p_Holm (global) = 0.0007`, `d_z = +0.184`; P95 `74.70` vs `49.74` (`ratio = 1.5018`, `50.2%` higher).
- **Every secondary slice:** `E12c` underperforms `E12` overall (`Geo ratio = 1.0532`, `P95 ratio = 1.2253`, `p_Holm = 0.0006`), underperforms both `E12b` and `E12` on `joins_3_and_4` (`P95 141.86` vs `93.69` / `115.06`, `p_Holm = 0.0006`), underperforms on `beyond_train_max` (`Geo 23.22` vs `19.30`, `p_Holm = 0.0006`), and underperforms on `zero_cardinality_shifted` (`Geo 4.60` vs `4.00`, `p_Holm = 0.0079`).
- **Conclusion:** **H6 is contradicted.** Adding structural and relational attention features onto the 3-pillar combined architecture yields higher Q-error across every evaluated regime.

---

## 6. Explicit Investigation of Contradictions & Shifts vs. Prior Findings

### 6.1 Non-Replication of H5 (`E12` vs `E12b` on 3-Join and 4-Join P95)
On Branch `09`'s `independent_test` (`n = 200` queries per join bin), `E12` exhibited slightly lower point-estimate P95 on 3-join (`30.3` vs `32.4`) and 4-join (`184.4` vs `215.4`), which Branch `09` informally highlighted as a potential niche advantage for attention. Branch `10`'s corrected statistical audit showed that neither difference was statistically significant (`p = 0.633` and `p = 0.393`, `p_Holm = 1.000`), while `E12b` outperformed `E12` on 4-join Geo-Mean (`p_Holm = 0.0004`).

On Branch `14`'s 2.5× larger fresh confirmation set (`n = 500` per join bin, `n = 1,000` pooled), the point-estimate ordering shifted in favor of `E12b`:
- **3-join P95 (`n=500`):** `E12b = 30.45` vs `E12 = 37.46` (`p = 0.272`, **statistically inconclusive**; vs `32.4` vs `30.3` on `n=200`).
- **4-join P95 (`n=500`):** `E12b = 130.96` vs `E12 = 201.88` (`p_Holm = 0.0009`, statistically favors `E12b`; vs `215.4` vs `184.4` on `n=200`).
- **Pooled 3+4-join P95 (`n=1,000`):** `E12b = 93.69` vs `E12 = 115.06` (`p_Holm = 0.0015`, statistically favors `E12b`).
- **Tail-failure diagnostic on 3–4 joins (`n=1,000`):** Counting queries with 3-seed mean `Q-error > 100` yields **`58`** failures for `E12` vs **`44`** for `E12b`; for `Q-error > 200`, `E12` incurs **`28`** failures vs **`16`** for `E12b` (`1.75×` more). Among the 8 largest 3–4 join disagreements where `E12` exceeds `E12b`'s Q-error by `7.3×` to `21.0×` (e.g., `confirmation_pos_4j_390`: `Q_E12 = 1,738.1` vs `Q_E12b = 82.7`; `confirmation_pos_4j_230`: `1,288.6` vs `117.3`), **6 of 8** are 4-join queries and **6 of 8** contain at least one empty 1k bitmap.
- **Observational hypothesis (not causally verified):** One hypothesis consistent with these empirical tail counts is that on 4-join out-of-distribution token sequences (`11–14` tokens vs at most `8–9` tokens during 0–2 join training), cross-token self-attention may exhibit higher residual sensitivity on sparse/empty-bitmap multi-join queries than `MSCN-matched`'s independent set pooling. Direct causal ablation of token-length shift was not conducted.

### 6.2 Median Accuracy Difference Across Workloads (`E12` vs `E12b`)
The overall median Q-error comparison between `E12` and `E12b` **did not replicate in the same direction** across the two test workloads:
- On the earlier **`independent_test` (`n = 1,000`)**, **Combined MSCN (`E12b`)** achieved the slightly lower overall median (`1.968 ± 0.119` vs `E12` `2.001 ± 0.002`; `E12 / E12b` ratio `1.0168 [0.9795, 1.0908]`, `p = 0.503`, `p_Holm = 1.000`, non-significant).
- On the fresh **`confirmation_pos` (`n = 2,500`)**, **Combined Attention (`E12`)** achieved the slightly lower overall median (`1.912 ± 0.033` vs `E12b` `1.984 ± 0.028`; `E12b / E12` ratio `1.0376 [0.9987, 1.0724]`, `p = 0.0477`, 95% bootstrap CI includes `1.0`), driven by small differences on 1-join (`Med 1.12` vs `1.14`) and 2-join (`Med 1.16` vs `1.20`) queries, while `E12b` had lower Q-error across pooled 3–4 join quantiles (`Median 8.81` vs `9.42`, `Geo 10.54` vs `11.61`, `P95 93.69` vs `115.06`).

### 6.3 Shift in Zero-Cardinality Tail Magnitude (`confirmation_zero` vs `independent_test_zero`)
Absolute shifted P95 values on `confirmation_zero` (`n = 250`, e.g., `E12b = 176.93`, `E0 = 14.00`) are higher than on `independent_test_zero` (`n = 50`, `E12b = 36.5`, `E0 = 3.65`). Two structural factors explain this shift cleanly:
1. `confirmation_zero` has **5× more queries** (`250` vs `50`), exposing the upper 5% tail (`12–13` queries vs `2–3` queries) to harder correlated-empty 3–4 join combinations (`130` correlated-empty vs `120` out-of-domain queries).
2. Crucially, the **relative scientific conclusion is unchanged and even stronger**: adaptive sampling cuts shifted Geo-Mean by **4.2×–5.2×** (`E8` vs `E3`, `E12` vs `E11`, `E12b` vs `E10b`, all `p_Holm = 0.0007`) and cuts shifted P95 by **71×–201×**, while PostgreSQL's exact catalog statistics remain `2.73×` better in shifted Geo-Mean than `E12b`.

---

## 7. Reproducibility & Independent Offline Verification

All confirmation artifacts are version-controlled under [`research_artifacts/confirmation/`](../../research_artifacts/confirmation/):
- `protocol.json` (frozen pre-registration protocol)
- `confirmation_pos.json.gz` (`2,500` queries) & `confirmation_pos_rejections.json.gz` (`2,284` rejected candidates)
- `confirmation_zero.json.gz` (`250` queries) & `confirmation_zero_rejections.json.gz` (`100` rejected candidates)
- `confirmation_pos_predictions.csv.gz` (`142,500` full-precision prediction rows) & `confirmation_zero_predictions.csv.gz` (`14,250` rows)
- `confirmation_metadata.json` & `confirmation_published_summaries.json.gz`

Independent offline verification (`python scripts/verify_research_results.py --all`, zero PostgreSQL/PyTorch/GPU/`lca` imports) independently recomputed **`5,586` confirmation aggregate/stratified metric checks** and **`576` confirmation paired hypothesis checks (H1–H6)** with **`0` integrity errors** and **`0` numerical discrepancies**.
