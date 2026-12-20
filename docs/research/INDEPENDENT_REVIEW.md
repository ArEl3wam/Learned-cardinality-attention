# Independent External Reviewer Guide (`INDEPENDENT_REVIEW.md`)

**Repository:** [https://github.com/ArEl3wam/Learned-cardinality-attention](https://github.com/ArEl3wam/Learned-cardinality-attention)  
**Purpose:** Self-contained starting point for an independent researcher auditing all experiments, methodological corrections, raw per-query predictions, statistical tests, and fresh confirmation results **using GitHub alone** — requiring **no PostgreSQL database, no PyTorch, no GPU, no trained checkpoints, and no access to the author's local machine**.

> **Quick-Start Offline Verification (Python 3.11+ & NumPy only):**
> ```bash
> git clone --branch 15-final-stabilization https://github.com/ArEl3wam/Learned-cardinality-attention.git
> cd Learned-cardinality-attention
> python scripts/verify_research_results.py --all
> ```
> Expected outcome: `Status: PASSED`, `0` integrity errors, `0` numerical discrepancies across **95,514** independently recomputed metric and paired statistical checks (`92,778` metric checks + `2,736` paired checks) plus all `34` SHA-256 inventory checksums. *(Branch `14-confirmation-benchmark` contains the identical frozen raw artifacts and passes the same `95,514` checks.)*

---

## 1. Exact Branch Names and Commit Hashes

All historical branches and results were preserved without rewriting Git history (`main` untouched; branches `12` and `13` reserved for future research).

| Branch | Parent | Exact Commit Hash | Role |
|---|---|---|---|
| `main` | — | `aed02751a3921896b7253e602c89f773` | Original repository baseline (unmodified) |
| `lca_db_integration` | `main` | `4af1fbfe339cb446579d8fea5dcebba6c34e440a` | IMDb PostgreSQL 16.8 integration base |
| `01-benchmark-corrections` | `lca_db_integration` | `cb70e51325b6741e555598d58bc167a4c8bee664` | Canonicalization, leakage audit, frozen dev/test workloads |
| `02-controlled-baselines` | `01-benchmark-corrections` | `c2199de4aac0827cbf886ffb08f2916313056ddd` | 3-seed controlled baselines & parameter-matched MSCN |
| `03-statistical-fanout` | `02-controlled-baselines` | `38c1057e3ac563c43b37be370ef4600248e3eb44` | Training-only pairwise & independence fanout + hybrid |
| `04-structural-features` | `02-controlled-baselines` | `989f5f56dc75aa1c7734e1077896b7884cda3d3f` | Query/table/predicate structural feature ablations |
| `05-adaptive-sampling` | `02-controlled-baselines` | `d09e07cb22f93a5a770bab9da2b211e97f44ef2e` | Nested `1k ⊂ 10k ⊂ 100k` adaptive sampling |
| `06-relational-attention` | `02-controlled-baselines` | `338c81271b9aa3dce66387c0d28516198560a0ae` | 11-relation directed SQL query-graph biases & masking |
| `07-residual-learning` | `03-statistical-fanout` | `88baf0235366ab536475e0b9e83f4845c88244ff` | Unrestricted log-space residual estimation over pairwise fanout |
| `08-combined-model` | `07-residual-learning` | `20c4e98e5e64c4637b121edd380059ab63645dd9` | Unified `CombinedConfig` & leave-one-out dev ablations |
| `09-final-evaluation` | `08-combined-model` | `1e795bf3b6a400a91c318b7b7fc93e13c7dd0aa1` | 21-estimator evaluation across 7 workloads *(audited & corrected in Br. 10)* |
| **`10-evaluation-corrections`** | `09-final-evaluation` | `ef57f781678c375973326888f63beb4fb1471274` | All methodological, statistical, Q59, cache, & runtime corrections |
| **`11-reproducibility`** | `10-evaluation-corrections` | `5dedf41da2fcad52244287df21db6b6b71c2993e` | Self-contained `research_artifacts/`, offline verifier, fresh-clone verified |
| **`14-confirmation-benchmark`** *(pre-reg)* | `11-reproducibility` | `786c31e6521301151ad605c3884b4feec38b3559` | Frozen protocol (`protocol.json` SHA-256 `ffad4a12...`) pushed **before** query generation |
| **`14-confirmation-benchmark`** *(final)* | `786c31e` | `0fe2d90b1feff75355da90acab1331c9638e419a` | Fresh confirmation execution (`2,500` pos + `250` zero), H1–H6 analysis, confirmation artifacts |
| **`15-final-stabilization`** | `14-confirmation-benchmark` | `HEAD` *(see `git rev-parse HEAD`)* | Documentation-only consistency stabilization and academic `README.md`; zero code/artifact edits |

---

## 2. Summary of All Corrections (`10-evaluation-corrections`)

Full technical details and regression tests are documented in [`docs/research/10-evaluation-corrections.md`](10-evaluation-corrections.md) and [`tests/test_evaluation_corrections.py`](../../tests/test_evaluation_corrections.py):

1. **JOB-light Query #59 predicate error fixed programmatically:** Branch `09` analyzed `t.production_year > 2000 AND t.production_year < 2005` instead of the true SQL predicate `t.production_year > 2010` (`workloads/job-light.sql`). Created `lca/research/counterfactuals.py` to derive all single-table queries, join chains, and leave-one-out counterfactuals programmatically from the parsed AST with assertion guards (`validate_counterfactual_preservation`), fixed the hardcoded `"Uniform (1/14)"` baseline to `1/13` (`13` tokens), reran all metrics on live PostgreSQL 16.8, and reframed attention weights strictly as observational diagnostics rather than causal proof.
2. **Broken statistical significance test replaced:** Branch `09`'s `paired_bootstrap_comparison()` returned `p = 0.0` for two identical arrays (`a == b`) due to `2 * min(mean(diffs < 0), mean(diffs > 0))` ignoring ties, used `B = 2,000` resamples without finite-sample floor or multiple-comparison adjustment, and targeted per-query seed geometric means rather than the headline `seed_mean_of_metrics`. Replaced in `lca/research/metrics.py` with query-clustered paired bootstrap CIs (`B = 10,000`, `seed = 42`, `unit_of_observation = "query"`), two-sided query-level paired sign-flip permutation tests (`R = 10,000`, Phipson–Smyth `(1 + k) / (R + 1)` floor `0.0001`, exact `p = 1.0` on identical/tied arrays), Cohen's `d_z`, unbiased seed std (`ddof = 1`), and Holm–Bonferroni / Benjamini–Hochberg correction.
3. **Honest test-set history corrected:** Corrected Branch `09`'s claim that `independent_test` was unsealed for the first and only time. Branch `01` (`cb70e51`) already evaluated `postgres`, `mscn_s1`, and `attn_s1` on `independent_test` and `independent_test_zero` (`docs/research/results/01-benchmark-corrections/summary.json`); Branches `02`–`08` never accessed them. Branch `14` addresses any contamination concern by evaluating all frozen models on genuinely fresh zero-overlap queries.
4. **Metadata-validated PostgreSQL cache (v2):** Upgraded `make_postgres_estimator` (`lca/research/runner.py`) from bare `query_id` caching to v2 validation keyed on `canonical_sql`, `canonical_hash`, `workload_fingerprint`, and `db_metadata_digest` (PG server version + 9 planner GUCs + 6-table catalog stats). All 8 caches (`7,057` queries) migrated with `0` estimate drift.
5. **Four runtime benchmark bugs fixed:** Added uniform warmup across all families, moved `encode_combined_batch` import outside timed loops, measured actual per-query `E3` timings inside `E5_stat_hybrid`, and directly benchmarked `E10b_mscn_matched_residual` (previously substituted with `E10`).
6. **10-point pipeline audit:** Verified `0` train/val leakage (`_build_schema` identical on `train[:90k]` vs `train[:100k]`), `0` NULL `movie_id`s in IMDb, `0` checkpoint parameter-count mismatches across all 51 `.pt` files, and explicit `movie_id IS NOT NULL` + bounds guards in `GroupedStarCountCache`.

---

## 3. Original vs. Corrected Benchmark Results

### 3.1 JOB-light Query #59 Decomposition (`t.production_year > 2010`)

| Quantity | Branch 09 (Buggy: `2000 < year < 2005`) | Branch 10 (Corrected: `year > 2010`) | Impact |
|---|---:|---:|---|
| `title` filtered rows & selectivity | `273,528` (`0.1082`) | `391,666` (`0.1549`) | `1.43×` larger base table filter |
| Join chain `t→mc → mi → ci → mk` | `10 → 277 → 1,752 → 191,935` | `37 → 430 → 2,967 → 191,935` | Intermediate rows `1.55×–3.70×` larger |
| Final `mk` fanout multiplier | `×109.55` | `×64.69` | Smaller true `mk` jump |
| Cross-table correlation (`actual / indep`) | `1.648×` | `1.151×` | Near-independent join structure |
| Attention token count & uniform baseline | `14` (`1/14 = 7.14%` per token) | `13` (`1/13 = 7.69%` for 1 token; `2/13 = 15.38%` for 2 tokens) | Exact token alignment (`T:mc` alone: `47.99%` vs `7.69%`; `T:mc + P:mc` combined: `69.35%` vs `15.38%`, 3-seed mean; observational only) |
| Counterfactual `drop_mk` (`E11` / `E8`) | `1` / `7` | `65` / `276` | Up to `65×` shift in counterfactuals |

### 3.2 Statistical Comparisons on `independent_test` (`n = 1,000`)

| Comparison (Metric) | Branch 09 Reported | Branch 10 Corrected (`B=10,000, R=10,000`) | Status Change |
|---|---|---|---|
| `E12` vs `E12b` (`all_positive` Geo-Mean) | `1.053`, `p < 0.0001` *(broken)* | `1.0528 [1.029, 1.078]`, `p = 0.0001`, `p_Holm = 0.0022` | Confirmed (`E12b` better) |
| `E12` vs `E12b` (`all_positive` P95) | `1.137` *(per-query geomean mismatch)* | `1.1944 [1.048, 1.411]`, `p = 0.0103`, `p_Holm = 0.0618` | Aligned to headline `seed_mean` |
| `E12` vs `E12b` (`joins_3` P95, `n=200`) | Claimed `E12` best (`30.3` vs `32.4`) | `p = 0.633`, `p_Holm = 1.000` | **Retracted** (not significant; Br. 14 3-join P95 also inconclusive, `p = 0.272`) |
| `E12` vs `E12b` (`joins_4` P95, `n=200`) | Claimed `E12` best (`184.4` vs `215.4`) | `p = 0.393`, `p_Holm = 1.000` | **Retracted** (not significant; Br. 14 4-join P95 favors `E12b`, `p = 0.0003`) |
| `E12` vs `E12b` (`joins_4` Geo-Mean, `n=200`) | Not tested | `1.199`, `p = 0.0001`, `p_Holm = 0.0004` | `E12b` significantly better |
| `E3` vs `E2` (`all_positive` Geo / P95) | Geo `p = 0.729` | Geo `1.0052` (`p_Holm = 0.733`), P95 `1.2229` (`p_Holm = 0.0434`) | Attention significantly worse on P95 |

### 3.3 Warm Single-Query CPU Runtime (`n = 200`, Median Excl. Parse / End-to-End)

| Model | Branch 09 Reported | Branch 10 Directly Measured | Fix |
|---|---:|---:|---|
| `E0_postgres` (`EXPLAIN`) | `0.28 ms` *(plan)* / `0.51 ms` *(wall)* | **`0.3185 ms`** *(plan)* / **`0.5461 ms`** *(wall)* | Live PG 16.8 re-measurement (`n = 200`) |
| `E10b_mscn_matched_residual` | `0.585 ms` *(E10 proxy)* / `1.883 ms` | **`0.6336 ms` / `1.8145 ms`** | Directly measured `E10b` |
| `E12b_comb_mscn` | `0.711 ms` / `1.981 ms` | **`0.7111 ms` / `1.9172 ms`** | Uniform warmup + module import |
| `E12_comb_attn` | `0.987 ms` / `2.279 ms` | **`1.0300 ms` / `2.1990 ms`** | Uniform warmup + module import |
| `E5_stat_hybrid` | Proxy routing cost | **`0.7318 ms` / `1.6738 ms`** | Actual per-query `E3` timings |

---

## 4. Original (`independent_test`) vs. Fresh Confirmation (`confirmation_pos`)

| Property / Metric | Original `independent_test` (`n=1,000`) | Fresh `confirmation_pos` (`n=2,500`) | Replicated? |
|---|---:|---:|---|
| Prior access before Br. 09 / Br. 14 | Accessed on Br. 01 (`3` baselines) | **Zero prior access** (`0 / 106,857` overlap; pre-reg `786c31e`) | Fresh confirmation |
| Generator seed (positive / zero) | `202602` / `202702` | `202614` / `202714` | Distinct seeds |
| Ground-truth method (direct / grouped) | `679` (`67.9%`) / `321` (`32.1%`) | `1,721` (`68.8%`) / `779` (`31.2%`) | Exact ground truth |
| Join stratification | `200` per join `0..4` | `500` per join `0..4` (`2.5×` sample size) | Identical strata balance |
| Empty-1k / `>460.5M` share | `24.3%` (`243`) / `13.5%` (`135`) | `26.5%` (`662`) / `12.7%` (`317`) | Closely matched |
| `E0_postgres` Geo / P95 | `8.69` / `1,022.7` | `9.61` / `1,491.9` | Yes |
| `E2_mscn_matched` Geo / P95 | `5.29` / `280.8` | `5.27` / `281.1` | Yes |
| `E3_attn_stable` Geo / P95 | `5.32` / `343.4` | `5.34` / `349.7` | Yes |
| `E10b_mscn_matched_residual` Geo / P95 | `3.67` / `61.0` | `3.73` / `63.8` | Yes |
| `E11_attn_residual` Geo / P95 | `3.75` / `69.4` | `3.77` / `70.3` | Yes |
| `E12_comb_attn` Geo / P95 | `3.51` / `62.4` | `3.39` / `61.0` | Yes |
| **`E12b_comb_mscn` Geo / P95** | **`3.33` / `52.2`** | **`3.29` / `49.7`** | **Yes (lowest overall Geo & P95)** |
| `E12c_comb_all5` Geo / P95 | `3.65` / `73.3` | `3.57` / `74.7` | Yes (underperforms `E12b` & `E12`) |
| **`E12` vs `E12b` Overall Median** | `2.00` vs **`1.97`** *(favors `E12b`, `p=0.503`)* | **`1.91`** vs `1.98` *(favors `E12`, `p=0.048`, CI includes `1.0`)* | **Opposite direction across splits** |
| **`E12` vs `E12b` 3-Join P95** | `30.3` vs `32.4` *(n=200, `p=0.633`)* | `37.5` vs `30.5` *(n=500, `p=0.272`)* | **Inconclusive (`p = 0.272`)** |
| **`E12` vs `E12b` 4-Join P95** | `184.4` vs `215.4` *(n=200, `p=0.393`)* | **`201.9` vs `131.0`** *(n=500, `p=0.0003`)* | **Contradicts H5 (favors `E12b`)** |
| **`E12` vs `E12b` Pooled 3+4-Join P95** | `121.6` vs `100.7` *(n=400, `p=0.146`)* | **`115.1` vs `93.7`** *(n=1,000, `p_Holm=0.0015`)* | **Contradicts H5 (favors `E12b`)** |
| Zero-cardinality `E0` / `E12b` / `E10b` Shifted Geo | `1.15` / `3.37` / `11.27` (`n=50`) | `1.47` / `4.00` / `17.92` (`n=250`) | Relative ranking replicated (`E0 < E12b << E10b`) |

---

## 5. Complete Model Comparison Table (All 21 Frozen Estimators)

3-seed means (± sample std `ddof=1`) across `independent_test` (`n = 1,000`) and fresh `confirmation_pos` (`n = 2,500`) + `confirmation_zero` (`n = 250`).

| ID | Estimator | Params | `ind_test` Geo / P95 | `conf_pos` Median | `conf_pos` Geo (±std) | `conf_pos` P90 | `conf_pos` P95 (±std) | `conf_pos` P99 | `conf_pos` Max | `conf_zero` Shifted Geo / P95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | `E0_postgres` | `0` | `8.69` / `1,022.7` | `4.11` | `9.61±0.00` | `378.37` | `1,491.88±0.00` | `13,537.36` | `4,139,089` | **`1.47` / `14.0`** |
| **E1** | `E1_mscn_stable` | `657,665` | `5.50` / `302.8` | `2.54` | `5.49±0.02` | `115.90` | `302.56±6.32` | `2,355.50` | `9,609` | `22.92` / `14,998` |
| **E2** | `E2_mscn_matched` | `1,192,689` | `5.29` / `280.8` | `2.48` | `5.27±0.15` | `111.58` | `281.13±24.73` | `2,153.23` | `8,174` | `25.41` / `16,503` |
| **E3** | `E3_attn_stable` | `1,185,537` | `5.32` / `343.4` | `2.47` | `5.34±0.10` | `117.33` | `349.72±28.10` | `2,437.71` | `267,312` | `18.43` / `13,629` |
| **E3b** | `E3b_attn_unbounded` | `1,185,537` | `5.05` / `272.0` | `2.34` | `4.98±0.04` | `91.40` | `252.58±10.01` | `1,830.97` | `4,219` | `17.08` / `12,462` |
| **E4** | `E4_stat_pairwise` | `0` | `5.74` / `207.0` | `3.13` | `6.15±0.00` | `107.90` | `315.65±0.00` | `2,107.77` | `37,125` | `38.29` / `43,584` |
| **E4b** | `E4b_stat_indep` | `0` | `12.21` / `1,160.6` | `6.64` | `13.06±0.00` | `453.38` | `1,415.51±0.00` | `9,064.47` | `178,764` | `27.30` / `18,122` |
| **E5** | `E5_stat_hybrid` | `1,185,537` | `3.87` / `86.0` | `2.21` | `3.99±0.00` | `38.76` | `108.40±3.09` | `589.64` | `267,312` | `18.43` / `13,629` |
| **E6** | `E6_mscn_struct` | `680,961` | `5.14` / `277.5` | `2.33` | `5.04±0.40` | `96.06` | `301.52±122.67` | `2,520.28` | `114,017` | `18.90` / `22,525` |
| **E6b** | `E6b_mscn_matched_struct` | `1,224,049` | `5.42` / `343.3` | `2.37` | `5.40±0.17` | `121.07` | `395.77±40.63` | `3,137.38` | `121,369` | `17.15` / `19,993` |
| **E7** | `E7_attn_struct` | `1,208,833` | `5.25` / `312.9` | `2.24` | `5.15±0.18` | `118.33` | `315.50±36.35` | `2,577.38` | `134,342` | `20.17` / `11,391` |
| **E8** | `E8_attn_adaptive` | `1,187,585` | `4.91` / `303.1` | `2.02` | `4.71±0.08` | `96.72` | `296.90±19.08` | `2,320.02` | `7,401` | `3.52` / `190.9` |
| **E8b** | `E8b_mscn_adaptive` | `659,713` | `4.97` / `292.3` | `2.13` | `4.81±0.13` | `96.27` | `277.72±18.84` | `2,260.17` | `55,799` | `4.97` / `170.9` |
| **E9** | `E9_attn_relbias` | `1,185,581` | `5.53` / `379.4` | `2.45` | `5.50±0.08` | `127.39` | `397.88±20.40` | `2,806.82` | `87,425` | `15.58` / `10,527` |
| **E9b** | `E9b_attn_relmask` | `1,185,537` | `5.49` / `381.0` | `2.43` | `5.38±0.04` | `113.70` | `332.36±48.96` | `2,293.52` | `22,808` | `16.83` / `16,031` |
| **E10** | `E10_mscn_residual` | `667,105` | `3.71` / `63.1` | `2.35` | `3.77±0.07` | `32.92` | `69.36±5.47` | `319.02` | `12,127` | `15.96` / `37,120` |
| **E10b** | `E10b_mscn_matched_residual` | `1,205,713` | `3.67` / `61.0` | `2.35` | `3.73±0.09` | `32.66` | `63.75±2.67` | `291.71` | `4,076` | `17.92` / `35,571` |
| **E11** | `E11_attn_residual` | `1,194,977` | `3.75` / `69.4` | `2.28` | `3.77±0.07` | `36.92` | `70.28±7.11` | `393.91` | `9,491` | `16.97` / `14,889` |
| **E12** | `E12_comb_attn` | `1,197,025` | `3.51` / `62.4` | **`1.91`** | `3.39±0.08` | `31.43` | `60.96±6.14` | `223.63` | `6,770` | `4.01` / `161.6` |
| **E12b** | **`E12b_comb_mscn`** | `1,208,657` | **`3.33` / `52.2`** | `1.98` | **`3.29±0.05`** | **`27.80`** | **`49.74±2.92`** | **`158.79`** | **`2,447`** | `4.00` / `176.9` |
| **E12c** | `E12c_comb_all5` | `1,199,117` | `3.65` / `73.3` | `1.98` | `3.57±0.17` | `35.71` | `74.70±4.34` | `328.56` | `8,072` | `4.60` / `237.9` |

---

## 6. Statistical Significance and Confidence Intervals (Pre-Registered H1–H6)

Query-clustered paired bootstrap (`B = 10,000`, `seed = 42`, `unit_of_observation = "query"`), paired query-level sign-flip permutation (`R = 10,000`, Phipson–Smyth floor `0.0001`), and global Holm–Bonferroni correction across the `m = 7` pre-registered primary confirmation endpoints:

| Hypothesis | Comparison (`A` vs `B`) | Slice (`n`) | Metric | Ratio `A/B` `[95% CI]` | `p_perm` | `p_Holm` (Global) | Cohen's `d_z` |
|---|---|---|---:|---|---:|---:|---:|
| **H1** | `E3_attn_stable` vs `E2_mscn_matched` | `all_positive` (`2,500`) | `geo_mean` | `1.0119 [0.9930, 1.0311]` | `0.2319` | `0.2319` | `+0.024` |
| **H2** | `E11_attn_residual` vs `E3_attn_stable` | `beyond_train_max` (`317`) | `geo_mean` | `0.1360 [0.1252, 0.1479]` | `0.0001` | **`0.0007`** | `-2.617` |
| **H3a** | `E8_attn_adaptive` vs `E3_attn_stable` | `empty_1k_bitmap` (`662`) | `geo_mean` | `0.7064 [0.6518, 0.7648]` | `0.0001` | **`0.0007`** | `-0.331` |
| **H3b** | `E8_attn_adaptive` vs `E3_attn_stable` | `zero_cardinality_shifted` (`250`) | `geo_mean` | `0.1912 [0.1493, 0.2433]` | `0.0001` | **`0.0007`** | `-0.841` |
| **H4** | `E12b_comb_mscn` vs `E12_comb_attn` | `all_positive` (`2,500`) | `geo_mean` | `0.9709 [0.9564, 0.9858]` | `0.0005` | **`0.0015`** | `-0.075` |
| **H5** | `E12_comb_attn` vs `E12b_comb_mscn` | `joins_3_and_4` (`1,000`) | `p95` | `1.2281 [1.0536, 1.4083]` | `0.0005` | **`0.0015`** | `+0.185` |
| **H6** | `E12c_comb_all5` vs `E12b_comb_mscn` | `all_positive` (`2,500`) | `geo_mean` | `1.0848 [1.0663, 1.1031]` | `0.0001` | **`0.0007`** | `+0.184` |

Key secondary confirmation checks (all Holm-adjusted within hypothesis): `E12b` vs `E0_postgres` (`all_positive` Geo ratio `0.3427 [0.320, 0.366]`, P95 ratio `0.0333 [0.027, 0.043]`, `p_Holm = 0.0005`); `E12b` vs `E4_stat_pairwise` (`beyond_train_max` Geo ratio `0.6688 [0.608, 0.736]`, `p_Holm = 0.0007`); `E12b` vs `E10b` (`zero_cardinality_shifted` Geo ratio `0.2232 [0.168, 0.296]`, `p_Holm = 0.0007`); `E12` vs `E12b` (`joins_4` P95 ratio `1.5415 [1.139, 2.186]`, `p_Holm = 0.0009`); `E12b` vs `E0_postgres` (`zero_cardinality_shifted` Geo ratio `2.7267 [2.213, 3.421]`, `p_Holm = 0.0007`, favoring PostgreSQL).

---

## 7. Positive and Negative Research Findings

### Positive Findings (Measured & Confirmed)
- **Pairwise fanout + log-space residual learning** is the main driver of OOD 3–4 join and `>460.5M` extrapolation (`7.35×–8.83×` Geo reduction beyond `train_max`, outperforming pure `E4_stat_pairwise` by `33%` and `E0_postgres` by `6.9×` on `>460.5M`).
- **Nested `1k ⊂ 10k ⊂ 100k` adaptive sampling** substantially reduces empty-bitmap Q-error (`27%–34%` Geo reduction) and zero-cardinality overestimation (`4.2×–5.2×` shifted Geo reduction, `71×–201×` shifted P95 reduction) at `0.0706 ms` median CPU overhead.
- **Parameter-matched DeepSets (`E12b`)** achieves the lowest overall Geo-Mean and tail Q-errors (`P95`, `P99`, `Max`), low seed variance (`±0.05` Geo-Mean on `confirmation_pos`), ~`3×` faster training (`43.7 s` vs `130.6 s`), and `31%` lower warm CPU latency among combined models (`0.7111 ms` vs `1.0300 ms` excl. parse).

### Negative Findings (Measured & Confirmed)
- **Transformer self-attention does not beat parameter-matched MSCN** at any stage (base, residual, or combined) on overall Geo-Mean or tail P95, and underperforms `E12b` on 4-join and pooled 3+4-join P95 (`p = 0.0003` and `p_Holm = 0.0015`; 3-join P95 alone is inconclusive, `p = 0.272`).
- **Unbounded linear heads without analytical anchors** emit `0` predictions above `train_max`.
- **Adding raw query-count structural features or learnable relational attention biases** degrades OOD 3–4 join generalization; combining all five enhancements (`E12c`) yields higher Q-error than simpler 3-pillar models across all tested slices (`p_Holm = 0.0007`).
- **PostgreSQL 16.8 remains sharper than all learned models on zero-cardinality queries** (`Z-geo 1.47` vs `E12b 4.00`, `p_Holm = 0.0007`), consistent with its exact MCVs and column histograms.

---

## 8. Known Limitations and Remaining Threats to Validity

*(Distinguishing measured empirical facts from untested hypotheses)*

1. **No live PostgreSQL query-plan execution experiments:** Only offline cardinality Q-error and standalone Python/PyTorch inference timings were measured. **We do NOT claim production readiness or end-to-end SQL execution speedups.** Whether lower Q-error translates into faster query execution plans remains an **untested hypothesis** requiring optimizer-in-the-loop experiments.
2. **Static IMDb star-join schema only:** All workloads evaluate read-only star joins rooted at `title` over 6 IMDb tables (`2013` snapshot). Generalization to cyclic/chain multi-key schemas (e.g., STATS-CEB, TPC-DS) or dynamic write/update drift is **untested**.
3. **20 generation timeouts (`0.42%`) on `confirmation_pos`:** All `20` of the `4,784` positive candidate queries that timed out were single-table (`0`-join) `cast_info` queries exceeding the `800 ms` direct `COUNT(*)` timeout (`Direct COUNT(*) exceeded 800 ms (not a star join).`), where the grouped star-join fallback (`exact_grouped_star_count`) was inapplicable (fully logged in `confirmation_pos_rejections.json.gz`). Zero multi-table queries timed out on the `60,000 ms` grouped fallback. Although small (`0.42%`), this slightly censors slow single-table `cast_info` scans.
4. **Higher-order (3–5 way) join degree skew:** Pairwise fanout statistics still underestimate extreme 5-way joins, leaving a ~`19–22×` median Q-error floor on queries `>460.5M`.
5. **Fixed 3 training seeds & 1 sample seed (`seed42`):** Variance across sample-store random seeds was not swept across all 21 models; neural variance is quantified across 3 training seeds (`ddof = 1`).
6. **Observational nature of attention diagnostics:** JOB-light #59 attention weight concentration (`T:mc` alone: `47.99%` vs `1/13 = 7.69%` uniform; `T:mc + P:mc` combined: `69.35%` vs `2/13 = 15.38%` uniform) is an observational diagnostic, not formal causal proof.

---

## 9. Links to All Raw Prediction & Workload Artifacts

Every raw query, canonical SQL, ground-truth cardinality, and full-precision (`%.12g`) per-seed prediction for all 21 estimators is committed directly in [`research_artifacts/`](../../research_artifacts/) (indexed with exact byte sizes and SHA-256 checksums in [`research_artifacts/artifact_inventory.json`](../../research_artifacts/artifact_inventory.json) and [`docs/research/ARTIFACT_INDEX.md`](ARTIFACT_INDEX.md)):

| Workload | Queries | Raw Workload JSON | Raw Predictions CSV (`57` series/query) | SHA-256 Workload Fingerprint |
|---|---:|---|---|---|
| `synthetic` | `5,000` | [`workloads/synthetic.json.gz`](../../research_artifacts/workloads/synthetic.json.gz) | [`predictions/synthetic.csv.gz`](../../research_artifacts/predictions/synthetic.csv.gz) (`285,000` rows) | `8d663893...25cfd8b` |
| `scale` | `500` | [`workloads/scale.json.gz`](../../research_artifacts/workloads/scale.json.gz) | [`predictions/scale.csv.gz`](../../research_artifacts/predictions/scale.csv.gz) (`28,500` rows) | `da2f2536...adfa6ae3` |
| `job-light` | `70` | [`workloads/job-light.json.gz`](../../research_artifacts/workloads/job-light.json.gz) | [`predictions/job-light.csv.gz`](../../research_artifacts/predictions/job-light.csv.gz) (`3,990` rows) | `9a01a1a5...f03abd7` |
| `legacy_unseen` | `162` | [`workloads/legacy_unseen.json.gz`](../../research_artifacts/workloads/legacy_unseen.json.gz) | [`predictions/legacy_unseen.csv.gz`](../../research_artifacts/predictions/legacy_unseen.csv.gz) (`9,234` rows) + [`legacy_unseen_branch01_baselines.csv.gz`](../../research_artifacts/predictions/legacy_unseen_branch01_baselines.csv.gz) | `69ee4f2d...1d1c415d` |
| `independent_dev` | `250` | [`workloads/independent_dev.json.gz`](../../research_artifacts/workloads/independent_dev.json.gz) | [`predictions/independent_dev.csv.gz`](../../research_artifacts/predictions/independent_dev.csv.gz) (`14,250` rows) | `928990cb...0978ad0e` |
| `independent_dev_zero` | `25` | [`workloads/independent_dev_zero.json.gz`](../../research_artifacts/workloads/independent_dev_zero.json.gz) | [`predictions/independent_dev_zero.csv.gz`](../../research_artifacts/predictions/independent_dev_zero.csv.gz) (`1,425` rows) | `cc28f2f5...cb23db2f` |
| `independent_test` | `1,000` | [`workloads/independent_test.json.gz`](../../research_artifacts/workloads/independent_test.json.gz) | [`predictions/independent_test.csv.gz`](../../research_artifacts/predictions/independent_test.csv.gz) (`57,000` rows) | `d759a469...f0600756` |
| `independent_test_zero` | `50` | [`workloads/independent_test_zero.json.gz`](../../research_artifacts/workloads/independent_test_zero.json.gz) | [`predictions/independent_test_zero.csv.gz`](../../research_artifacts/predictions/independent_test_zero.csv.gz) (`2,850` rows) | `24629deb...b91965c8` |
| **`confirmation_pos`** *(Br. 14)* | **`2,500`** | [`confirmation/confirmation_pos.json.gz`](../../research_artifacts/confirmation/confirmation_pos.json.gz) (+ [rejections](../../research_artifacts/confirmation/confirmation_pos_rejections.json.gz)) | [`confirmation/confirmation_pos_predictions.csv.gz`](../../research_artifacts/confirmation/confirmation_pos_predictions.csv.gz) (`142,500` rows) | `144a6c91...952b8fcd` |
| **`confirmation_zero`** *(Br. 14)* | **`250`** | [`confirmation/confirmation_zero.json.gz`](../../research_artifacts/confirmation/confirmation_zero.json.gz) (+ [rejections](../../research_artifacts/confirmation/confirmation_zero_rejections.json.gz)) | [`confirmation/confirmation_zero_predictions.csv.gz`](../../research_artifacts/confirmation/confirmation_zero_predictions.csv.gz) (`14,250` rows) | `adacac63...ab4754c156` |

Metadata & evidence files: [`models_metadata.json`](../../research_artifacts/metadata/models_metadata.json) (all 51 `.pt` SHA-256 hashes & hyperparameters), [`workloads_metadata.json`](../../research_artifacts/metadata/workloads_metadata.json), [`environment_metadata.json`](../../research_artifacts/metadata/environment_metadata.json), [`published_summaries.json.gz`](../../research_artifacts/metadata/published_summaries.json.gz), [`confirmation/protocol.json`](../../research_artifacts/confirmation/protocol.json), [`confirmation/confirmation_metadata.json`](../../research_artifacts/confirmation/confirmation_metadata.json), [`confirmation/confirmation_published_summaries.json.gz`](../../research_artifacts/confirmation/confirmation_published_summaries.json.gz).

---

## 10. Exact Offline Verification Commands

Requires **only** Python 3.10+ and NumPy (zero imports from `lca`, PyTorch, or PostgreSQL):

```bash
# 1. Full independent offline verification (all 8 original + 2 confirmation workloads, all paired CIs/p-values, H1-H6, SHA-256 inventory)
python scripts/verify_research_results.py --all

# 2. Fast integrity + aggregate/stratified metric check (~5 seconds, skips 10,000-resample bootstraps)
python scripts/verify_research_results.py --all --skip-paired

# 3. Confirmation suite only (Branch 14 workloads + H1-H6)
python scripts/verify_research_results.py --workloads job-light --confirmation

# 4. Run full automated unit & regression test suite (requires dev dependencies installed)
pytest tests/ -v
```

Archived offline verification evidence: [`research_artifacts/evidence/verification_report.json`](../../research_artifacts/evidence/verification_report.json) and [`research_artifacts/evidence/verification_summary.md`](../../research_artifacts/evidence/verification_summary.md).

---

## 11. Complete Test Results

- **Final test suite (`pytest tests/ -v` on `14-confirmation-benchmark`):** **`107 passed, 0 failed, 0 skipped`** (`30.87 s`).
- **Archived evidence:** [`research_artifacts/evidence/test_execution_summary.json`](../../research_artifacts/evidence/test_execution_summary.json) and full verbose log [`research_artifacts/evidence/test_execution.log`](../../research_artifacts/evidence/test_execution.log).
- **Test progression across correction/reproducibility/confirmation branches:**
  - Branch `09`: `81 passed`
  - Branch `10` (`+15` tests in `tests/test_evaluation_corrections.py` covering Q59 counterfactual preservation, paired statistical edge cases including identical arrays & order swaps, PG v2 cache invalidation, Branch 10 artifact checks): `96 passed`
  - Branch `11` (`+6` tests in `tests/test_reproducibility.py` covering zero heavy imports and tamper detection for missing predictions, duplicate query IDs, label/fingerprint corruption, and metric discrepancy detection): `102 passed`
  - Branch `14` (`+5` tests in `tests/test_confirmation_benchmark.py` covering protocol SHA-256 freeze, workload stratification/fingerprints, zero canonical overlap across all 10 prior workloads, rejection/prediction coverage, and offline confirmation verifier): **`107 passed`**

---

## 12. Missing Evidence & Incomplete Experiments (Honest Accounting)

1. **No binary `.pt` checkpoints or IMDb dump committed to GitHub:** Intentionally excluded for repository size (`51` `.pt` checkpoints + IMDb database would exceed GitHub limits). All 51 checkpoint SHA-256 checksums, hyperparameters, best epochs, training durations, and full-precision raw per-query predictions (`559,000+` total prediction rows) ARE committed so every metric and statistical test is 100% auditable offline. Re-training from scratch requires a local PostgreSQL IMDb instance (`docs/research/REPRODUCE.md`).
2. **`legacy_unseen` provenance note:** On Branch `01`, only 3 baselines (`postgres`, `mscn_s1`, `attn_s1`) were run on `legacy_unseen` (preserved verbatim in `legacy_unseen_branch01_baselines.csv.gz`); the full 21-estimator × 3-seed predictions on `legacy_unseen` (`legacy_unseen.csv.gz`) were generated on Branch `11` from the identical frozen checkpoints.
3. **No live PostgreSQL query-plan execution experiment:** Measuring end-to-end SQL runtime impact of injecting learned cardinalities into PostgreSQL's planner was outside the scope of Branches `01`–`14`.
4. **No dynamic workload / non-star join schema benchmark:** All experiments target static IMDb star joins; STATS-CEB / TPC-DS and update-drift evaluations remain incomplete / future work.
5. **Branches `12` and `13`:** Intentionally reserved for future research directions.

---

## 13. Recommended Final Architecture and Justification

- **Recommended Research Architecture:** **`E12b_comb_mscn`** (`comb-mscn-res-adapt`: parameter-matched DeepSets `MSCN` backbone + training-only pairwise join fanout anchor + unrestricted Huber log-space residual head + nested `1k ⊂ 10k ⊂ 100k` adaptive sampling; structural features OFF, relational attention OFF).
- **Evidence-Based Justification:**
  1. **Lowest overall and OOD tail error across clean and confirmation benchmarks:** Lowest Geo-Mean (`3.29 ± 0.05`) and P95 (`49.74 ± 2.92`) on fresh `confirmation_pos` (`n = 2,500`), lowest 4-join P95 (`130.96` vs `E12` `201.88`, `p = 0.0003`) and pooled 3+4-join P95 (`93.69` vs `E12` `115.06`, `p_Holm = 0.0015`), lowest beyond-`train_max` P95 (`85.18`), lowest empty-1k P95 (`85.25`), and lowest worst-case Max Q-error (`2,447` vs `E12` `6,770` and `E0` `4.14M`).
  2. **Statistically verified over every major competitor** on fresh positive queries (`p_Holm <= 0.0015` vs `E12`, `E12c`, `E10b`, `E5`, `E4`, `E3`, `E2`, `E0`).
  3. **Lowest computational cost among combined models:** Trains ~`3×` faster than `E12` (`43.7 s` vs `130.6 s` on RTX 3060 Ti), runs `31%` faster on CPU (`0.7111 ms` vs `1.0300 ms` excl. parse), and exhibits low seed variance (`±0.05` Geo-Mean).
- **Low-Memory Alternative (`<5 MB` RAM):** `E10b_mscn_matched_residual` (`confirmation_pos` Geo `3.73`, P95 `63.75`, `0.6336 ms` excl. parse) when zero-cardinality queries are handled separately by database catalogs.
- **Explicit Scope Boundary:** Recommended strictly as a **research architecture** for learned star-join cardinality estimation, NOT claimed as production-ready without optimizer integration and dynamic-update support.

---

## 14. Verdict Matrix: Supported, Contradicted, and Inconclusive Conclusions

| Conclusion / Research Claim | Verdict | Evidence Basis |
|---|---|---|
| **H2:** Pairwise join fanout + log-space residual learning improves `>460.5M` extrapolation | **SUPPORTED** | `confirmation_pos` `beyond_train_max` (`n=317`): `E11` vs `E3` ratio `0.1360`, `E12b` vs `E2` ratio `0.1133`, `E12b` vs `E4` ratio `0.6688` (all `p_Holm = 0.0007`) |
| **H3:** Nested `1k–100k` adaptive sampling improves empty-1k and zero-cardinality estimation | **SUPPORTED** | `empty_1k_bitmap` (`n=662`) ratio `0.7064`; `confirmation_zero` (`n=250`) ratio `0.1912` (both `p_Holm = 0.0007`) |
| **H4:** Combined MSCN (`E12b`) outperforms Combined Attention (`E12`) overall | **SUPPORTED** | `independent_test` (`p_Holm = 0.0022`) and `confirmation_pos` (`n=2,500`, Geo ratio `0.9709`, `p_Holm = 0.0015`; P95 ratio `0.8159`, `p = 0.0002`) |
| Leakage & unbiased workload design materially change benchmark rankings | **SUPPORTED** | Branch `01` canonicalization audit (`181/500` `scale`, `10/70` `job-light` overlaps) & `>460.5M` ceiling exposure |
| PostgreSQL 16.8 remains stronger than all learned models on `actual == 0` queries | **SUPPORTED** | `confirmation_zero` (`n=250`): `E0` Z-geo `1.47` vs `E12b` `4.00` (ratio `2.727`, `p_Holm = 0.0007`) |
| **H1:** Self-attention outperforms parameter-matched MSCN overall | **NOT SUPPORTED** | `E3` vs `E2` Geo tied (`1.0119`, `p_Holm = 0.232`), P95 significantly worse (`1.2440`, `p = 0.0001`); `E12` loses to `E12b` on both |
| **H5:** Combined Attention (`E12`) achieves better P95 on 3-join & 4-join queries | **CONTRADICTED** | Pooled `joins_3_and_4` (`n=1,000`): `E12` P95 `115.06` vs `E12b` `93.69` (`p_Holm = 0.0015`); `joins_4` (`n=500`): `201.88` vs `130.96` (`p = 0.0003`); `joins_3` alone (`n=500`) is **inconclusive** (`37.46` vs `30.45`, `p = 0.272`) |
| **H6:** Combining all 5 enhancements (`E12c`) beats simpler 3-pillar models | **CONTRADICTED** | `confirmation_pos` Geo `3.574` vs `E12b` `3.295` (`p_Holm = 0.0007`), P95 `74.70` vs `49.74` (`1.50×` higher) |
| Unbounded linear heads alone enable `>460.5M` extrapolation | **CONTRADICTED** | Branch `02`: `0` predictions above `460.5M` without analytical fanout anchor |
| Branch `09` claim that `independent_test` was never previously accessed | **CONTRADICTED (CORRECTED)** | Branch `01` (`cb70e51`) evaluated 3 baselines on `independent_test` |
| Standalone 3-join P95 difference between `E12` and `E12b` | **INCONCLUSIVE** | `confirmation_pos` `joins_3` (`n=500`): `37.46` vs `30.45`, ratio `1.230 [0.872, 1.685]`, `p = 0.272` |
| Overall median Q-error advantage between `E12` and `E12b` | **INCONCLUSIVE (OPPOSITE DIRECTIONS)** | `E12b` lower on `independent_test` (`1.97` vs `2.00`, `p = 0.503`); `E12` lower on `confirmation_pos` (`1.91` vs `1.98`, `p = 0.0477`, CI includes `1.0`) |
| Causal role of attention weights in JOB-light #59 failure | **INCONCLUSIVE (OBSERVATIONAL ONLY)** | `T:mc` alone `47.99%` (vs `7.69%` uniform) and `T:mc + P:mc` `69.35%` (vs `15.38%` uniform), but causal intervention was not established |
| End-to-end PostgreSQL SQL execution speedups & non-star schema transfer | **INCONCLUSIVE (UNTESTED)** | Not experimentally measured; explicitly left as future work |
