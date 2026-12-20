# Branch 14 — Pre-Registered Fresh Confirmation Benchmark Protocol

> **Governance Status:** `FROZEN_PRE_REGISTRATION` — Committed and pushed to branch `14-confirmation-benchmark` **prior to generating or evaluating any confirmation query**.  
> **Machine-Readable Protocol:** [`research_artifacts/confirmation/protocol.json`](../../research_artifacts/confirmation/protocol.json)  
> **Protocol SHA-256:** `ffad4a12147d27e12a0fb00cd268407362750a0fa1b2d0fc976052d56af193a3`  
> **Parent Branch:** `11-reproducibility` (`5dedf41da2fcad52244287df21db6b6b71c2993e`)

---

## 1. Purpose & Pre-Registration Discipline

Branches `01`–`09` developed and evaluated 21 cardinality estimators (`E0`–`E12c`) across IMDb workloads, and Branch `10` corrected methodological and statistical defects (including documenting that `independent_test` had previously been accessed on Branch `01` by `postgres`, `mscn_s1`, and `attn_s1`). Branch `11` made all existing workloads, raw predictions, metadata, and metrics independently verifiable offline from GitHub alone.

The objective of Branch `14` is to perform an **independent, pre-registered confirmation experiment** on genuinely fresh IMDb queries that have **zero canonical overlap** with any previously generated training, validation, development, or evaluation workload.

### Hard Freeze Rules (Enforced Before Query Generation)
1. **Frozen Models & Hyperparameters:** Zero new architectures, zero retraining, zero hyperparameter edits, and zero routing/threshold changes. All 21 estimators (`E0`–`E12c`) are evaluated exactly as trained in Branches `02`–`08`.
2. **Frozen Checkpoints:** All **51 unique neural checkpoints** (`17` standalone trained architectures × `3` training seeds `{1, 2, 3}`; `E5_stat_hybrid` reuses `E3_attn_stable`'s 3 checkpoints; `E0_postgres`, `E4_stat_pairwise`, and `E4b_stat_indep` are deterministic) have their exact SHA-256 checksums locked in `protocol.json`. `lca/research/branch14_confirmation.py` cryptographically verifies all 51 `.pt` SHA-256 checksums plus both frozen sample fingerprints (`sample_1k`: `21221a1d...`, `nested_100k`: `244e6fbf...`) before running inference.
3. **Frozen Estimator Selection Rules:** Selection remains frozen from prior development evaluation (`independent_dev`): `E12b_comb_mscn` is the pre-selected primary combined MSCN architecture, and `E12_comb_attn` is the pre-selected primary combined Attention architecture. Confirmation results **must not** be used for model selection, tuning, or post-hoc threshold adjustment.
4. **Zero Model/Optimizer Filtering During Generation:** Neither PostgreSQL `EXPLAIN` estimates nor any learned model predictions are queried or used when accepting, rejecting, or selecting confirmation queries.
5. **Exact Ground-Truth Cardinalities Only:** Every query cardinality is computed exactly on the real IMDb PostgreSQL 16.8 database via direct `SELECT COUNT(*)` (`800 ms` timeout), falling back solely to algebraically exact `exact_grouped_star_count` via `GroupedStarCountCache` (`60,000 ms` timeout for positive; `30,000 ms` for zero). Every rejected candidate, timeout, and fallback is logged and archived.

---

## 2. Fresh Confirmation Workload Specification

| Split | Target Size | Join Stratification | Random Seed | Exact Ground-Truth Timeouts |
|---|---:|---|---:|---|
| `confirmation_pos` | `2,500` positive (`actual >= 1`) | Exact `500` queries per join count `0, 1, 2, 3, 4` | `202614` | Direct `800 ms` → Exact grouped `60,000 ms` |
| `confirmation_zero` | `250` zero (`actual == 0`) | Exact `50` queries per join count `0, 1, 2, 3, 4` | `202714` | Direct `800 ms` → Exact grouped `30,000 ms` |

### Strict Canonical Deduplication Scope
Every candidate query is parsed and canonicalized (`lca/research/canonicalize.py`), and rejected if its canonical signature matches **any** query in any of the 10 prior workloads (or earlier confirmation queries):
1. `data/train.csv[0:90000]` (`train_90k`)
2. `data/train.csv[90000:100000]` (`val_10k`)
3. `synthetic` (`5,000`)
4. `scale` (`500`)
5. `job-light` (`70`)
6. `legacy_unseen` (`162`)
7. `independent_dev` (`250`)
8. `independent_dev_zero` (`25`)
9. `independent_test` (`1,000`)
10. `independent_test_zero` (`50`)

All prior workload SHA-256 fingerprints are recorded verbatim in `protocol.json`.

---

## 3. Frozen Estimators Evaluated

All 21 estimators from the research matrix are evaluated across seeds `{1, 2, 3}` (where seeded), with primary reporting focus on the 11 core estimators:

| ID | Estimator | Family | Params | Checkpoints Frozen |
|---|---|---|---:|---:|
| `E0_postgres` | PostgreSQL 16.8 `EXPLAIN` | `postgres` | `0` | Deterministic (v2 validated cache) |
| `E1_mscn_stable` | Original MSCN (256-dim) | `base` | `657,665` | 3 `.pt` SHA-256 frozen |
| `E2_mscn_matched` | Parameter-matched MSCN (matched width) | `base` | `1,192,689` | 3 `.pt` SHA-256 frozen |
| `E3_attn_stable` | AttentionMSCN (4-head MHA) | `base` | `1,185,537` | 3 `.pt` SHA-256 frozen |
| `E4_stat_pairwise` | Statistical Pairwise Fanout | `stat` | `0` | Deterministic (training-only stats) |
| `E5_stat_hybrid` | Statistical Hybrid (routing `E4`/`E3`) | `hybrid` | `1,185,537` | Backed by frozen `E3` (3 seeds) |
| `E10b_mscn_matched_residual` | Parameter-matched MSCN Residual | `residual` | `1,205,713` | 3 `.pt` SHA-256 frozen |
| `E11_attn_residual` | Attention Residual | `residual` | `1,194,977` | 3 `.pt` SHA-256 frozen |
| `E12_comb_attn` | Combined Attention (Res + Adapt + Struct=off) | `combined` | `1,197,025` | 3 `.pt` SHA-256 frozen |
| `E12b_comb_mscn` | Combined MSCN (Res + Adapt + Struct=off) | `combined` | `1,208,657` | 3 `.pt` SHA-256 frozen |
| `E12c_comb_all5` | Combined All 5 Enhancements | `combined` | `1,199,117` | 3 `.pt` SHA-256 frozen |

The remaining 10 matrix estimators (`E3b_attn_unbounded`, `E4b_stat_indep`, `E6_mscn_struct`, `E6b_mscn_matched_struct`, `E7_attn_struct`, `E8_attn_adaptive`, `E8b_mscn_adaptive`, `E9_attn_relbias`, `E9b_attn_relmask`, `E10_mscn_residual`) are also evaluated identically across all 3 seeds (note: `E8_attn_adaptive` is directly required for H3).

---

## 4. Statistical Testing Protocol

- **Unit of Observation:** Individual query (`n = 2,500` for `all_positive`; `n = 250` for `zero_cardinality_shifted`; exact stratum count for stratified slices). Training seeds (`1, 2, 3`) are **never** pooled as independent queries.
- **Seed Aggregation:** For each metric, compute the metric per training seed over the slice and aggregate across seeds via arithmetic mean and unbiased sample standard deviation (`ddof = 1`).
- **Paired Confidence Intervals:** Query-clustered paired bootstrap with `B = 10,000` resamples (`seed = 42`, two-sided 95% CI) targeting the exact same `seed_mean_of_metrics` quantity as the headline tables.
- **Paired Significance Tests:** Two-sided query-level paired sign-flip permutation test (`R = 10,000`, `seed = 42`) with Phipson–Smyth finite-sample correction `(1 + k) / (R + 1)` (floor `p = 0.0001`), exact tie handling (`p = 1.0` for identical distributions), and Cohen's paired effect size `d_z` on per-query mean `log(Q-error)` differences.
- **Multiple-Comparison Control:** Holm–Bonferroni correction at family-wise `alpha = 0.05` applied:
  1. **Globally** across the **7 pre-registered primary endpoints** (`H1`, `H2`, `H3a`, `H3b`, `H4`, `H5`, `H6`), AND
  2. **Within each hypothesis** across all primary + secondary comparisons in that hypothesis family.

---

## 5. Pre-Registered Primary & Secondary Hypotheses (H1–H6)

In all ratios `Model A / Model B`, **`ratio < 1.0` favors Model A** (lower Q-error).

| ID | Research Question | Pre-Registered Primary Test (`Model A` vs `Model B`) | Slice | Primary Metric | Support Criterion |
|---|---|---|---|---|---|
| **H1** | Does attention outperform parameter-matched MSCN? | `E3_attn_stable` vs `E2_mscn_matched` | `all_positive` (`n=2,500`) | `geo_mean` | `ratio < 1.0` & `p_Holm < 0.05` |
| **H2** | Does statistical fanout with residual learning improve generalization beyond `train_max` (`>460.5M`)? | `E11_attn_residual` vs `E3_attn_stable` | `beyond_train_max` | `geo_mean` | `ratio < 1.0` & `p_Holm < 0.05` |
| **H3a** | Does adaptive sampling improve empty-1k-bitmap positive queries? | `E8_attn_adaptive` vs `E3_attn_stable` | `empty_1k_bitmap` | `geo_mean` | `ratio < 1.0` & `p_Holm < 0.05` |
| **H3b** | Does adaptive sampling improve zero-cardinality performance? | `E8_attn_adaptive` vs `E3_attn_stable` | `zero_cardinality_shifted` (`n=250`) | `geo_mean` | `ratio < 1.0` & `p_Holm < 0.05` |
| **H4** | Does combined MSCN (`E12b`) outperform combined Attention (`E12`) overall? | `E12b_comb_mscn` vs `E12_comb_attn` | `all_positive` (`n=2,500`) | `geo_mean` | `ratio < 1.0` & `p_Holm < 0.05` |
| **H5** | Does combined Attention (`E12`) achieve better P95 Q-error specifically on 3-join & 4-join queries? | `E12_comb_attn` vs `E12b_comb_mscn` | `joins_3_and_4` (`n=1,000`) | `p95` | `ratio < 1.0` & `p_Holm < 0.05` |
| **H6** | Does combining all enhancements (`E12c`) provide measurable benefits over simpler combined models? | `E12c_comb_all5` vs `E12b_comb_mscn` | `all_positive` (`n=2,500`) | `geo_mean` | `ratio < 1.0` & `p_Holm < 0.05` |

### Secondary / Diagnostic Pre-Registered Comparisons
- **H1 secondary:** `E11` vs `E10b` (`all_positive`), `E12` vs `E12b` (`all_positive`), `E3` vs `E1` (`all_positive`).
- **H2 secondary:** `E10b` vs `E2`, `E12b` vs `E2`, `E12` vs `E3`, `E12b` vs `E4`, `E12b` vs `E5`, `E12b` vs `E0` (all on `beyond_train_max`).
- **H3 secondary:** `E12` vs `E11` and `E12b` vs `E10b` on both `empty_1k_bitmap` and `zero_cardinality_shifted`; `E12b` vs `E0` on `zero_cardinality_shifted`.
- **H4 secondary:** `E12b` vs `E0`, `E12` vs `E0`, `E12b` vs `E5`, `E12b` vs `E10b` (all on `all_positive`).
- **H5 secondary:** Separate `joins_3` (`n=500`) and `joins_4` (`n=500`) comparisons for `E12` vs `E12b` (reporting both `p95` and `geo_mean`).
- **H6 secondary:** `E12c` vs `E12` (`all_positive`), `E12c` vs `E12b` and `E12c` vs `E12` on `joins_3_and_4`, `E12c` vs `E12b` on `beyond_train_max`, and `E12c` vs `E12b` on `zero_cardinality_shifted`.

---

## 6. Execution & Offline Verification Commands

```bash
# 1. Execute the frozen confirmation benchmark (live IMDb PostgreSQL + frozen checkpoints)
python -m lca.research.branch14_confirmation --run

# 2. Independently verify ALL original + confirmation workloads and H1-H6 offline
python scripts/verify_research_results.py --all
```
