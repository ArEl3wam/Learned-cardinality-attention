# Learned Cardinality Estimation with Residual Fanout, Adaptive Sampling, and Attention

> **External Reviewer Entry Point:** Start at [`docs/research/INDEPENDENT_REVIEW.md`](docs/research/INDEPENDENT_REVIEW.md) and [`docs/research/REPRODUCE.md`](docs/research/REPRODUCE.md).  
> **Offline Verification:** Every aggregate metric, stratified breakdown, workload fingerprint, and paired statistical test across all 21 estimators and 10 workloads (`92,778` metric checks + `2,736` paired statistical checks = `95,514` checks; `34` SHA-256 checksummed files) can be independently verified from GitHub alone using only Python `>= 3.11` and NumPy (`python scripts/verify_research_results.py --all`), without PostgreSQL, PyTorch, GPUs, or binary checkpoints.

---

## 1. Research Problem and Motivation

Cardinality estimation predicts the number of output rows $C(Q)$ of a SQL query $Q$ prior to execution and is a core input to relational query optimization. Traditional database optimizers rely on single-column histograms, most-common-value (MCV) lists, and independence assumptions that often incur multi-order-of-magnitude underestimation on multi-table joins.

Learned query-driven estimators such as **MSCN** (Kipf et al., CIDR 2019) learn directly from query features and per-table 1,000-row sample bitmaps. However, systematic evaluation on the real IMDb PostgreSQL 16.8 database (`62,121,470` rows across 6 tables) exposes three structural failure modes when neural models trained only on 0–2 joins (`data/train.csv[:90000]`, maximum training cardinality $C_{\max}^{\text{train}} = 460{,}456{,}073$) are evaluated on unbiased 0–4 join queries:

1. **Out-of-distribution (OOD) label ceiling:** Direct neural predictors (both sigmoid-bounded and unbounded linear heads) fail to extrapolate multiplicative 3–4 join cardinalities above $C_{\max}^{\text{train}}$ (emitting `0` predictions above `460.5M` on unbiased test sets).
2. **Empty 1,000-row sample bitmaps:** Selective predicates frequently yield `0/1,000` matching rows in fixed 1k materialized samples (`24.3%–26.5%` of unbiased positive queries and `99.2%–100%` of zero-cardinality queries), removing selectivity signal.
3. **Evaluation methodology defects:** Legacy benchmarks (`scale`, `job-light`, `legacy_unseen`) contain canonical overlap with training queries (`181/500`, `10/70`, and `7/150` queries respectively) or estimator-dependent query filters (`pg_est <= 150M`) that mask high-cardinality failure modes.

This repository systematically evaluates **21 frozen estimators (`E0`–`E12c`)** across controlled parameter-matched baselines, five architectural/data enhancements, independent methodological corrections, offline reproducibility packaging, and a pre-registered fresh confirmation benchmark (`2,500` positive + `250` zero-cardinality queries).

---

## 2. Architectures Compared

### 2.1 Original MSCN Baseline (`E1_mscn_stable`, `E2_mscn_matched`)
**Multi-Set Convolutional Networks (MSCN)** represent each SQL query as three permutation-invariant sets — table tokens (one-hot table ID + 1,000-bit sample bitmap), join tokens (one-hot join edge), and predicate tokens (column, operator, normalized numeric value) — processed by independent two-layer set MLPs, aggregated via masked mean pooling per set, concatenated, and mapped through an output MLP to a normalized log-cardinality.
- **`E1_mscn_stable` (`657,665` parameters):** Original 256-dim MSCN architecture trained with Q-error loss and sigmoid output scaling.
- **`E2_mscn_matched` (`1,192,689` parameters):** Capacity-matched MSCN widened to match `AttentionMSCN`'s parameter count (`~1.19M`), isolating the effect of self-attention from model capacity.

### 2.2 AttentionMSCN (`E3_attn_stable`, `E12_comb_attn`) — Comparative Experiment
**`AttentionMSCN`** extends MSCN by projecting table, predicate, and join tokens into a shared embedding space and applying multi-head Transformer self-attention (4 heads, `1,185,537` parameters in `E3_attn_stable`) across all query tokens prior to masked mean pooling, enabling direct cross-element interactions between tables, predicates, and join edges. We retain `AttentionMSCN` and its enhanced variants (`E7`, `E8`, `E9`, `E9b`, `E11`, `E12`, `E12c`) as central comparative experiments to test whether cross-element self-attention improves upon parameter-matched DeepSets pooling under identical domain features.

### 2.3 Recommended Research Model: Combined MSCN (`E12b_comb_mscn`)
**`E12b_comb_mscn` (`1,208,657` parameters)** is the **recommended research model** based on both corrected historical evaluation and pre-registered fresh confirmation results. It combines three complementary components on the parameter-matched DeepSets `MSCN` backbone (`use_structural_features=False`, `use_relational_attention=False`):
1. **Training-only pairwise statistical join fanout** ($C_{\text{base}}^{\text{adapt}}$) as an analytical multiplicative prior;
2. **Unrestricted log-space residual estimation** ($\log \hat{C} = \log \max(C_{\text{base}}^{\text{adapt}}, 1) + f_\theta(X)$) trained with Huber loss ($\delta = 1.0$); and
3. **Nested adaptive sampling (`1k ⊂ 10k ⊂ 100k`)** feeding refined match counts $(m_i^{\text{used}}, N_i^{\text{used}})$ into both $C_{\text{base}}^{\text{adapt}}$ and the table encoder.

Compared with the identically configured Attention model (`E12_comb_attn`, `1,197,025` parameters), `E12b_comb_mscn` achieves lower overall geometric-mean and P95 Q-error on fresh confirmation queries (`p_Holm = 0.0015` and `p = 0.0002`), lower 4-join and pooled 3+4-join P95 Q-error (`p = 0.0003` and `p_Holm = 0.0015`), ~`3×` faster GPU training (`43.7 s` vs `130.6 s`), and `31%` lower single-query CPU latency excluding SQL parsing (`0.7111 ms` vs `1.0300 ms`).

---

## 3. Mathematical Formulation

### 3.1 Statistical Join Fanout (`lca/research/fanout.py`)
All unfiltered table cardinalities $N_T$ (from catalog metadata), 1-join cardinalities $J_i = |\text{title} \bowtie R_i|$, and pairwise 2-join cardinalities $J_{ij} = |\text{title} \bowtie R_i \bowtie R_j|$ are extracted exclusively from the training split (`data/train.csv[:90000]`). For a star join involving `title` and $k \ge 2$ child tables $R_1, \dots, R_k$:

- **Independence baseline (`E4b_stat_indep`):**
  $$\log J_{\text{indep}} = \log N_t + \sum_{i=1}^{k} \left(\log J_i - \log N_t\right)$$
- **Pairwise fanout prior (`E4_stat_pairwise`):**
  $$\log J_{\text{pair}} = \log N_t + \frac{1}{k - 1} \sum_{1 \le i < j \le k} \left(\log J_{ij} - \log N_t\right)$$

For single-table queries ($k = 0$), $\log J_{\text{est}} = \log N_T$; for 1-join queries ($k = 1$), $\log J_{\text{est}} = \log J_1$. Given per-table sample selectivities $\hat{s}_i$, the filtered analytical base estimate is:

$$\log C_{\text{base}} = \log J_{\text{est}} + \sum_{i} \log \hat{s}_i, \qquad C_{\text{base}} = \max\!\left(\exp(\log C_{\text{base}}),\, 1\right)$$

When a table has zero sample matches ($m_i = 0$ out of $N_i$ sampled rows), Laplace/Jeffreys half-count smoothing sets $\hat{s}_i = \alpha / N_i$ with $\alpha = 0.5$.

### 3.2 Nested Adaptive Sampling (`lca/research/adaptive_sampling.py`, `lca/research/combined.py`)
Using a deterministic nested reservoir (`seed42`, `1,000 ⊂ 10,000 ⊂ 100,000` rows per table; `22.80 MB` in-memory footprint), every table starts at the base `1k` sample. Whenever a table has $m_i^{(1\text{k})} \le \tau$ (default $\tau = 0$), predicates are re-evaluated on the `10k` tier and, if still empty, on the `100k` tier. The refined counts $(m_i^{\text{used}}, N_i^{\text{used}})$ supply both (a) refined selectivities $\hat{s}_i^{\text{adapt}}$ for $C_{\text{base}}^{\text{adapt}}$ and (b) 8 compact scalar table features (log selectivity, log sample size, match indicators, and tier flags) concatenated into each table token.

### 3.3 Unrestricted Log-Space Residual Learning (`lca/research/residual.py`)
Rather than predicting cardinality directly within a bounded training range, residual models predict an unrestricted additive correction $f_\theta(X)$ in natural log space over the analytical base estimate:

$$r_{\text{target}} = \log \max(C_{\text{actual}}, 1) - \max(\log C_{\text{base}}, 0)$$

$$\log \hat{C} = \text{clip}\!\left(\max(\log C_{\text{base}}, 0) + f_\theta(X),\; 0,\; 40\right), \qquad \hat{C} = \max\!\left(\text{round}(\exp(\log \hat{C})),\; 1\right)$$

Here `40.0` ($\exp(40) \approx 2.35 \times 10^{17}$) prevents float64 overflow while imposing no artificial ceiling at $C_{\max}^{\text{train}} \approx 4.60 \times 10^8$ (largest unfiltered 5-way IMDb join is $6.74 \times 10^{11}$, $\log \approx 27.2$). The neural head receives standardized training-only statistical context features (`StatContextNormalizer`) and is trained with Huber loss ($\delta = 1.0$) directly on $r_{\text{target}}$, where $|\hat{r} - r_{\text{target}}| = \log q(\hat{C}, C_{\text{actual}})$.

### 3.4 Evaluation Metrics
- **Positive-cardinality Q-error ($C_{\text{actual}} \ge 1$):** $q(\hat{C}, C) = \max(\max(\hat{C}, 1)/C,\; C/\max(\hat{C}, 1))$.
- **Zero-cardinality shifted Q-error ($C_{\text{actual}} = 0$, reported strictly separately):** $q_{\text{shifted}}(\hat{C}, 0) = \max(\hat{C}, 1) / \max(0, 1) = \max(\hat{C}, 1)$.

---

## 4. Experimental Methodology

- **Database & Training Split:** Real IMDb snapshot in PostgreSQL 16.8 (`62,121,470` rows, 6 tables, 20 B-tree indexes). Training: `data/train.csv[0:90000]` (0–2 joins, max cardinality `460,456,073`). Validation & checkpoint selection: `data/train.csv[90000:100000]` (lowest validation geometric-mean Q-error). All normalizers and pairwise join statistics are fit strictly on `train[:90000]`.
- **Frozen Models & Seeds:** 21 estimators total (`E0` PostgreSQL 16.8, `E4`/`E4b` deterministic statistical estimators, `E5` hybrid router backed by `E3`, and 17 standalone neural architectures trained across 3 identical seeds `{1, 2, 3}` = **51 unique `.pt` checkpoints**, all SHA-256 fingerprinted). Multi-seed metrics report arithmetic mean ± unbiased sample standard deviation (`ddof = 1`).
- **Benchmark Hygiene & Pre-Registered Confirmation:**
  - All workloads are audited via semantic SQL canonicalization (`lca/research/canonicalize.py`).
  - Historical `independent_test` (`n = 1,000`, seed `202602`, `679` direct / `321` exact grouped star count) and `independent_test_zero` (`n = 50`, seed `202702`, `50` direct) had previously been evaluated by 3 baselines (`postgres`, `mscn_s1`, `attn_s1`) on Branch `01` (never accessed during Branches `02`–`08`).
  - To independently confirm all findings on genuinely fresh queries, Branch `14` committed and pushed a frozen protocol (`protocol.json`, commit `786c31e`) **before** generating **`confirmation_pos`** (`2,500` positive queries = `500` per join `0..4`, seed `202614`, `1,721` direct / `779` exact grouped star count) and **`confirmation_zero`** (`250` zero-cardinality queries = `50` per join `0..4`, seed `202714`, `250` direct), strictly excluding canonical duplicates against all `106,857` unique prior queries and using zero PostgreSQL or model estimates for query filtering.
- **Statistical Testing:** Query-clustered paired bootstrap confidence intervals (`B = 10,000`, `seed = 42`, unit of observation = query, aligned directly to headline `seed_mean_of_metrics`) paired with two-sided query-level sign-flip permutation tests (`R = 10,000`, Phipson–Smyth `(1 + k)/(R + 1)` floor `0.0001`, exact `p = 1.0` on ties), Cohen's $d_z$, and Holm–Bonferroni multiple-comparison control ($\alpha = 0.05$).

---

## 5. Final Confirmation Results (`confirmation_pos`, $n = 2{,}500$; `confirmation_zero`, $n = 250$)

### 5.1 Core Focus Estimators (3-Seed Mean ± Sample Std `ddof = 1`)

| ID | Estimator | Params | `conf_pos` Median | `conf_pos` Geo (±std) | `conf_pos` P95 (±std) | 3-Join P95 (`n=500`) | 4-Join P95 (`n=500`) | `>460.5M` Geo / P95 (`n=317`) | Empty-1k Geo / P95 (`n=662`) | `conf_zero` Shifted Geo / P95 (`n=250`) | Original `ind_test` Geo / P95 (`n=1,000`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | `E0_postgres` | `0` | `4.11` | `9.61±0.00` | `1,491.9±0.0` | `552.5` | `9,046.3` | `133.2` / `5,267.1` | `19.09` / `6,608.1` | **`1.47` / `14.0`** | `8.69` / `1,022.7` |
| **E1** | `E1_mscn_stable` | `657,665` | `2.54` | `5.49±0.02` | `302.6±6.3` | `90.4` | `2,369.4` | `186.7` / `4,607.9` | `6.42` / `194.2` | `22.92` / `14,997.9` | `5.50` / `302.8` |
| **E2** | `E2_mscn_matched` | `1,192,689` | `2.48` | `5.27±0.15` | `281.1±24.7` | `91.2` | `2,158.3` | `170.3` / `4,176.5` | `6.24` / `173.2` | `25.41` / `16,502.7` | `5.29` / `280.8` |
| **E3** | `E3_attn_stable` | `1,185,537` | `2.47` | `5.34±0.10` | `349.7±28.1` | `79.2` | `2,367.5` | `160.6` / `3,294.9` | `6.75` / `283.4` | `18.43` / `13,629.2` | `5.32` / `343.4` |
| **E4** | `E4_stat_pairwise` | `0` | `3.13` | `6.15±0.00` | `315.7±0.0` | `85.1` | `835.2` | `28.9` / `376.1` | `24.37` / `1,389.5` | `38.29` / `43,584.1` | `5.74` / `207.0` |
| **E5** | `E5_stat_hybrid` | `1,185,537` | `2.21` | `3.99±0.00` | `108.4±3.1` | `48.6` | `392.2` | `28.7` / `358.2` | `6.75` / `283.4` | `18.43` / `13,629.2` | `3.87` / `86.0` |
| **E8** | `E8_attn_adaptive` | `1,187,585` | `2.02` | `4.71±0.08` | `296.9±19.1` | `75.1` | `2,331.0` | `161.6` / `3,492.0` | `4.77` / `112.4` | `3.52` / `190.9` | `4.91` / `303.1` |
| **E10b** | `E10b_mscn_matched_res` | `1,205,713` | `2.35` | `3.73±0.09` | `63.8±2.7` | `32.1` | `183.2` | `19.5` / `96.7` | `6.55` / `163.2` | `17.92` / `35,570.8` | `3.67` / `61.0` |
| **E11** | `E11_attn_residual` | `1,194,977` | `2.28` | `3.77±0.07` | `70.3±7.1` | `43.1` | `231.2` | `21.9` / `105.3` | `6.25` / `154.0` | `16.97` / `14,888.9` | `3.75` / `69.4` |
| **E12** | `E12_comb_attn` | `1,197,025` | **`1.91`** | `3.39±0.08` | `61.0±6.1` | `37.5` | `201.9` | `21.9` / `105.9` | `4.57` / `97.9` | `4.01` / `161.6` | `3.51` / `62.4` |
| **E12b** | **`E12b_comb_mscn`** *(Rec.)* | `1,208,657` | `1.98` | **`3.29±0.05`** | **`49.7±2.9`** | **`30.5`** | **`131.0`** | **`19.3` / `85.2`** | **`4.34` / `85.3`** | `4.00` / `176.9` | **`3.33` / `52.2`** |
| **E12c** | `E12c_comb_all5` | `1,199,117` | `1.98` | `3.57±0.17` | `74.7±4.3` | `48.5` | `289.5` | `23.2` / `120.9` | `4.90` / `133.7` | `4.60` / `237.9` | `3.65` / `73.3` |

*(Full 21-estimator tables across all 10 workloads are in [`docs/research/INDEPENDENT_REVIEW.md`](docs/research/INDEPENDENT_REVIEW.md) and [`docs/research/14-confirmation-benchmark.md`](docs/research/14-confirmation-benchmark.md).)*

### 5.2 Warm Single-Query Inference Latency (`n = 200` Stratified Queries, CPU)

| Model | Median Excl. Parse | P95 Excl. Parse | Median End-to-End (Incl. Parse / Network) | Extra Sample RAM |
|---|---:|---:|---:|---:|
| **E0** PostgreSQL 16.8 (`EXPLAIN`) | `0.3185 ms` *(plan)* | `1.1472 ms` *(plan)* | `0.5461 ms` *(EXPLAIN wall)* | `0.00 MB` |
| **E4** `E4_stat_pairwise` | `0.0605 ms` | `0.0791 ms` | `1.2445 ms` | `0.22 MB` |
| **E10b** `E10b_mscn_matched_residual` | `0.6336 ms` | `0.7103 ms` | `1.8145 ms` | `4.82 MB` |
| **`E12b_comb_mscn`** *(Recommended)* | **`0.7111 ms`** | **`0.9613 ms`** | **`1.9172 ms`** | `26.36 MB` |
| **E12** `E12_comb_attn` | `1.0300 ms` | `1.2498 ms` | `2.1990 ms` | `26.31 MB` |
| **E12c** `E12c_comb_all5` | `1.5032 ms` | `1.7539 ms` | `2.6735 ms` | `26.32 MB` |

---

## 6. Pre-Registered Research Hypotheses and Conclusions (`H1`–`H6`)

All ratios are `Model A / Model B` (`ratio < 1.0` favors `Model A`), with global Holm–Bonferroni correction across the `m = 7` pre-registered primary endpoints (`alpha = 0.05`):

| ID | Research Question | Primary Test (`A` vs `B`, Slice, Metric) | Ratio `[95% CI]` | `p_perm` | `p_Holm` (Global) | Conclusion |
|---|---|---|---|---:|---:|---|
| **H1** | Does attention outperform parameter-matched MSCN? | `E3` vs `E2` (`all_positive`, `n=2,500`, `geo_mean`) | `1.0119 [0.993, 1.031]` | `0.2319` | `0.2319` | **Not supported** (`E3` P95 is higher: `349.7` vs `281.1`, `p = 0.0001`) |
| **H2** | Does statistical fanout + residual learning improve `>460.5M` extrapolation? | `E11` vs `E3` (`beyond_train_max`, `n=317`, `geo_mean`) | `0.1360 [0.125, 0.148]` | `0.0001` | **`0.0007`** | **Supported** (`7.35×` Geo reduction; `E12b` also beats `E4` by `33%`, `p_Holm = 0.0007`) |
| **H3a** | Does adaptive sampling improve empty-1k positive queries? | `E8` vs `E3` (`empty_1k_bitmap`, `n=662`, `geo_mean`) | `0.7064 [0.652, 0.765]` | `0.0001` | **`0.0007`** | **Supported** (`29.4%` Geo reduction; `60.3%` P95 reduction) |
| **H3b** | Does adaptive sampling improve zero-cardinality queries? | `E8` vs `E3` (`zero_cardinality_shifted`, `n=250`, `geo_mean`) | `0.1912 [0.149, 0.243]` | `0.0001` | **`0.0007`** | **Supported** (`5.23×` shifted Geo reduction; PostgreSQL still leads at `1.47`) |
| **H4** | Does Combined MSCN (`E12b`) outperform Combined Attention (`E12`) overall? | `E12b` vs `E12` (`all_positive`, `n=2,500`, `geo_mean`) | `0.9709 [0.956, 0.986]` | `0.0005` | **`0.0015`** | **Supported** (`E12b` lower on Geo `p_Holm = 0.0015` and P95 `p = 0.0002`) |
| **H5** | Does Combined Attention (`E12`) achieve better P95 on 3–4 join queries? | `E12` vs `E12b` (`joins_3_and_4`, `n=1,000`, `p95`) | `1.2281 [1.054, 1.408]` | `0.0005` | **`0.0015`** | **Contradicted** (pooled 3+4-join & 4-join `p = 0.0003` favor `E12b`; **3-join alone inconclusive**, `p = 0.272`) |
| **H6** | Does combining all enhancements (`E12c`) beat simpler combined models? | `E12c` vs `E12b` (`all_positive`, `n=2,500`, `geo_mean`) | `1.0848 [1.066, 1.103]` | `0.0001` | **`0.0007`** | **Contradicted** (`E12c` underperforms `E12b` and `E12` across all tested slices) |

**Additional nuances:**
- Overall **median** Q-error did not favor the same combined model across workloads: `E12b` achieved the slightly lower median on `independent_test` (`1.97` vs `2.00`, `p = 0.503`, non-significant), whereas `E12` achieved the slightly lower median on `confirmation_pos` (`1.91` vs `1.98`, `p = 0.0477`, 95% bootstrap CI includes `1.0`).
- **Low-memory alternative:** `E10b_mscn_matched_residual` (`4.82 MB` extra RAM) retains `confirmation_pos` Geo `3.73` and P95 `63.75` (`0.6336 ms` CPU excl. parse) when zero-cardinality pruning is handled by catalog statistics.

---

## 7. Repository Structure

```text
Learned-cardinality-attention/
├── lca/
│   ├── models/
│   │   ├── mscn.py                 # Original & parameter-matched MSCN (DeepSets)
│   │   └── attention.py            # AttentionMSCN (4-head Transformer encoder)
│   ├── db/                         # PostgreSQL connector, SQLGlot parser, sample bitmaps
│   └── research/
│       ├── canonicalize.py         # Semantic SQL canonicalization & overlap auditing
│       ├── workloads.py            # Unbiased star-join workload & exact ground-truth generator
│       ├── fanout.py               # Training-only pairwise & independence statistical fanout
│       ├── structural_features.py  # Query/table/predicate structural features (Branch 04)
│       ├── adaptive_sampling.py    # Nested 1k ⊂ 10k ⊂ 100k sample store (Branch 05)
│       ├── relational_attention.py # 11-relation directed SQL attention biases/masks (Branch 06)
│       ├── residual.py             # Unrestricted log-space residual estimation (Branch 07)
│       ├── combined.py             # Unified CombinedConfig architecture (E12, E12b, E12c)
│       ├── counterfactuals.py      # AST-derived counterfactual generator & preservation checks
│       ├── metrics.py              # Query-clustered bootstrap CIs, permutation tests, Holm/BH
│       ├── runner.py               # Evaluation runner & metadata-validated PG EXPLAIN v2 cache
│       └── branch01..14_*.py       # Per-branch experiment, correction, export, and confirmation drivers
├── research_artifacts/             # Version-controlled offline verification corpus (34 files, 7.284 MB)
│   ├── artifact_inventory.json     # Full SHA-256 checksums & sizes for all 34 files
│   ├── workloads/                  # 8 historical workloads (.json.gz, 7,057 queries)
│   ├── predictions/                # Full-precision raw predictions for all 21 estimators (.csv.gz)
│   ├── metadata/                   # Model configs, 51 .pt SHA-256 hashes, PG/env metadata, summaries
│   ├── confirmation/               # Frozen protocol.json, confirmation_pos/zero, rejections, predictions
│   └── evidence/                   # Archived pytest logs (107 passed) & offline verification reports
├── scripts/
│   └── verify_research_results.py  # Standalone offline verifier (Python stdlib + NumPy only)
├── tests/                          # 107 automated unit, regression, tamper, & confirmation tests
├── docs/research/                  # Complete research reports, review guide, & reproduction manual
└── workloads/                      # Original Kipf et al. synthetic, scale, and job-light SQL sets
```

---

## 8. Installation and Reproduction

### 8.1 Offline Result Verification (GitHub Only — Python `>= 3.11` & NumPy Only)

```bash
git clone --branch 15-final-stabilization https://github.com/ArEl3wam/Learned-cardinality-attention.git
cd Learned-cardinality-attention
pip install numpy

# Full independent offline verification (all 10 workloads, H1-H6, 95,514 checks + 34 SHA-256 checksums)
python scripts/verify_research_results.py --all

# Fast integrity + SHA-256 inventory + all 92,778 metric checks (~4 seconds)
python scripts/verify_research_results.py --all --skip-paired
```

*(Branch `14-confirmation-benchmark` contains the exact same frozen `research_artifacts/` and passes the identical `95,514` checks.)*

### 8.2 Full Environment & Automated Test Suite

```bash
uv sync
uv run pytest tests/ -v   # 107 passed, 0 failed, 0 skipped
```

For optional live-database training or re-evaluation on IMDb PostgreSQL 16 (including database setup), see [`docs/DATABASE_INTEGRATION.md`](docs/DATABASE_INTEGRATION.md) and [`docs/research/REPRODUCE.md`](docs/research/REPRODUCE.md).

---

## 9. Research Documentation Index

- **Start here (external reviewers):** [`docs/research/INDEPENDENT_REVIEW.md`](docs/research/INDEPENDENT_REVIEW.md)
- **Overall project synthesis:** [`docs/research/RESEARCH_SUMMARY.md`](docs/research/RESEARCH_SUMMARY.md)
- **Offline verification guide:** [`docs/research/REPRODUCE.md`](docs/research/REPRODUCE.md)
- **Artifact inventory & SHA-256 index:** [`docs/research/ARTIFACT_INDEX.md`](docs/research/ARTIFACT_INDEX.md)
- **Branch lineage & fingerprint log:** [`docs/research/PROGRESS.md`](docs/research/PROGRESS.md)
- **Fresh confirmation protocol & report:** [`docs/research/14-confirmation-protocol.md`](docs/research/14-confirmation-protocol.md), [`docs/research/14-confirmation-benchmark.md`](docs/research/14-confirmation-benchmark.md)
- **Methodological corrections & reproducibility:** [`docs/research/10-evaluation-corrections.md`](docs/research/10-evaluation-corrections.md), [`docs/research/11-reproducibility.md`](docs/research/11-reproducibility.md)
- **Historical phase reports (preserved verbatim, with superseded notes marked):** Branches [`01`](docs/research/01-benchmark-corrections.md)–[`09`](docs/research/09-final-evaluation.md).

---

## 10. Limitations and Future Work

1. **No live optimizer integration:** Only offline Q-error and standalone Python/PyTorch inference timings were measured. **No production readiness or end-to-end PostgreSQL query execution speedups are claimed.** Integrating `E12b_comb_mscn` into a query optimizer (e.g., via compiled C++/ONNX inference hooks) and benchmarking execution plans remains future work.
2. **Static IMDb star-join scope:** All experiments cover read-only star joins rooted at `title` over 6 IMDb tables (`2013` snapshot). Generalization to cyclic/chain multi-key schemas (STATS-CEB, TPC-DS) and dynamic `INSERT`/`UPDATE`/`DELETE` data drift is untested.
3. **Zero-cardinality precision vs. database catalogs:** PostgreSQL 16.8 (`confirmation_zero` shifted Geo `1.47`, P95 `14.0`) remains sharper than all learned models (`E12b` shifted Geo `4.00`, P95 `176.9`), suggesting catalog/MCV fusion as a natural next step.
4. **Higher-order (3–5 way) join degree skew:** Pairwise fanout statistics still underestimate extreme 5-way unfiltered joins, leaving a ~`19–22×` median error floor on queries exceeding `460.5M`.
5. **Single-table timeout exclusions during confirmation generation:** `20 / 4,784` (`0.42%`) `confirmation_pos` candidates were single-table `cast_info` queries that exceeded the `800 ms` direct `COUNT(*)` timeout (where the multi-table grouped star-join fallback was inapplicable) and were logged in `confirmation_pos_rejections.json.gz`.

---

## 11. References and Credit

- **Kipf et al. (2019):** A. Kipf, T. Kipf, B. Radke, V. Leis, P. Boncz, and A. Kemper, *"Learned Cardinalities: Estimating Correlated Joins with Deep Learning,"* CIDR 2019. (Original MSCN architecture, training data, and encoding logic adapted from [andreaskipf/learnedcardinalities](https://github.com/andreaskipf/learnedcardinalities), MIT license.)
- **Zaheer et al. (2017):** M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Póczos, R. Salakhutdinov, and A. Smola, *"Deep Sets,"* NeurIPS 2017.
- **Vaswani et al. (2017):** A. Vaswani et al., *"Attention Is All You Need,"* NeurIPS 2017.
- **Leis et al. (2015):** V. Leis, A. Gubichev, A. Mirchev, P. Boncz, A. Kemper, and T. Neumann, *"How Good Are Query Optimizers, Really?,"* PVLDB 9(3), 2015. (IMDb / Join Order Benchmark.)
- **Phipson & Smyth (2010):** B. Phipson and G. K. Smyth, *"Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn,"* Statistical Applications in Genetics and Molecular Biology 9(1), 2010.
- **Holm (1979):** S. Holm, *"A Simple Sequentially Rejective Multiple Test Procedure,"* Scandinavian Journal of Statistics 6(2), 1979.

See [`LICENSE`](LICENSE) for license terms.
