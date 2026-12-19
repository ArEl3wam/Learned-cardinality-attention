# Branch 04 — Explicit Structural Query and Table Features

**Branch:** `04-structural-features` (parent: `02-controlled-baselines`; independent sibling of `03-statistical-fanout`)  
**Objective:** Test whether augmenting MSCN and AttentionMSCN with explicit query-level, table-level, and predicate-level numerical features (strictly independent of pairwise join fanout statistics) improves accuracy and 3–4 join generalization, and identify via feature-group ablations which features help vs. hurt out-of-distribution.

---

## 1. Research Motivation

Standard MSCN and AttentionMSCN receive raw 1,000-bit sample bitmaps, one-hot table/column/operator/join indicators, and normalized predicate constants, but no explicit numerical summaries of query complexity (table/join/predicate counts), table sizes ($\ln N_T$), combined or individual predicate selectivities, or empty-bitmap indicators. Because `masked_mean` pooling discards set cardinality, models must implicitly infer query size and selectivity magnitudes from high-dimensional bitmaps.

---

## 2. Research Hypothesis

- **H4.1 (In-distribution & selectivity signal):** Explicit selectivity and table-size features reduce in-distribution (`synthetic`) and `job-light` Q-errors for both MSCN and AttentionMSCN.
- **H4.2 (OOD feature-shift caution):** Token-level features (table log cardinality, local selectivity, empty indicator) remain in-distribution on 3–4 joins and should generalize safely, whereas raw query-level counts (`num_joins`, `num_tables`) shift out-of-distribution beyond `[0, 2]` joins and may cause extrapolation instability if fed directly into an MLP without a multiplicative prior.

---

## 3. Mathematical Formulation

Four independently configurable feature groups are extracted using ONLY query syntax, base-table cardinalities $N_T$ from `data/column_min_max_vals.csv`, and 1,000-row sample bitmaps (never pairwise join statistics or actual query labels):

1. **`query_counts` (6 dims, query-level):**
   $$\big[|T|,\; |J|,\; |P|,\; |P|/\max(|T|,1),\; |T_{\text{filt}}|,\; |T_{\text{empty}}|\big]$$
2. **`query_sel` (4 dims, query-level):**
   $$\big[\min_i s_i,\; \max_i s_i,\; \bar{s},\; \sum_{i=1}^{|T|} \ln\max(s_i, \epsilon)\big], \quad \epsilon = \frac{0.5}{1000} = 5 \times 10^{-4}$$
3. **`table_struct` (6 dims per table token $i$):**
   $$\big[\ln N_{T_i},\; |P_i|,\; s_i,\; \ln\max(s_i, \epsilon),\; \min_{p \in P_i} s_p,\; \mathbb{I}[m_i = 0]\big]$$
4. **`pred_struct` (2 dims per predicate token $p$):**
   $$\big[s_p,\; \ln\max(s_p, \epsilon)\big]$$

**Normalization:** Every continuous feature group is z-score standardized ($\tilde{x} = (x - \mu_{\text{train}}) / \max(\sigma_{\text{train}}, 10^{-6})$) using mean and standard deviation computed **strictly over valid (unpadded) tokens of the 90,000 training split**. Padded and dummy empty-predicate positions remain strictly zero.

---

## 4. Architecture

- `StructuralMSCN` and `StructuralAttentionMSCN` (`lca/research/structural_features.py`):
  - Table features concatenate to each table token (`1006 -> 1012` dims); predicate features concatenate to each predicate token (`13 -> 15` dims).
  - Query-level features (10 dims when both query groups are active) pass through a 2-layer `query_mlp` (`10 -> 64 -> 64`) whose output concatenates with the three pooled set vectors (`[h_sample, h_pred, h_join, h_query]`) before the final regression head.
  - Disabling all feature groups (`groups=()`) restores exact baseline dimensions `(1006, 13, 6)` and 6-tensor forward pass.
- **Parameter counts:**
  - `mscn-struct` (`hid=256`): `680,961` params (+23,296 vs. `mscn-stable`'s `657,665`)
  - `mscn-matched-struct` (`hid=368`): `1,224,049` params (+31,360 vs. `mscn-matched`'s `1,192,689`)
  - `attn-struct` (`hid=256`): `1,208,833` params (+23,296 vs. `attn-stable`'s `1,185,537`)
  - `attn-struct-table` (token-only): `1,187,585` params (+2,048 params!)

---

## 5. Implementation Details

- `lca/research/structural_features.py`: feature extractor, train-only `StructuralNormalizer` (serialized in checkpoints), encoding pipeline, and `StructuralMSCN` / `StructuralAttentionMSCN`.
- `lca/research/branch04_structural.py`: smoke test, `independent_dev` feature-group ablations (`counts`, `query`, `table`, `all`), 3-seed controlled training and evaluation, JSONL persistence, and plots.
- `tests/test_structural_features.py`: unit tests verifying feature values, normalization, exact permutation invariance, exact padding invariance, and baseline backward compatibility.

---

## 6. Differences from Parent Branch (`02-controlled-baselines`)

- Strictly independent of `03-statistical-fanout` (no pairwise join statistics imported or used).
- Added `lca/research/structural_features.py`, `lca/research/branch04_structural.py`, and `tests/test_structural_features.py`.

---

## 7. Experimental Setup

- Identical `seed42` materialized samples, 90k/10k train/val split, 100 epochs, `qerror` loss + `sigmoid` head, `seeds = 1, 2, 3` as Branch 02.
- Feature-group ablations evaluated on `independent_dev` (`seed=1`); main models (`mscn-struct`, `mscn-matched-struct`, `attn-struct`) trained and evaluated across all 3 seeds on `synthetic`, `scale` (orig + clean), `job-light` (orig + clean), `independent_dev`, and `independent_dev_zero`.

---

## 8. Reproduction Commands

```bash
uv run pytest tests/test_structural_features.py -v
uv run python -m lca.research.branch04_structural --smoke
uv run python -m lca.research.branch04_structural --seeds 1 2 3
```

---

## 9. Results

### 9.1 Feature-Group Ablation on `independent_dev` (Seed 1, AttentionMSCN)

| Variant | Active Feature Groups | Params | Median | Geo Mean | P95 | P99 |
|---|---|---:|---:|---:|---:|---:|
| `attn-stable` (baseline) | *(none)* | 1,185,537 | 2.47 | 5.42 | 484.90 | 2,765.80 |
| `attn-struct-counts` | `query_counts` | 1,206,529 | 3.00 | 6.61 | 541.49 | 4,085.81 |
| `attn-struct-query` | `query_counts + query_sel` | 1,206,785 | 2.75 | 5.63 | 428.97 | 3,559.91 |
| **`attn-struct-table`** | **`table_struct + pred_struct`** | **1,187,585** | **2.43** | **5.12** | **283.99** | **2,663.36** |
| `attn-struct` (all) | all 4 groups | 1,208,833 | 2.54 | 5.48 | 402.46 | 3,775.30 |

### 9.2 Controlled 3-Seed Evaluation (Leakage-Filtered P95, mean ± std)

| Model | Params | `synthetic` P95 | `scale` (clean) P95 | `job-light` (clean) P95 | `independent_dev` P95 |
|---|---:|---:|---:|---:|---:|
| `postgres` | 0 | 31.02 | 919.22 | 1,039.91 | 994.77 |
| `mscn-stable` | 657,665 | 7.48±0.13 | 268.50±0.98 | 302.95±30.01 | 500.09±16.61 |
| `mscn-struct` (E6) | 680,961 | 6.94±0.08 | 274.04±112.81 | 131.65±42.87 | 399.30±191.86 |
| `mscn-matched` | 1,192,689 | 7.44±0.04 | 248.36±7.61 | 258.81±15.99 | 462.51±24.79 |
| `mscn-matched-struct` | 1,224,049 | **6.62±0.09** | 381.75±56.65 | 115.97±23.35 | 568.65±56.11 |
| `attn-stable` | 1,185,537 | 6.95±0.08 | 289.54±19.90 | 286.90±19.81 | 435.89±38.65 |
| `attn-struct` (E7) | 1,208,833 | 6.74±0.09 | **241.19±15.83** | **110.35±23.13** | **399.02±28.11** |

### 9.3 Paired Bootstrap Comparisons (Clean Queries)

- **`synthetic` (in-distribution):** Structural features yield highly significant improvements on every architecture: `mscn-struct` vs `mscn-stable` (`geo_ratio=0.949 [0.942, 0.956], p<0.001`), `mscn-matched-struct` vs `mscn-matched` (`0.947, p<0.001`), `attn-struct` vs `attn-stable` (`0.983 [0.978, 0.989], p<0.001`).
- **`job-light` (clean):** `attn-struct` reduces P95 by **62%** (`286.9 → 110.4`, paired P95 ratio `0.287 [0.176, 0.942]`), and `mscn-struct` cuts P95 by **57%** (`303.0 → 131.7`, `geo_ratio=0.779, p=0.011`).
- **`scale` (clean) & `independent_dev`:** Full structural features (`all`) help `attn-struct` moderately (`scale` P95 `289.5 → 241.2`, `ind_dev` `435.9 → 399.0`) but **degrade** `mscn-matched-struct` (`scale` P95 `248.4 → 381.8`, `ind_dev` `462.5 → 568.7`) and inflate seed variance on `mscn-struct` (`±112.8` on `scale`, `±191.9` on `ind_dev`).

![Branch 04 structural features and dev ablation](results/04-structural-features/figures/fig_04_structural_features.png)

---

## 10. Failure Analysis

1. **Why raw `query_counts` hurt OOD generalization (Hypothesis H4.2 confirmed):** During training, `num_joins` only takes values in $\{0, 1, 2\}$. On 3–4 join queries, standardized `num_joins` shifts to $+2.4\sigma$ and $+3.6\sigma$, causing arbitrary MLP extrapolation in `query_mlp`. As a result, `attn-struct-counts` degrades `independent_dev` geo-mean (`5.42 → 6.61`) and P95 (`484.9 → 541.5`), whereas **token-level `attn-struct-table` (no OOD query counts)** stays strictly in-distribution and slashes `independent_dev` P95 from **`484.9 → 284.0` (−41%)** with only +2,048 parameters.
2. **JOB-light Query #59 (`actual = 191,935`):** Adding structural features (specifically table log-cardinalities and individual/combined selectivities) reduces `attn` Q-error from `4,569.9` (`pred=42`) to `892.7` (`pred=215`) and `mscn-matched` from `845.5` (`pred=227`) to `151.6` (`pred=1,266`), showing that explicit empty-bitmap indicators and table sizes partially mitigate collapse onto the zero-match `mc` table.

---

## 11. Limitations

- Because the `sigmoid` ceiling (`460.5M`) and fixed training range remain active, structural features alone cannot resolve multi-billion-row 4-join extrapolation.
- Including unbounded count scalars (`num_tables`, `num_joins`) without a multiplicative prior introduces OOD covariate shift; Branch 08 should specifically compare token-only structural features (`table_struct + pred_struct`) against all structural features when combined with residual fanout learning.

---

## 12. Conclusions

Both **H4.1** and **H4.2** are confirmed. Structural features significantly improve in-distribution accuracy and slash `job-light` P95 by ~60% for both MSCN and AttentionMSCN, while the feature-group ablation uncovers a critical design principle: **in-distribution token-level structural features (`table_struct + pred_struct`) provide clean OOD gains (−41% P95 on `independent_dev`), whereas raw OOD count scalars (`query_counts`) cause extrapolation instability.**
