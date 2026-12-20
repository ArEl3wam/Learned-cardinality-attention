# Branch 16 — Simple Residual Attention (Exploratory Simplification Study)

**Branch:** `16-simple-residual-attention` (branched from `15-final-stabilization`)  
**Experiment:** `attn-simple-residual` (exploratory single-seed study, `train_seed = 1`, `sample_seed = 42`)  
**Scope Notice:** This is a standalone exploratory study. The frozen confirmation benchmark (`research_artifacts/confirmation/`, hypotheses H1–H6) and all prior research branches and archived artifacts remain completely untouched.

---

## 1. Motivation

Our prior experiments established that pairing a statistical join fanout baseline with log-space residual learning (`E11: attn-residual`, Branch 07) and nested adaptive sampling (`E12: comb-res-adapt`, Branch 08) substantially outperforms direct neural cardinality estimation (`E3: attn-stable`, Branch 02) on out-of-distribution 3–4 join queries and cardinalities above the training maximum (`460,456,073`).

However, the full research stack carries considerable conceptual and implementation overhead for an MSc course presentation and oral defense:

- Extracting 15 unfiltered 1-join and pairwise 2-join cardinalities from training labels (`data/train.csv[:90000]`) and combining them via a geometric-mean pairwise exponent $1/(k - 1)$
- Conditional empty-bitmap fallback switching (`c > 0 ? c / N : 0.5 / N`)
- Nested three-tier adaptive sampling (`1k ⊂ 10k ⊂ 100k`) with 8 auxiliary normalized features

The Branch 08 ablation `ablate-core-no-pairwise` (`independent_dev` seed 1: Median `2.14`, Geo Mean `3.88`, P95 `114.85`) hinted that even without pairwise fanout, an independence baseline plus residual learning still substantially improves over `E3` (`Geo 5.42`, `P95 484.90`). That ablation, however, still retained adaptive 100k sampling and conditional empty-bitmap fallback.

**Exploratory question:** Can a radically simplified statistical estimator—using **only** base table cardinalities from `data/column_min_max_vals.csv`, the original fixed 1,000-row sample bitmaps, uniform Jeffreys smoothing, and a single branching-free log-space independence formula—combined with the existing `ResidualAttentionMSCN` architecture still deliver meaningful improvements over `E3: Attention Stable` in both geometric mean and P95 Q-error on `independent_dev`?

---

## 2. Simplified Mathematical Formulation

### 2.1 Statistical Base Estimator

For any query $Q$ referencing participating tables $T_1, \dots, T_m$ ($m \ge 1$) with $k = m - 1$ star joins on the central `title` table, we use **only**:

1. Base table cardinalities $N_i$ from `data/column_min_max_vals.csv` (`title`: 2,528,312; `movie_companies`: 2,609,129; `cast_info`: 36,244,344; `movie_info`: 14,835,720; `movie_info_idx`: 1,380,035; `movie_keyword`: 4,523,930)
2. Original fixed 1,000-row `seed42` sample bitmaps $\mathbf{b}_i \in \{0, 1\}^{1000}$
3. Query table identities and number of joins $k = m - 1$

Under uniform key-independence across the IMDb star-join schema, the base cardinality estimate is:

$$C_{\text{base}}(Q) = \frac{\prod_{i=1}^{m} (N_i \cdot s_i)}{N_{\text{title}}^{k}}$$

Every table bitmap—including fully matching bitmaps ($1000/1000$) and empty bitmaps ($0/1000$)—uses uniform Jeffreys smoothing with no conditional fallback branch:

$$s_i = \frac{\text{matched\_rows}_i + 0.5}{\text{sample\_size}_i + 1}$$

The entire calculation runs in natural log space along a single consistent path (which naturally handles single-table queries on any of the six tables when $k = 0$):

$$\log J(Q) = \sum_{i=1}^{m} \ln(N_i) - k \ln(N_{\text{title}})$$

$$\log C_{\text{base}}(Q) = \max\!\left(\log J(Q) + \sum_{i=1}^{m} \ln(s_i),\; 0.0\right)$$

The core implementation in [`lca/research/simple_residual.py`](../../lca/research/simple_residual.py) is 17 lines of straightforward arithmetic:

```python
def statistical_estimate_components(tables, bitmaps, table_sizes):
    log_j = 0.0
    log_sel = 0.0
    num_empty = 0
    for table, bitmap in zip(tables, bitmaps):
        matches = int(np.sum(bitmap))
        if matches == 0:
            num_empty += 1
        selectivity = (matches + 0.5) / (len(bitmap) + 1)
        log_j += math.log(table_sizes[canonical_table_name(table)])
        log_sel += math.log(selectivity)
    num_joins = len(tables) - 1
    log_j -= num_joins * math.log(table_sizes["title"])
    log_c_base = max(log_j + log_sel, 0.0)
    return log_c_base, log_j, log_sel, num_empty
```

Notice that `num_empty` is counted strictly as an informational neural input feature and never alters `selectivity`, `log_j`, or `log_c_base`.

### 2.2 Residual Neural Formulation

Reusing `ResidualAttentionMSCN` from [`lca/research/residual.py`](../../lca/research/residual.py) unchanged:

- **5-dimensional statistical context** (all derived from the simplified estimator and standardized using training-only mean and standard deviation over `data/train.csv[:90000]`):
  1. `any_empty_bitmap` $\in \{0, 1\}$ (informational indicator only)
  2. `frac_empty_bitmaps` $= \text{num\_empty} / m$
  3. `mean_log_selectivity` $= \frac{1}{m}\sum_{i=1}^{m} \ln(s_i)$
  4. $\log C_{\text{base}}(Q)$
  5. $\log J(Q)$ (unfiltered independence estimate)
- **Residual target:** $r_{\text{target}}(Q) = \ln(\max(C_{\text{actual}}(Q), 1)) - \log C_{\text{base}}(Q)$
- **Training objective:** Huber loss ($\delta = 1.0$) on $\hat{r}(Q) - r_{\text{target}}(Q)$
- **Inference & numerical guard:**
  $$\hat{C}(Q) = \max\!\Big(\text{round}\big(\exp(\text{clip}(\log C_{\text{base}}(Q) + \hat{r}(Q),\; 0.0,\; 40.0))\big),\; 1\Big)$$

---

## 3. Differences from E3 and E11

| Component | E3: `attn-stable` | E11: `attn-residual` (Branch 07) | Branch 16: `attn-simple-residual` |
|---|---|---|---|
| **Backbone** | `AttentionMSCN` (`hid=256`, 1 Pre-LN layer, 4 heads, dropout 0.1, masked mean pool) | `ResidualAttentionMSCN` (same backbone + 5→32→32 `stat_mlp`) | `ResidualAttentionMSCN` (exact same architecture) |
| **Parameter count** | 1,185,537 | 1,194,977 | 1,194,977 |
| **Output head** | `sigmoid` bounded to `[1, 460.5M]` | Unrestricted linear (zero-init bias) | Unrestricted linear (zero-init bias) |
| **Loss function** | Normalized Q-error loss | Log-residual Huber ($\delta = 1.0$) | Log-residual Huber ($\delta = 1.0$) |
| **Unfiltered join prior** | None | Catalog $N_i$ + 5 unfiltered 1-join + 10 pairwise 2-join counts extracted from `train[:90k]` labels + $1/(k-1)$ exponent | **Catalog $N_i$ only**: $\sum \ln N_i - k \ln N_{\text{title}}$ |
| **Selectivity smoothing** | Raw 1k bitmap input only | Conditional: $m/1000$ if $m > 0$, else $0.5/1000$ | **Uniform Jeffreys**: $(m + 0.5) / (1000 + 1)$ for all bitmaps |
| **Empty-bitmap handling** | Neural input only | Conditional fallback path + neural indicator | **Neural indicator only** (single estimator path) |
| **Adaptive sampling / structural / relational** | None | None | None |

---

## 4. Experimental Setup

- **Data & Samples:** Identical 90,000 / 10,000 train/validation split of `data/train.csv` with verified `seed42` 1,000-row materialized sample bitmaps (`db_artifacts/datasets/seed42/train.bitmaps`, sample fingerprint `21221a1d017099d2fe8b800c86f1449f61b860ebc31d3ce045af484fe423b668`).
- **Training (single run, `seed = 1`):** 100 epochs, batch size 1024, Adam (`lr = 0.001`), 5-epoch linear warmup, cosine LR decay to `0.01 * lr`, gradient norm clipping `1.0`, mini-batch shuffling enabled, best validation checkpoint restored by validation geometric-mean Q-error.
- **Hardware:** NVIDIA GeForce RTX 3060 Ti (8 GiB VRAM), PyTorch 2.14.1+cu126.
- **Baselines:** Reused archived `seed = 1` predictions from `research_artifacts/predictions/{workload}.csv.gz` for `E3_attn_stable` and `E11_attn_residual`, verifying exact `query_id` and `actual` alignment on every query.
- **Evaluation Workloads:** `synthetic` ($n=5{,}000$), `scale` (original $n=500$, overlap-filtered $n=319$), `job-light` (original $n=70$, overlap-filtered $n=60$), `independent_dev` ($n=250$), and `independent_dev_zero` ($n=25$, shifted Q-error $\max(\hat{C}, 1) / \max(C, 1) = \max(\hat{C}, 1)$).
- **Local checkpoint:** Kept locally (git-ignored) at `db_artifacts/research_models/seed42/attn-simple-residual/seed1.pt`.

### Reproduction Command

```powershell
# Run focused unit tests
.\.venv\Scripts\pytest.exe tests/test_simple_residual.py -v

# Train attn-simple-residual (seed 1) and run full evaluation + compact artifact export
.\.venv\Scripts\python.exe -m lca.research.branch16_simple_residual --seed 1

# Re-run evaluation only from the saved local checkpoint
.\.venv\Scripts\python.exe -m lca.research.branch16_simple_residual --seed 1 --eval-only
```

---

## 5. Results and Comparison

### 5.1 Model Summary (Training Seed 1)

| Estimator | Params | Train Time (s) | Best Epoch | Val Geo Mean | `ind_dev` Preds `>460.5M` | `ind_dev` Max Pred |
|---|---:|---:|---:|---:|---:|---:|
| `E3_attn_stable` | 1,185,537 | 132.54 | 99 | — | 0 | 290,353,053 |
| `E11_attn_residual` (Pairwise) | 1,194,977 | 130.39 | 90 | — | 13 | 7,135,721,024 |
| `simple_stat` (Estimator alone) | 0 | 0.00 | — | — | 0 | 391,726,886 |
| **`attn_simple_residual`** | **1,194,977** | **133.25** | **95** | **1.4231** | **9** | **2,256,423,492** |

Training cost (`133.25 s`) and parameter count (`1,194,977`) are virtually identical to `E3` (`132.54 s`) and `E11` (`130.39 s`). On the 10,000-query validation split (`data/train.csv[90000:]`), `attn-simple-residual` reaches Median `1.049`, Geo Mean `1.4231`, and P95 `7.87`.

### 5.2 Headline Results Across All Evaluation Workloads (Seed 1)

| Workload (Subset) | Estimator | Median | Geo Mean | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|
| **`synthetic`** ($n=5{,}000$) | `E3_attn_stable` | 1.09 | 1.44 | 6.90 | **31.00** | **1,283.38** |
| | `E11_attn_residual` | **1.05** | 1.40 | **6.26** | 32.48 | 2,441.12 |
| | `simple_stat` | 2.16 | 3.79 | 179.38 | 2,299.26 | 59,206.91 |
| | **`attn_simple_residual`** | **1.05** | **1.38** | 6.34 | 35.00 | 2,036.12 |
| **`scale` (original)** ($n=500$) | `E3_attn_stable` | 1.23 | 3.13 | 207.79 | 710.58 | 2,936.66 |
| | `E11_attn_residual` | **1.09** | **2.33** | **36.87** | **75.11** | **331.01** |
| | `simple_stat` | 2.52 | 6.23 | 634.50 | 2,003.42 | 167,333.29 |
| | **`attn_simple_residual`** | 1.10 | 2.51 | 71.09 | 158.31 | 754.40 |
| **`scale` (overlap-filtered)** ($n=319$) | `E3_attn_stable` | 2.98 | 5.34 | 287.34 | 833.99 | 2,936.66 |
| | `E11_attn_residual` | 2.68 | **3.59** | **47.21** | **98.66** | **331.01** |
| | `simple_stat` | 6.80 | 13.28 | 948.20 | 2,168.03 | 167,333.29 |
| | **`attn_simple_residual`** | **2.65** | 4.03 | 109.56 | 182.45 | 754.40 |
| **`job-light` (original)** ($n=70$) | `E3_attn_stable` | **2.25** | 4.37 | 274.69 | 1,818.38 | 4,569.88 |
| | `E11_attn_residual` | 2.31 | **3.71** | **85.38** | **636.95** | 1,066.31 |
| | `simple_stat` | 7.01 | 10.13 | 250.68 | 683.26 | **1,039.78** |
| | **`attn_simple_residual`** | 2.40 | 3.80 | 118.58 | 1,169.69 | 2,063.82 |
| **`job-light` (overlap-filtered)** ($n=60$) | `E3_attn_stable` | **2.83** | 5.54 | 310.00 | 2,217.15 | 4,569.88 |
| | `E11_attn_residual` | 3.13 | **4.57** | **97.02** | **699.17** | 1,066.31 |
| | `simple_stat` | 11.57 | 12.57 | 291.77 | 734.93 | **1,039.78** |
| | **`attn_simple_residual`** | 3.43 | 4.71 | 145.77 | 1,299.27 | 2,063.82 |
| **`independent_dev`** ($n=250$) | `E3_attn_stable` | 2.47 | 5.42 | 484.90 | 2,765.80 | 3,738.80 |
| | `E11_attn_residual` | **2.35** | **3.58** | **49.41** | **103.51** | **958.46** |
| | `simple_stat` | 7.16 | 13.03 | 1,148.52 | 7,544.59 | 28,250.39 |
| | **`attn_simple_residual`** | 2.60 | **4.38** | **135.22** | 316.57 | 5,182.98 |
| | *Ref: `ablate-core-no-pairwise`\* (adapt 100k)* | *2.14* | *3.88* | *114.85* | *290.00* | *824.24* |
| **`independent_dev_zero`** ($n=25$, shifted) | `E3_attn_stable` | 2.00 | **11.34** | **4,948.20** | 91,311.96 | 118,287.00 |
| | `E11_attn_residual` | **1.00** | 13.53 | 7,045.40 | 1,216,195.08 | 1,597,605.00 |
| | `simple_stat` | **1.00** | 22.62 | 21,669.46 | **38,353.30** | **43,340.40** |
| | **`attn_simple_residual`** | 2.00 | 16.34 | 9,609.00 | 239,290.28 | 311,213.00 |

\*`ablate-core-no-pairwise` from Branch 08 is shown strictly for historical context; it retained 100k nested adaptive sampling and conditional empty-bitmap fallback, so it is not equivalent to Branch 16.

![Branch 16 P95 comparison across workloads and 0-4 joins](results/16-simple-residual-attention/figures/fig_16_simple_residual.png)

### 5.3 Paired Statistical Significance (Clean Queries, Seed 1, 10,000 Resamples / Permutations)

| Workload ($n$) | Comparison (`attn_simple_residual` vs.) | Win Rate | Geo Ratio (95% CI) | Geo $p$-value | P95 Ratio (95% CI) | P95 $p$-value |
|---|---|---:|---|---:|---|---:|
| `synthetic` (5,000) | `E3_attn_stable` | 64.2% | **0.9587** [0.9500, 0.9671] | **0.00010** | 0.9186 [0.8262, 1.0181] | 0.11879 |
| | `E11_attn_residual` | 51.2% | **0.9910** [0.9849, 0.9971] | **0.00270** | 1.0117 [0.9202, 1.0774] | 0.78772 |
| | `simple_stat` | 88.1% | **0.3648** [0.3504, 0.3792] | **0.00010** | **0.0353** [0.0284, 0.0465] | **0.00010** |
| `scale` clean (319) | `E3_attn_stable` | 69.6% | **0.7532** [0.6953, 0.8158] | **0.00010** | **0.3813** [0.2376, 0.4845] | **0.00010** |
| | `E11_attn_residual` | 39.5% | 1.1209 [1.0620, 1.1824] | 0.00010 | 2.3209 [1.6995, 2.8784] | 0.00010 |
| | `simple_stat` | 89.7% | **0.3031** [0.2618, 0.3483] | **0.00010** | **0.1155** [0.0667, 0.1439] | **0.00010** |
| `job-light` clean (60) | `E3_attn_stable` | 65.0% | 0.8503 [0.7135, 1.0099] | 0.06869 | 0.4702 [0.2402, 1.3935] | 0.24927 |
| | `E11_attn_residual` | 45.0% | 1.0311 [0.9566, 1.1072] | 0.41996 | 1.5024 [0.9642, 1.7526] | 0.24927 |
| | `simple_stat` | 90.0% | **0.3747** [0.2971, 0.4786] | **0.00010** | 0.4996 [0.1312, 4.5094] | 0.27327 |
| `independent_dev` (250) | `E3_attn_stable` | 65.2% | **0.8082** [0.7190, 0.9141] | **0.00080** | **0.2789** [0.1568, 0.6263] | **0.00040** |
| | `E11_attn_residual` | 33.6% | 1.2237 [1.1414, 1.3206] | 0.00010 | 2.7367 [1.6759, 3.8593] | 0.00010 |
| | `simple_stat` | 84.4% | **0.3365** [0.2792, 0.4029] | **0.00010** | **0.1177** [0.0608, 0.1705] | **0.00010** |

**Primary success criterion verdict:** **PASSED.** On `independent_dev`, `attn-simple-residual` significantly outperforms `E3: Attention Stable` in both Geometric Mean (**4.38 vs. 5.42**, −19.2%, $p = 0.0008$) and P95 (**135.22 vs. 484.90**, −72.1% / 3.59× lower, $p = 0.0004$). It also strongly outperforms `E3` on clean `scale` (Geo **4.03 vs. 5.34**, P95 **109.56 vs. 287.34**, both $p = 0.0001$) and in-distribution `synthetic` (Geo **1.38 vs. 1.44**, $p = 0.0001$), and reduces `simple_stat`'s geometric mean by 63%–70% and P95 by 88%–96% across all major positive workloads.

### 5.4 Stratified Breakdown by Join Count (0–4 Joins)

#### `independent_dev` ($n = 50$ per join count)

| Joins ($n$) | Estimator | Median | Geo Mean | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|
| **0 joins** (50) | `E3_attn_stable` | 1.24 | **1.74** | **9.51** | **12.70** | **14.90** |
| | `E11_attn_residual` | **1.12** | 1.87 | 10.99 | 20.53 | 21.62 |
| | `simple_stat` | 1.29 | 5.44 | 677.08 | 5,255.14 | 9,052.03 |
| | **`attn_simple_residual`** | 1.14 | 1.94 | 12.17 | 16.21 | 19.00 |
| **1 join** (50) | `E3_attn_stable` | 1.63 | 2.15 | 11.69 | 27.16 | 35.00 |
| | `E11_attn_residual` | **1.44** | **1.83** | **7.72** | **21.93** | **22.82** |
| | `simple_stat` | 1.90 | 2.85 | 97.72 | 199.79 | 237.93 |
| | **`attn_simple_residual`** | 1.73 | 2.24 | 11.85 | 499.70 | 959.80 |
| **2 joins** (50) | `E3_attn_stable` | 1.26 | 1.74 | 10.45 | **25.67** | **27.17** |
| | `E11_attn_residual` | 1.21 | **1.72** | **9.80** | 31.58 | 43.40 |
| | `simple_stat` | 3.61 | 5.11 | 93.26 | 923.06 | 1,093.59 |
| | **`attn_simple_residual`** | **1.16** | 1.84 | 18.75 | 56.26 | 86.80 |
| **3 joins** (50) | `E3_attn_stable` | 6.61 | 7.72 | 57.79 | 87.48 | 99.37 |
| | `E11_attn_residual` | **4.10** | **4.57** | **12.44** | **18.03** | **22.00** |
| | `simple_stat` | 24.49 | 25.08 | 383.55 | 907.92 | 988.53 |
| | **`attn_simple_residual`** | 5.00 | 5.31 | 22.24 | 44.06 | 58.20 |
| **4 joins** (50) | `E3_attn_stable` | 94.21 | 93.37 | 2,796.30 | 3,732.06 | 3,738.80 |
| | `E11_attn_residual` | **23.81** | **22.00** | **103.74** | **555.66** | **958.46** |
| | `simple_stat` | 242.22 | 188.83 | 6,092.78 | 18,286.81 | 28,250.39 |
| | **`attn_simple_residual`** | 39.09 | 38.26 | 297.43 | 2,806.84 | 5,182.98 |

#### `scale` (overlap-filtered, $n = 319$) and `job-light` (overlap-filtered, $n = 60$) by Join Count (Geo Mean / P95)

| Workload | Joins ($n$) | `E3_attn_stable` | `E11_attn_residual` | `simple_stat` | `attn_simple_residual` |
|---|---:|---:|---:|---:|---:|
| `scale` clean | 0 (37) | 1.50 / 6.05 | 1.45 / 5.27 | 3.46 / 426.35 | **1.40 / 4.36** |
| `scale` clean | 1 (49) | 1.63 / 10.22 | **1.53** / 8.60 | 3.30 / 159.55 | 1.57 / **5.79** |
| `scale` clean | 2 (70) | 1.25 / 2.65 | **1.19** / 2.03 | 3.48 / 18.24 | **1.19 / 1.85** |
| `scale` clean | 3 (88) | 6.54 / 43.48 | **4.14 / 9.65** | 19.97 / 363.44 | 4.75 / 16.55 |
| `scale` clean | 4 (75) | 66.41 / 788.82 | **23.24 / 91.87** | 138.56 / 1,662.60 | 32.22 / 161.33 |
| `job-light` clean | 1 (3) | 1.35 / 1.60 | 1.19 / 1.38 | 1.17 / 1.39 | **1.07 / 1.11** |
| `job-light` clean | 2 (22) | **1.56 / 3.95** | 1.64 / 8.47 | 3.25 / 12.94 | **1.56** / 5.09 |
| `job-light` clean | 3 (23) | 4.70 / 27.56 | **3.80 / 11.00** | 17.65 / 173.33 | 4.08 / 15.71 |
| `job-light` clean | 4 (12) | 110.50 / 2,376.65 | **59.84 / 724.07** | 141.70 / 755.60 | 68.18 / 1,351.11 |

On `synthetic` (0, 1, 2 joins), `attn_simple_residual` matches or beats both `E3` and `E11` at every join count (Geo / P95: 0 joins `1.45 / 8.47` vs `E3 1.49 / 9.99`, 1 join `1.33 / 4.67` vs `E3 1.40 / 5.75`, 2 joins `1.38 / 5.88` vs `E3 1.45 / 6.26`). On OOD 3–4 joins, `attn_simple_residual` cuts `E3`'s 3-join P95 by **2.6×** (`57.79 → 22.24` on `independent_dev`, `43.48 → 16.55` on `scale`) and 4-join P95 by **4.9×–9.4×** (`788.82 → 161.33` on `scale`, `2,796.30 → 297.43` on `independent_dev`).

### 5.5 Cardinalities Above `460,456,073` (`beyond_train_max`)

| Workload ($n > 460.5\text{M}$) | Estimator | Median | Geo Mean | P95 | P99 | Max | Preds `>460.5M` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`independent_dev`** ($n=36$) | `E3_attn_stable` | 194.85 | 222.16 | 3,285.79 | 3,733.98 | 3,738.80 | 0 |
| | `E11_attn_residual` | **23.17** | **25.36** | **113.83** | **670.75** | **958.46** | 13 |
| | `simple_stat` | 336.13 | 360.76 | 4,714.17 | 6,822.80 | 7,916.56 | 0 |
| | **`attn_simple_residual`** | 44.75 | 50.50 | 296.56 | 3,473.50 | 5,182.98 | **9** |
| **`scale`** ($n=47$) | `E3_attn_stable` | 210.68 | 191.79 | 1,002.81 | 2,109.96 | 2,936.66 | 0 |
| | `E11_attn_residual` | **30.64** | **25.88** | **66.87** | **81.98** | **87.95** | 12 |
| | `simple_stat` | 494.72 | 396.10 | 1,750.86 | 3,593.99 | 4,950.64 | 0 |
| | **`attn_simple_residual`** | 63.44 | 52.33 | 165.49 | 215.81 | 241.64 | **9** |
| **`job-light`** ($n=5$) | `E3_attn_stable` | 91.69 | 103.15 | 515.16 | 568.79 | 582.19 | 0 |
| | `E11_attn_residual` | 20.84 | **27.83** | **87.20** | **88.37** | **88.66** | 0 |
| | `simple_stat` | 174.06 | 254.68 | 936.44 | 1,019.11 | 1,039.78 | 0 |
| | **`attn_simple_residual`** | **16.55** | 35.19 | 130.38 | 137.94 | 139.83 | 0 |

This result highlights a striking emergent property: `simple_stat` alone **never** exceeds `460.5M` on IMDb (its maximum unfiltered 5-table value is `392.7M`), and `E3` cannot exceed `460.5M` due to its sigmoid ceiling. Yet `attn-simple-residual` genuinely extrapolates into the multi-billion-row regime (**9 predictions > 460.5M** on `scale`, up to `1.92B`; **9 predictions > 460.5M** on `independent_dev`, up to `2.26B`), cutting `beyond_train_max` P95 by **11.1×** on `independent_dev` (`3,285.79 → 296.56`) and **6.1×** on `scale` (`1,002.81 → 165.49`) relative to `E3`. Because `simple_stat` omits IMDb's positive cross-table join skew on 2-join training queries, the residual network learns an upward multiplicative skew correction (~`×5` to `×8`) from the query tokens and applies it cleanly on top of $\log C_{\text{base}}$.

### 5.6 Empty vs. Non-Empty 1,000-Row Bitmaps

| Workload | Subset ($n$) | Estimator | Median | Geo Mean | P95 | P99 | Max |
|---|---|---|---:|---:|---:|---:|---:|
| **`independent_dev`** | Empty 1k (68) | `E3_attn_stable` | **3.34** | 4.59 | 35.60 | 164.44 | 267.47 |
| | | `E11_attn_residual` | 3.40 | **4.29** | **31.05** | **73.08** | **100.60** |
| | | `simple_stat` | 13.97 | 24.20 | 1,229.88 | 15,387.49 | 28,250.39 |
| | | **`attn_simple_residual`** | 3.86 | 5.09 | 76.80 | 540.32 | 959.80 |
| | Non-empty 1k (182) | `E3_attn_stable` | 1.94 | 5.77 | 720.66 | 3,250.65 | 3,738.80 |
| | | `E11_attn_residual` | **1.88** | **3.35** | **56.19** | **112.03** | **958.46** |
| | | `simple_stat` | 4.93 | 10.34 | 1,062.08 | 4,707.99 | 7,916.56 |
| | | **`attn_simple_residual`** | 2.05 | 4.15 | 136.00 | 296.39 | 5,182.98 |
| **`scale` (clean)** | Empty 1k (52) | `E3_attn_stable` | 4.93 | **5.85** | **56.92** | **121.81** | **161.69** |
| | | `E11_attn_residual` | 5.01 | 6.01 | 127.48 | 274.40 | 331.01 |
| | | `simple_stat` | 22.28 | 34.28 | 1,758.01 | 84,005.32 | 167,333.29 |
| | | **`attn_simple_residual`** | **4.35** | 6.28 | 94.56 | 484.53 | 754.40 |
| | Non-empty 1k (267) | `E3_attn_stable` | 2.39 | 5.25 | 317.34 | 924.03 | 2,936.66 |
| | | `E11_attn_residual` | 2.32 | **3.25** | **40.00** | **64.37** | **87.95** |
| | | `simple_stat` | 5.67 | 11.04 | 802.11 | 1,671.43 | 4,950.64 |
| | | **`attn_simple_residual`** | **1.82** | 3.69 | 112.17 | 161.74 | 241.64 |
| **`job-light` (clean)** | Empty 1k (12) | `E3_attn_stable` | 3.93 | 12.55 | 2,359.56 | 4,127.82 | 4,569.88 |
| | | `E11_attn_residual` | 4.85 | 11.60 | 724.07 | 997.86 | 1,066.31 |
| | | `simple_stat` | 5.96 | **10.75** | **331.56** | **375.32** | **386.26** |
| | | **`attn_simple_residual`** | **3.65** | 11.65 | 1,351.11 | 1,921.28 | 2,063.82 |
| | Non-empty 1k (48) | `E3_attn_stable` | **2.61** | 4.52 | 89.93 | 424.67 | 582.19 |
| | | `E11_attn_residual` | 3.13 | **3.62** | **27.34** | **85.23** | **88.66** |
| | | `simple_stat` | 12.62 | 13.07 | 195.17 | 796.93 | 1,039.78 |
| | | **`attn_simple_residual`** | 3.43 | 3.76 | 29.11 | 117.63 | 139.83 |
| **`synthetic`** | Empty 1k (1,039) | `E3_attn_stable` | 2.77 | 3.47 | **29.78** | **66.63** | **1,283.38** |
| | | `E11_attn_residual` | **2.50** | 3.41 | 30.55 | 96.62 | 2,441.12 |
| | | `simple_stat` | 23.38 | 33.59 | 2,260.04 | 18,095.02 | 59,206.91 |
| | | **`attn_simple_residual`** | 2.55 | **3.33** | 31.25 | 100.24 | 2,036.12 |
| | Non-empty 1k (3,961) | `E3_attn_stable` | 1.06 | 1.15 | 1.62 | 4.03 | **120.78** |
| | | `E11_attn_residual` | **1.03** | **1.10** | **1.43** | 3.38 | 699.67 |
| | | `simple_stat` | 1.61 | 2.14 | 11.53 | 37.15 | 21,386.67 |
| | | **`attn_simple_residual`** | **1.03** | **1.10** | 1.46 | **2.91** | 1,157.89 |

The contrast between non-empty and empty 1k bitmaps is illuminating:
- On **non-empty bitmaps**, `attn-simple-residual` shines—slashing `E3` P95 from `720.66 → 136.00` (**5.3×**) on `independent_dev`, `317.34 → 112.17` (**2.8×**) on clean `scale`, and `89.93 → 29.11` (**3.1×**, essentially matching `E11`'s `27.34`) on clean `job-light`.
- On **empty 1k bitmaps**, both residual models remain exposed to the fixed 1,000-row sample resolution floor (e.g., `independent_dev` empty-1k P95 is `76.80` for `attn-simple-residual` vs `35.60` for `E3` and `31.05` for `E11`, driven in part by `independent_dev_1j_004` where a 2-year `title` range misses the 1k sample and receives residual `-4.88`).

### 5.7 Diagnostic Query Walkthroughs

#### Walkthrough A: Scale Query 54 (`scale_0054`)

```sql
SELECT COUNT(*)
FROM title t
JOIN movie_companies mc ON t.id = mc.movie_id
JOIN cast_info ci ON t.id = ci.movie_id
JOIN movie_info mi ON t.id = mi.movie_id
JOIN movie_keyword mk ON t.id = mk.movie_id
WHERE ci.role_id > 1;
```

- **Actual cardinality:** `464,212,226,736` (464.21 billion; 4 joins; 1,008× above `train_max`)
- **Seed42 1,000-row bitmap matches:** `title = 1000`, `movie_companies = 1000`, `cast_info = 652`, `movie_info = 1000`, `movie_keyword = 1000` (0 empty bitmaps)
- **Step 1 — Unfiltered independence estimate:**
  $$\log J = \ln(N_t) + \ln(N_{mc}) + \ln(N_{ci}) + \ln(N_{mi}) + \ln(N_{mk}) - 4\ln(N_t) = 19.788574 \implies J = 392{,}706{,}692.25$$
- **Step 2 — Uniform Jeffreys selectivities (all five tables):**
  $$s_{ci} = \frac{652.5}{1001} = 0.651848, \qquad s_{t} = s_{mc} = s_{mi} = s_{mk} = \frac{1000.5}{1001} = 0.9995005$$
  $$\log C_{\text{base}} = 19.788574 + \ln(0.651848) + 4\ln(0.9995005) = 19.358631 \implies C_{\text{base}} = 255{,}474{,}055.84$$
- **Step 3 — Neural residual correction (`attn-simple-residual`, seed 1):**
  - Predicted residual: $\hat{r} = \mathbf{+2.017512}$
  - Correction multiplier: $\exp(+2.017512) = \mathbf{\times 7.5196}$
  - Final predicted cardinality: $\text{round}(\exp(19.358631 + 2.017512)) = \mathbf{1{,}921{,}060{,}138}$ (**1.92 billion**, 4.17× above `train_max`)
  - Final Q-error: **`241.64`**

| Model (Seed 1) | Statistical Base $C_{\text{base}}$ | Predicted Residual $\hat{r}$ | Multiplier $e^{\hat{r}}$ | Final Prediction | Q-Error |
|---|---:|---:|---:|---:|---:|
| `E3_attn_stable` | — (sigmoid direct) | — | — | 158,074,891 | 2,936.66 |
| `simple_stat` | 255,474,056 | 0.0000 | ×1.000 | 255,474,056 | 1,817.06 |
| **`attn_simple_residual`** | **255,474,056** | **+2.0175** | **×7.520** | **1,921,060,138** | **241.64** |
| `E11_attn_residual` (Pairwise) | 4,228,924,033 | +0.2216\* | ×1.248\* | 5,278,228,925 | 87.95 |

\*Implied from archived `E11` prediction (`5,278,228,925`) and `E4_stat_pairwise` base (`4,228,924,033`).

**Interpretation:** Even though `simple_stat` begins 16.55× below `E11`'s pairwise base (`255.5M` vs. `4.23B`), the residual network learns IMDb's positive star-join fanout skew from 2-join training queries and applies a `×7.52` upward correction—achieving **12.15× lower Q-error than `E3`** and breaking cleanly into the multi-billion range. The remaining `2.75×` gap to `E11` reflects that 2-join training only exposes one pairwise correlation factor, whereas 4-join IMDb star joins compound degree correlation across all $\binom{4}{2} = 6$ child-table pairs.

#### Walkthrough B: JOB-light Query 59 (`job-light_0059`, 1-based index 59)

```sql
SELECT COUNT(*)
FROM title t, movie_info mi, movie_companies mc, cast_info ci, movie_keyword mk
WHERE t.id = mi.movie_id AND t.id = mc.movie_id AND t.id = ci.movie_id AND t.id = mk.movie_id
  AND ci.role_id = 2 AND mi.info_type_id = 16 AND t.production_year > 2010 AND mc.company_id = 22956;
```

- **Actual cardinality:** `191,935` (4 joins)
- **Seed42 1,000-row bitmap matches:** `title = 155`, `movie_info = 195`, `movie_companies = 0` **(empty!)**, `cast_info = 217`, `movie_keyword = 1000`
- **Simplified statistical estimate:**
  - $\log J = 19.788574 \implies J = 392{,}706{,}692.25$
  - $\log C_{\text{base}} = 7.164313 \implies C_{\text{base}} = 1{,}292.47$ (Q-error `148.50`)

| Model (Seed 1) | Statistical Base $C_{\text{base}}$ | Predicted Residual $\hat{r}$ | Multiplier $e^{\hat{r}}$ | Final Prediction | Q-Error |
|---|---:|---:|---:|---:|---:|
| `E3_attn_stable` | — (sigmoid direct) | — | — | 42 | 4,569.88 |
| `simple_stat` | 1,292.47 | 0.0000 | ×1.000 | 1,292 | 148.50 |
| **`attn_simple_residual`** | **1,292.47** | **−2.6301** | **×0.072** | **93** | **2,063.82** |
| `E11_attn_residual` (Pairwise) | 21,270.53 | −4.7721\* | ×0.0085\* | 180 | 1,066.31 |

**Interpretation:** Both `attn-simple-residual` and `E11` exhibit the exact same failure mode documented in Branch 07. Because `mc.company_id = 22956` hits `0 / 1,000` sample rows, `any_empty_bitmap = 1` enters the 5-dim statistical context. Across `train[:90000]`, rare equality filters with empty 1k bitmaps usually have far fewer rows than Jeffreys' $0.5/1001 \approx 5 \times 10^{-4}$ selectivity implies, so the neural network learns a strong downward residual (`−2.63` here, `−4.77` in `E11`). On JOB-light #59, however, `mc.company_id = 22956` is positively correlated with post-2010 movies and rich cast/info/keyword fanout, so the downward residual pushes the prediction from `1,292` down to `93` (`Q-error = 2,063.82`—still 2.21× better than `E3`'s `4,569.88`, but 1.94× worse than `E11`'s `180` and 13.9× worse than `simple_stat` alone).

---

## 6. Accuracy Versus Simplicity Trade-Off

| Dimension | `E3: attn-stable` | `attn-simple-residual` (Branch 16) | `E11: attn-residual` (Branch 07) | `E12: comb-res-adapt` (Branch 08) |
|---|---|---|---|---|
| **Extra metadata beyond catalog + 1k bitmaps** | None | **None** | 15 unfiltered 1- & 2-join counts from training labels | 15 join counts + 10k/100k nested sample store |
| **Statistical estimator complexity** | None | **1 formula (~15 LOC), 0 branches** | 4 join-count/empty branches + pairwise exponent | Pairwise fanout + 3-tier adaptive loop + 8 features |
| **`synthetic` Geo / P95** | 1.44 / 6.90 | **1.38 / 6.34** | 1.40 / 6.26 | 1.30 / 4.14 (3-seed mean) |
| **`scale` (clean) Geo / P95** | 5.34 / 287.34 | **4.03 / 109.56** | 3.59 / 47.21 | 3.49 / 46.57 (3-seed mean) |
| **`job-light` (clean) Geo / P95** | 5.54 / 310.00 | **4.71 / 145.77** | 4.57 / 97.02 | 4.39 / 83.8 (3-seed mean) |
| **`independent_dev` Geo / P95** | 5.42 / 484.90 | **4.38 / 135.22** | 3.58 / 49.41 | 3.25 / 52.01 (seed 1) |
| **Breaks `460.5M` ceiling?** | No (0 preds) | **Yes (9 preds, max 2.26B)** | Yes (13 preds, max 7.14B) | Yes (max ~7B+) |
| **Oral defense explainability** | High (baseline) | **Very High (1 slide, textbook math)** | Moderate (pairwise heuristic) | Complex (multi-component system) |

The trade-off is remarkably clean:
- **What we gain by simplifying (`E11 → Branch 16`):** Complete elimination of training-label join extraction, pairwise exponentiation, and conditional fallback branching, yielding a 15-line closed-form textbook estimator that relies strictly on table cardinalities and 1k bitmaps.
- **What we retain vs. `E3`:** 100% of the in-distribution gain (`synthetic` Geo `1.38` vs `1.44`), **72% P95 reduction** on `independent_dev` (`484.90 → 135.22`), **62% P95 reduction** on clean `scale` (`287.34 → 109.56`), **53% P95 reduction** on clean `job-light` (`310.00 → 145.77`), and **6×–11× P95 reduction** on `>460.5M` queries.
- **What we give up vs. `E11`:** Roughly `1.12×–1.22×` higher geometric mean and `2.3×–2.7×` higher P95 on 3–4 join OOD workloads (`scale` clean P95 `47.21 → 109.56`, `independent_dev` P95 `49.41 → 135.22`), directly attributable to IMDb's positive star-join degree correlation missing from the independence formula.

---

## 7. Limitations

1. **Single-seed exploratory evaluation:** Only `train_seed = 1` was trained and evaluated here; variance across random seeds is not measured in this branch, and the frozen confirmation benchmark (`H1–H6`) was intentionally left untouched.
2. **Independence assumption underestimates multi-join skew:** On IMDb, popular movies simultaneously have many rows in `cast_info`, `movie_info`, `movie_companies`, and `movie_keyword`. Without pairwise join statistics, `simple_stat` underestimates unfiltered 4-join queries by ~16.5× relative to pairwise fanout and ~1,717× relative to ground truth (`392.7M` vs. `674.1B`), forcing the residual network to extrapolate a large positive correction (`+1.75` to `+3.29`) from 2-join training examples. On extreme skewed 4-join queries with selective filters (e.g., `independent_dev_4j_016`, actual `15.28B`, `mi = 9/1000`, residual `−0.10`), the residual fails to scale upward, producing `max = 5,182.98` (worse than `E3`'s `2,376.98` on that single query).
3. **Empty 1,000-row bitmap vulnerability:** Without adaptive sampling, rare predicates that miss the 1,000-row sample still trigger negative learned residuals (`JOB-light #59`, Q-error `2,063.82`; `independent_dev_1j_004`, `1943 < production_year < 1946`, `title = 0/1000`, residual `−4.88`, Q-error `959.80`).
4. **Zero-cardinality degradation vs. `E3`:** On `independent_dev_zero` ($n=25$), `attn-simple-residual` records higher shifted Geo Mean (`16.34` vs `11.34`) and P95 (`9,609` vs `4,948`) than `E3`, confirming that unbounded log-space residual models without adaptive sampling can severely overestimate empty-result queries (though its P99 `239k` and Max `311k` are substantially less extreme than `E11`'s `1.22M` / `1.60M`).
5. **Star-join schema assumption:** Dividing by $N_{\text{title}}^{k}$ assumes every join edge is a foreign-key join to the central `title` primary key; generalizing to arbitrary join graphs would require replacing $N_{\text{title}}^k$ with $\prod_{(u,v)\in E} \max(\text{NDV}(u), \text{NDV}(v))$ (standard System-R containment).

---

## 8. Recommendation for the Final Course Project

**Recommendation: Adopt Simple Residual Attention as the primary explainable method for the course presentation and oral defense, paired with E11 and E12 as a clear two-step ablation narrative.**

Specifically:

1. **Sufficient for the core course defense:** `attn-simple-residual` cleanly validates our central scientific thesis—*combining a simple analytical cardinality prior with log-space residual learning breaks the neural training-range ceiling and drastically improves OOD multi-join generalization*—with statistically significant wins over `E3: Attention Stable` across `synthetic` ($p=0.0001$), clean `scale` (Geo −25%, P95 −62%, $p=0.0001$), and `independent_dev` (Geo −19%, P95 −72%, $p=0.0004$), while reducing the statistical estimator to a single 15-line textbook equation that any committee member can verify on the spot.
2. **Natural progression story:** Presenting the results as a clean ladder—
   - **Baseline (`E3`):** Direct neural regression hits the `460.5M` sigmoid ceiling (`ind_dev` P95 `484.9`).
   - **Step 1 — Simple Residual Attention (Branch 16):** Adding a 15-line independence prior + log-residual learning breaks the ceiling and cuts `ind_dev` P95 by **3.6×** (`484.9 → 135.2`).
   - **Step 2 — Pairwise Fanout (`E11`):** Replacing independence with training-only pairwise 2-join statistics accounts for degree skew and cuts `ind_dev` P95 another **2.7×** (`135.2 → 49.4`).
   - **Step 3 — Adaptive Sampling (`E12`):** Refining empty 1k bitmaps resolves the empty-bitmap and zero-cardinality failure modes (`ind_dev_zero` P95 `7,045 → 114`).
   —turns simplicity versus accuracy from a weakness into the strongest pedagogical asset of the defense.
3. **Reporting boundary:** Because Branch 16 is a single-seed exploratory study and intentionally leaves the frozen confirmation benchmark untouched, all formal multi-seed and pre-registered confirmation claims in the written report should remain grounded in the Branches 09–14 confirmation evaluation, while presenting Branch 16 transparently as an exploratory simplification and explainability study.

---

## 9. Compact Experimental Artifacts

- Implementation: [`lca/research/simple_residual.py`](../../lca/research/simple_residual.py), [`lca/research/branch16_simple_residual.py`](../../lca/research/branch16_simple_residual.py)
- Focused tests: [`tests/test_simple_residual.py`](../../tests/test_simple_residual.py)
- Summary metrics: [`docs/research/results/16-simple-residual-attention/summary.json`](results/16-simple-residual-attention/summary.json), [`summary.csv`](results/16-simple-residual-attention/summary.csv)
- Compressed per-query predictions: [`docs/research/results/16-simple-residual-attention/predictions.csv.gz`](results/16-simple-residual-attention/predictions.csv.gz)
- Comparison figure: [`docs/research/results/16-simple-residual-attention/figures/fig_16_simple_residual.png`](results/16-simple-residual-attention/figures/fig_16_simple_residual.png)
- Local trained checkpoint (git-ignored): `db_artifacts/research_models/seed42/attn-simple-residual/seed1.pt`
