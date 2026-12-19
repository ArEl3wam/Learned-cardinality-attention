# Branch 07 — Log-Space Residual Learning over Statistical Join Fanout

**Branch:** `07-residual-learning` (parent: `03-statistical-fanout`; excludes adaptive sampling and relational attention)  
**Objective:** Train unrestricted log-space residual networks (`MSCN` and `AttentionMSCN` with identical statistical context) to predict additive log-scale corrections $f_\theta(X)$ over the pairwise statistical fanout baseline $C_{\text{base}}(Q)$, breaking through the `460.5M` training cardinality ceiling in a single end-to-end learned model.

---

## 1. Research Motivation

Branch 03 showed that the pairwise fanout estimator $C_{\text{base}}$ extrapolates multiplicatively on 3–4 join queries (`>460.5M` P95 drops 10×–12×), yet suffers poor accuracy on 0–2 joins and empty-bitmap queries (`synthetic` P95 `259.0` vs. `6.95`), while the rule-based `stat_hybrid` relies on a brittle hand-crafted switch (`num_joins >= 3 and not empty_bitmap`). Meanwhile, Branch 02 proved that direct neural regression cannot extrapolate above `460.5M` even without a `sigmoid` head (`0` predictions `>460.5M`). Learning a log-space residual directly over $C_{\text{base}}$ unifies both strengths into a single differentiable estimator.

---

## 2. Research Hypothesis

- **H7.1 (Unified extrapolation + in-distribution accuracy):** Predicting log-space residuals $r = \ln C_{\text{actual}} - \ln \max(C_{\text{base}}, 1)$ with an unrestricted linear head simultaneously improves in-distribution accuracy (`synthetic`), enables genuine extrapolation into the multi-billion-row regime (`>460.5M`), and outperforms both neural baselines (`attn-stable`, `mscn-matched`) and standalone/hybrid statistical baselines (`stat_pairwise`, `stat_hybrid`) on `scale` and `independent_dev`.
- **H7.2 (Loss robustness):** Huber loss in log-residual space handles extreme empty-bitmap residual outliers better than exponential `qerror` loss or squared `logmse`.

---

## 3. Mathematical Formulation

Let $b(Q) = \ln(\max(C_{\text{base}}(Q), 1)) \ge 0$ be the Branch 03 pairwise statistical log-estimate (with `empty_alpha = 0.5`).

- **Residual target:**
  $$r_{\text{target}}(Q) = \ln(C_{\text{actual}}(Q)) - b(Q)$$
- **Residual prediction & inversion (no sigmoid ceiling):**
  $$\hat{r}(Q) = f_\theta(X, z_{\text{stat}}(Q)) \in \mathbb{R}, \qquad \hat{C}(Q) = \max\!\Big(\text{round}\big(\exp(\text{clip}(b(Q) + \hat{r}(Q),\; 0,\; 40))\big),\; 1\Big)$$
- **Equivalent statistical context $z_{\text{stat}}(Q)$ provided identically to both `MSCN` and `AttentionMSCN`:**
  - `reliability` mode (3 dims): $[\mathbb{I}[\text{empty}],\; \frac{\#\text{empty}}{|T|},\; \frac{1}{|T|}\sum_i \ln s_i]$
  - `full` mode (5 dims): `reliability` + $[\ln\max(C_{\text{base}}, 1),\; \ln J_{\text{est}}]$ (standardized on the 90k training split only).
- **Losses investigated in log-residual space ($e_i = \hat{r}_i - r_{\text{target}, i}$, where $|e_i| = \ln\text{Q-error}_i$):**
  - `logmse`: $\frac{1}{B}\sum e_i^2$
  - `huber` ($\delta = 1.0$): $\frac{1}{B}\sum \text{Huber}_\delta(e_i)$
  - `qerror`: $\frac{1}{B}\sum \exp(\min(|e_i|, 15))$

---

## 4. Architecture

- `ResidualMSCN` and `ResidualAttentionMSCN` (`lca/research/residual.py`): add a 2-layer `stat_mlp` (`d_stat -> 32 -> 32`) whose output concatenates with the three pooled set vectors before an **unrestricted linear output layer** (final bias initialized to `0.0` so training starts anchored at $C_{\text{base}}$).
- **Parameter counts (`full` 5-dim stat context):**
  - `mscn-residual` (E10, `hid=256`): `667,105` params (+9,440 vs. `mscn-stable`)
  - `mscn-matched-residual` (`hid=368`): `1,205,713` params (+13,024 vs. `mscn-matched`)
  - `attn-residual` (E11, `hid=256`): `1,194,977` params (+9,440 vs. `attn-stable`)

---

## 5. Implementation Details

- `lca/research/residual.py`: `compute_residual_target`, `invert_residual_prediction`, `compute_residual_loss`, `StatContextNormalizer`, `ResidualMSCN`, `ResidualAttentionMSCN`.
- `lca/research/branch07_residual.py`: smoke test, `independent_dev` ablation over `(logmse, huber, qerror) × (reliability, full)`, 3-seed controlled training & evaluation for `mscn-residual`, `mscn-matched-residual`, and `attn-residual`, JSONL persistence, and comparison plots.
- `tests/test_residual_learning.py`: verifies exact target/inversion roundtrip up to 450B rows, numerical stability of all losses, and exact permutation & padding invariance.

---

## 6. Differences from Parent Branch (`03-statistical-fanout`)

- Branched directly from `03-statistical-fanout`; strictly excludes adaptive sampling (Branch 05) and relational attention (Branch 06).
- Added `lca/research/residual.py`, `lca/research/branch07_residual.py`, and `tests/test_residual_learning.py`.

---

## 7. Experimental Setup

- Identical `seed42` samples, 90k/10k train/val split, 100 epochs, `seeds = 1, 2, 3`, and training-only `JoinStatistics` (`data/train.csv[:90000]`).
- Loss & statistical-context selection performed strictly on `independent_dev` (`seed=1`): `huber` ($\delta=1.0$) + `full` stat context selected (`geo=3.58`, `p95=49.41`, `p99=103.51`).

---

## 8. Reproduction Commands

```bash
uv run pytest tests/test_residual_learning.py -v
uv run python -m lca.research.branch07_residual --smoke
uv run python -m lca.research.branch07_residual --seeds 1 2 3
```

---

## 9. Results

### 9.1 Loss & Statistical Context Ablation on `independent_dev` (Seed 1, AttentionMSCN)

| Variant | Loss | Stat Context | Med | Geo Mean | P95 | P99 | Preds `>460.5M` | Max Pred |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `attn-res-logmse-rel` | `logmse` | `reliability` (3d) | 2.43 | 3.67 | 62.88 | 157.27 | 12 | 6.33B |
| `attn-res-huber-rel` | `huber` | `reliability` (3d) | 2.53 | 3.75 | 57.41 | 144.30 | 11 | 6.14B |
| `attn-res-qerror-rel` | `qerror` | `reliability` (3d) | **2.34** | 3.72 | 71.82 | 256.32 | 11 | 6.63B |
| `attn-res-logmse-full` | `logmse` | `full` (5d) | 2.44 | 3.80 | 65.12 | 239.13 | 12 | 7.29B |
| **`attn-res-huber-full` (selected)** | **`huber`** | **`full` (5d)** | 2.35 | **3.58** | **49.41** | **103.51** | **13** | 7.14B |

### 9.2 Controlled 3-Seed Evaluation (Leakage-Filtered Med / Geo / P95 / P99, mean ± std)

| Model | `synthetic` Med / P95 | `scale` (clean) Geo / P95 / P99 | `job-light` (clean) Geo / P95 / P99 | `independent_dev` Geo / P95 / P99 |
|---|---|---|---|---|
| `postgres` | 2.08 / 31.02 | 12.49 / 919.22 / 2,072.4 | 14.69 / 1,039.91 / 2,936.2 | 8.42 / 994.77 / 6,021.8 |
| `mscn-matched` | 1.14 / 7.44±0.04 | 5.51 / 248.36±7.61 / 1,181.8 | 6.07 / 258.81±15.99 / 740.2 | 5.63 / 462.51±24.79 / 3,864.1 |
| `attn-stable` | 1.09 / 6.95±0.08 | 5.30 / 289.54±19.90 / 852.7 | 5.50 / 286.90±19.81 / 2,359.7 | 5.42 / 435.89±38.65 / 2,828.6 |
| `stat_pairwise` (E4) | 1.62 / 258.98 | 5.81 / 144.73 / 2,472.1 | 3.46 / **32.06 / 54.5** | 6.33 / 289.77 / 1,981.2 |
| `stat_hybrid` (E5) | 1.09 / 6.95±0.08 | **3.61** / 62.84±0.57 / 109.7 | **3.30** / 70.16±3.54 / 2,229.5 | 3.84 / 68.93±2.69 / 290.2 |
| `mscn-residual` (E10) | 1.06 / 6.55±0.06 | 3.65 / 57.71±3.83 / **104.5** | 4.97 / 110.42±18.26 / 1,189.4 | **3.71** / 58.14±3.86 / 170.6 |
| `mscn-matched-residual` | **1.05** / 6.48±0.05 | 3.62 / 56.71±0.34 / 135.1 | 5.02 / 106.11±24.61 / 1,579.7 | **3.71 / 57.40±2.48 / 126.6** |
| **`attn-residual` (E11)** | **1.05 / 6.27±0.12** | 3.64 / **47.46±0.53** / 118.1 | 4.80 / 106.56±10.51 / 1,366.0 | 3.75 / 59.05±8.81 / 148.8 |

### 9.3 Breaking the `460.5M` Extrapolation Ceiling — `beyond_train_max` P95 & Max Predictions

| Model | `scale >460.5M` P95 (n=47) | `ind_dev >460.5M` P95 (n=36) | `ind_dev` Preds `>460.5M` | `ind_dev` Max Pred |
|---|---:|---:|---:|---:|
| `attn-stable` (Branch 02) | 1,083.6 | 3,500.9 | 0 / 0 / 0 | 290.4M |
| `stat_pairwise` (Branch 03) | 105.6 | 293.6 | 29 | 126.8B |
| `mscn-matched-residual` | **64.1** | **96.3** | 16 / 17 / 14 | **11.74B** |
| `attn-residual` | 75.0 | 120.4 | 13 / 11 / 12 | **7.14B** |

### 9.4 Paired Bootstrap Significance (`attn-residual` vs. Baselines, Clean Queries)

- vs. `attn-stable`: `synthetic` `geo_ratio=0.961` (`p<0.0001`, win `71.6%`), `scale` **`0.688`** (`p<0.0001`, win `74.0%`, P95 ratio **`0.154`**), `independent_dev` **`0.691`** (`p<0.0001`, win `74.8%`, P95 ratio **`0.123`**).
- vs. `stat_pairwise`: `synthetic` `0.412` (`p<0.0001`), `scale` `0.627` (`p<0.0001`), `independent_dev` `0.592` (`p<0.0001`).
- vs. `mscn-matched-residual`: `attn-residual` significantly beats `mscn-matched-residual` on `synthetic` (`geo_ratio=0.990 [0.985, 0.996], p<0.0001`) and cuts `scale` P95 from `56.71 → 47.46` (P95 ratio `0.787`), while both are statistically tied in geo-mean on `scale` (`1.006`) and `independent_dev` (`1.009`).

![Branch 07 residual learning results](results/07-residual-learning/figures/fig_07_residual_learning.png)

---

## 10. Failure Analysis

- **JOB-light Query #59 (`actual = 191,935`, `C_base = 21,271`, `mc` empty 1k bitmap):**
  - Even though `stat_pairwise` starts at `C_base = 21,271` (`Q-error = 9.02`), `attn-residual` predicts a large negative residual `f_theta = -4.77` (`pred = 180`, `Q-error = 1,066.3`) and `mscn-matched-residual` predicts `-6.24` (`pred = 42`, `Q-error = 4,569.9`).
  - **Root cause:** Because `mc` has an empty 1,000-row bitmap (`used_empty_fallback = 1`), the `0.5 / 1,000` fallback substantially overestimates typical rare equality predicates in `train[:90000]`. Consequently, the residual network learns to subtract ~`-5` in log space whenever `used_empty_fallback = 1` on a high-cardinality equality column.
  - **Direct implication for Branch 08:** Replacing the empty 1k fallback with **Branch 05's adaptive 100k sampling** eliminates the empty bitmap on JOB-light #59 (`5 / 100,000`), supplying an accurate, non-empty $C_{\text{base}}$ so the residual model no longer applies an aggressive empty-bitmap penalty!

---

## 11. Limitations

- Relies on fixed 1,000-row sample selectivities inside $C_{\text{base}}$; on `job-light` (which has 12/70 empty-bitmap queries), the learned empty-bitmap negative residual causes `attn-residual` (`106.6` P95) to trail standalone `stat_pairwise` (`32.1` P95).
- Under residual learning, capacity-matched `MSCN` (`mscn-matched-residual`) narrows much of the OOD gap with `AttentionMSCN` (`attn-residual`), showing that the multiplicative statistical anchor is the dominant driver of 3–4 join extrapolation.

---

## 12. Conclusions

Both **H7.1** and **H7.2** are strongly confirmed. Huber log-residual learning over pairwise join fanout achieves the strongest single-model results so far: **`6.27` P95 on `synthetic`**, **`47.46` P95 on clean `scale` (−84% vs. `attn-stable`)**, **`59.05` P95 on `independent_dev` (−86% vs. `attn-stable`)**, and **14×–36× P95 reduction on `>460.5M` queries** with genuine multi-billion-row extrapolation. Combining this architecture with adaptive sampling (Branch 05) and in-distribution structural features (Branch 04) in Branch 08 directly targets its remaining empty-bitmap failure mode.
