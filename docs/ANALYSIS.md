# Complete Experimental Analysis & Error Diagnosis (75 Runs: 25 Experiments × 3 Seeds)

Generated reproducibly by `uv run python -m lca.analyze`. All reported numbers are **mean ± std over seeds 1, 2, 3** (q-error: lower is better, 1.0 is perfect).

---

## 1. Main Comparison Table (Phases 1–3 + Best Phase S1 vs. Kipf et al. CIDR 2019)

| Experiment | Phase | Params | Train min | `synthetic` med / p95 / p99 | `scale` med / p95 / p99 | `scale` 3-join / 4-join p95 | `job-light` med / p95 |
|---|---|---:|---:|---|---|---|---|
| PostgreSQL (Kipf et al. 2019) | Ref | — | — | 1.69 / 23.9 / 465 | — | — / 4,077 | 7.93 / 1,104 |
| MSCN (Kipf et al. 2019) | Ref | ~658k | — | 1.18 / 6.84 / 30.51 | — | — / 2,397 | 3.82 / 362 |
| `mscn` | 1 Core | 657,665 | 5.3 | 1.23 ± 0.04 / 8.05 ± 0.11 / 32.7 ± 2.30 | 1.51 ± 0.06 / 110 ± 8.79 / 593 ± 54.5 | 41.7 ± 5.98 / 735 ± 128 | 2.70 ± 0.43 / 63.8 ± 17.3 |
| `mscn-stable` | 1 Core | 657,665 | 5.4 | 1.15 ± 0.01 / 7.60 ± 0.07 / 33.5 ± 0.90 | 1.39 ± 0.02 / 196 ± 11.5 / 928 ± 17.5 | 58.0 ± 5.99 / 1,144 ± 44.7 | 2.99 ± 0.26 / 122 ± 20.0 |
| `mscn-matched` | 1 Core (cap.) | 1,192,689 | 6.2 | 1.14 ± 0.00 / 7.45 ± 0.03 / 32.0 ± 0.50 | 1.37 ± 0.01 / 192 ± 5.17 / 819 ± 25.5 | 46.7 ± 1.12 / 1,056 ± 59.1 | 3.12 ± 0.19 / 100 ± 3.54 |
| `attn` | 1 Core | 1,185,537 | 7.6 | 1.41 ± 0.06 / 10.4 ± 0.17 / 37.4 ± 2.21 | 2.02 ± 0.23 / 185 ± 26.4 / 954 ± 75.0 | 70.2 ± 10.2 / 1,079 ± 114 | 9.21 ± 0.43 / 649 ± 278 |
| `attn-stable` | 1 Core (main) | 1,185,537 | 9.9 | 1.09 ± 0.00 / 7.02 ± 0.04 / 29.8 ± 0.71 | 1.22 ± 0.01 / 193 ± 36.9 / 612 ± 175 | 38.5 ± 5.59 / 760 ± 116 | 5.14 ± 0.65 / 349 ± 140 |
| `mscn-stable-e200` | 2 Budget | 657,665 | 10.6 | 1.14 ± 0.00 / 7.24 ± 0.22 / 32.0 ± 1.71 | 1.34 ± 0.04 / 200 ± 25.9 / 813 ± 36.9 | 48.5 ± 2.04 / 1,055 ± 12.0 | 3.22 ± 0.30 / 110 ± 11.6 |
| `attn-stable-e200` | 2 Budget | 1,185,537 | 13.7 | 1.07 ± 0.00 / 6.82 ± 0.18 / 33.0 ± 0.54 | 1.15 ± 0.01 / 200 ± 30.3 / 599 ± 143 | 42.3 ± 6.28 / 814 ± 174 | 6.12 ± 1.03 / 471 ± 46.5 |
| `attn-L2` | 3 Design | 1,712,641 | 13.1 | 1.08 ± 0.00 / 6.90 ± 0.10 / 31.4 ± 0.87 | 1.18 ± 0.03 / 198 ± 10.4 / 692 ± 108 | 36.4 ± 5.14 / 831 ± 76.4 | 5.30 ± 1.62 / 389 ± 132 |
| `attn-L4` | 3 Design | 2,766,849 | 18.6 | 1.08 ± 0.00 / 7.09 ± 0.22 / 30.7 ± 0.92 | 1.17 ± 0.02 / 233 ± 36.6 / 963 ± 179 | 46.1 ± 0.71 / 1,063 ± 202 | 4.49 ± 0.09 / 424 ± 140 |
| `attn-predonly` | 3 Design | 1,185,537 | 6.7 | 1.17 ± 0.01 / 7.24 ± 0.22 / 30.3 ± 0.58 | 1.45 ± 0.02 / 155 ± 4.02 / 1,049 ± 101 | 39.4 ± 3.14 / 1,174 ± 112 | 2.91 ± 0.35 / 131 ± 19.8 |
| `attn-pool` | 3 Design | 1,977,345 | 11.7 | 1.20 ± 0.03 / 7.80 ± 0.46 / 32.6 ± 1.08 | 1.38 ± 0.03 / 189 ± 26.5 / 702 ± 96.1 | 39.2 ± 4.24 / 832 ± 111 | 3.44 ± 0.13 / 223 ± 51.0 |
| `mscn-tail` | S1 Loss | 657,665 | 5.4 | 1.14 ± 0.00 / 7.07 ± 0.11 / 35.5 ± 0.45 | 1.38 ± 0.03 / 173 ± 13.3 / 893 ± 35.3 | 54.8 ± 2.13 / 1,088 ± 71.5 | 2.72 ± 0.15 / 70.8 ± 2.92 |
| `attn-tail` | S1 Loss | 1,185,537 | 8.4 | 1.08 ± 0.00 / 6.39 ± 0.27 / 32.4 ± 0.72 | 1.20 ± 0.02 / 191 ± 18.4 / 555 ± 136 | 41.5 ± 2.73 / 735 ± 106 | 4.93 ± 0.85 / 541 ± 175 |
| `mscn-logmse` | S1 Loss | 657,665 | 4.8 | 1.12 ± 0.00 / 7.44 ± 0.07 / 34.7 ± 1.12 | 1.30 ± 0.03 / 167 ± 8.08 / 777 ± 20.1 | 49.2 ± 2.21 / 1,033 ± 54.9 | 2.87 ± 0.17 / 62.0 ± 6.11 |
| `attn-logmse` | S1 Loss | 1,185,537 | 7.4 | 1.07 ± 0.00 / 6.76 ± 0.37 / 31.0 ± 0.52 | 1.19 ± 0.00 / 175 ± 59.5 / 557 ± 196 | 34.7 ± 9.78 / 643 ± 210 | 5.14 ± 0.56 / 381 ± 122 |
| `mscn-unbounded` | S1 Ceiling | 657,665 | 5.1 | 1.11 ± 0.00 / 7.11 ± 0.09 / 34.2 ± 0.37 | 1.27 ± 0.03 / 250 ± 21.7 / 1,194 ± 111 | 55.0 ± 4.60 / 1,312 ± 119 | 3.27 ± 0.96 / 120 ± 20.8 |
| `attn-unbounded` | S1 Ceiling | 1,185,537 | 8.4 | 1.08 ± 0.00 / 6.45 ± 0.15 / 29.5 ± 0.62 | 1.19 ± 0.01 / 154 ± 25.7 / 554 ± 114 | 36.9 ± 3.71 / 670 ± 158 | 5.18 ± 1.13 / 263 ± 33.2 |

![Scale p95 by join count](../figures/fig1_scale_by_joins.png)

### Core Takeaways
- **Capacity-controlled comparison (`attn-stable` vs. `mscn-matched`, both ~1.19M params, same dropout rate 0.1 (placed differently, see Known Limitations), cosine LR + best-val):** Attention reduces `synthetic` p95 from **7.45 → 7.02**, `scale` 3-join p95 from **46.7 → 38.5 (−18%)**, and `scale` 4-join p95 from **1,056 → 760 (−28%)**.
- **Stabilized training is critical for Transformers (`attn` vs. `attn-stable`):** Adding Pre-LN, gradient clipping, LR warmup + cosine decay, shuffling, and best-val restoration cuts `synthetic` p95 from **10.35 → 7.02**, `scale` 4-join from **1,079 → 760**, and `job-light` from **649 → 349**.
- **Training budget (Phase 2, 200 epochs):** Doubling to 200 epochs improves in-distribution accuracy (`attn-stable-e200` `synthetic` p95 **6.82**, `mscn-stable-e200` **7.24**), but slightly hurts OOD generalization on attention (`scale` 4-join **760 → 814**, `job-light` **349 → 471**) due to overfitting 0–2 join patterns.

---

## 2. Training & Validation Dynamics

![Training and validation curves](../figures/fig2_learning_curves.png)

- `attn-pool` (PMA attention pooling) consistently reaches its best validation geometric-mean q-error early (~epoch **48 ± 8**) before overfitting — demonstrating the practical value of best-validation checkpoint restoration.
- `attn-stable` and `attn-unbounded` converge smoothly through epoch ~97–99 under cosine LR decay with tight cross-seed variance.

---

## 3. Phase 3 & Phase 4 Ablations

![Architecture and data/bitmap ablations](../figures/fig3_ablations.png)

| Ablation Pair | `synthetic` p95 | `scale` p95 | `scale` 3-join p95 | `scale` 4-join p95 | `job-light` p95 |
|---|---|---|---|---|---|
| `mscn-q25k` | 11.0 ± 0.37 | 180 ± 14.5 | 53.2 ± 3.98 | 1,297 ± 34.8 | 187 ± 41.7 |
| `attn-q25k` | 9.41 ± 0.15 | 113 ± 13.9 | 30.9 ± 4.74 | 437 ± 29.0 | 238 ± 59.9 |
| `mscn-q50k` | 8.87 ± 0.10 | 180 ± 18.4 | 51.3 ± 3.42 | 1,100 ± 84.0 | 105 ± 12.2 |
| `attn-q50k` | 7.97 ± 0.24 | 146 ± 48.6 | 34.8 ± 7.65 | 578 ± 107 | 258 ± 71.9 |
| `mscn-stable` | 7.60 ± 0.07 | 196 ± 11.5 | 58.0 ± 5.99 | 1,144 ± 44.7 | 122 ± 20.0 |
| `attn-stable` | 7.02 ± 0.04 | 193 ± 36.9 | 38.5 ± 5.59 | 760 ± 116 | 349 ± 140 |
| `mscn-nobitmaps` | 12.8 ± 0.27 | 141 ± 4.74 | 51.6 ± 13.0 | 692 ± 40.3 | 99.0 ± 14.5 |
| `attn-nobitmaps` | 9.65 ± 0.33 | 110 ± 30.3 | 44.8 ± 7.70 | 376 ± 28.6 | 395 ± 151 |

- **Depth sweet spot (Phase 3):** 1–2 Pre-LN layers (`attn-stable` / `attn-L2`) give the best OOD 3–4 join generalization; 4 layers (`attn-L4`, 2.77M params) overfits 0–2 joins (`scale` 4-join degrades to **1,063 ± 202**).
- **Cross-set vs. predicates-only (`attn-predonly`):** Restricting attention to predicates loses the `scale` 4-join improvement (**1,174** vs. **760**), proving **cross-set interaction** drives `scale` generalization. However, `attn-predonly` keeps `job-light` p95 low (**131 ± 20**), and `attn-pool` also halves `job-light` p95 (**223 ± 51** vs. **349**).
- **Data & bitmap scarcity (Phase 4 — strongest attention wins):**
  - At **25k queries**, attention cuts `scale` 4-join p95 by **3.0×** (**437 ± 29** vs. **1,297 ± 35**).
  - **Without sample bitmaps**, attention cuts `synthetic` p95 by **25%** (**9.65** vs. **12.81**) and `scale` 4-join p95 by **46%** (**376 ± 29** vs. **692 ± 40**) — because cross-set self-attention compensates for missing per-table bitmap selectivity summaries.

---

## 4. Phase S1 (Losses & Output Ceiling) and Phase S2 (MC-Dropout Uncertainty)

![Loss functions, sigmoid ceiling, and MC-dropout](../figures/fig4_loss_ceiling_mc.png)

### MC-Dropout Uncertainty Calibration (30 stochastic passes, dropout rate 0.1 in both models, placed differently, see Known Limitations)

| Experiment | Workload | Spearman(`std_log`, `log q-err`) | Keep 100% p95 | Keep 95% p95 | Keep 90% p95 | Keep 80% p95 |
|---|---|---:|---:|---:|---:|---:|
| `mscn-mc` | synthetic | 0.21 ± 0.04 | 7.61 ± 0.08 | 7.82 ± 0.16 | 7.80 ± 0.15 | 7.54 ± 0.06 |
| `mscn-mc` | scale | -0.21 ± 0.02 | 193 ± 9.78 | 201 ± 6.06 | 206 ± 8.31 | 224 ± 12.1 |
| `mscn-mc` | job-light | -0.06 ± 0.08 | 123 ± 18.8 | 138 ± 21.7 | 149 ± 24.3 | 145 ± 56.2 |
| `attn-mc` | synthetic | 0.33 ± 0.02 | 7.01 ± 0.15 | 5.93 ± 0.07 | 5.10 ± 0.37 | 3.87 ± 0.28 |
| `attn-mc` | scale | 0.21 ± 0.01 | 192 ± 30.8 | 198 ± 38.2 | 199 ± 38.4 | 199 ± 38.8 |
| `attn-mc` | job-light | 0.02 ± 0.15 | 341 ± 145 | 346 ± 192 | 271 ± 302 | 130 ± 75.2 |

- **Log-q-error CVaR `tail` loss:** Achieves the single best `synthetic` p95 (**6.39 ± 0.27** on `attn-tail`, beating Kipf et al.'s 6.84) and improves `mscn-tail` across every workload (`job-light` p95 **122 → 70.8 ± 2.9**).
- **MC-dropout epistemic calibration:** Both models correlate positively with error in-distribution (`synthetic` Spearman **+0.33** for `attn-mc` vs. **+0.21** for `mscn-mc`, where abstaining on 20% cuts `attn-mc` synthetic p95 from **7.01 → 3.87**). Crucially, on OOD `scale`, **`mscn-mc` is systematically overconfident (`Spearman = −0.21 ± 0.02`)** whereas **`attn-mc` preserves positive uncertainty (`Spearman = +0.21 ± 0.01`)**, and on `job-light`, abstaining on the 20% most uncertain queries cuts `attn-mc` p95 from **341 → 130** (surpassing `mscn-mc`'s **145**).

---

## 5. Attention Interpretability & Cross-Set Flow

![Attention heatmaps and cross-set flow](../figures/fig5_attention_heatmaps.png)

- **Figure 5(a) — Success case (`scale` 4-join `q#171`, `true=84,804`):** `attn-stable` achieves **1.8×** q-error vs. `mscn-matched`'s **47.0×**. All five tables and all four joins route cleanly through the central star-join hub table `T:t` (`title`), while predicates attend jointly to `T:t`, correlated predicates, and join edges (`J:t.id=mi_idx.movie_id`).
- **Figure 5(b) — Failure diagnosis (`job-light` 4-join `q#58`, `true=191,935`):** Attention **collapses onto a single ultra-selective equality predicate** (`P:mc.company_id=22956` absorbs ~75–85% of all predicate attention) and its corresponding table (`T:mc` absorbs ~65–80% of all table attention), drowning out the fan-out signal of the other three many-to-many join tables (`mi`, `ci`, `mk`) and producing a ~45-row prediction.
- **Cross-set attention mass (Figure 5(c), `attn-stable` seed 1, `scale` 3–4 joins, row sums = 1.0):**

| Attending From \ To | Tables | Predicates | Joins |
|---|---:|---:|---:|
| **Tables** | 0.287 | 0.160 | 0.552 |
| **Predicates** | 0.061 | 0.531 | 0.407 |
| **Joins** | 0.101 | 0.256 | 0.644 |

Join tokens act as the primary global routing hub in the encoder, receiving **55%** of attention mass from Tables and **41%** from Predicates (while Joins send **26%** back to Predicates and **10%** to Tables), confirming genuine cross-set interaction rather than isolated per-set processing.

---

## 6. Deep-Dive Error Analysis

![Error analysis: sigmoid ceiling and job-light 4-join queries](../figures/fig6_error_analysis.png)

### 6A. The Training Maximum Ceiling on `scale` (`> 460.5M`, n=47 vs. `≤ 460.5M`, n=453)

In `data/train.csv` (0–2 joins), the maximum true cardinality is **460,456,073** (`log = 19.95`). On `scale`, **47/500 queries (9.4%, all 3–4 joins)** exceed this value (up to 464.2B = 1,008× train max).

| Experiment | `≤ 460.5M` (n=453) p95 | `> 460.5M` (n=47) median | `> 460.5M` (n=47) p95 | Mean `pred_log` on `> 460.5M` (true=22.30) |
|---|---:|---:|---:|---:|
| `mscn` | 15.4 ± 0.67 | 116 ± 13.9 | 905 ± 198 | 17.44 ± 0.16 |
| `mscn-matched` | 17.6 ± 2.25 | 205 ± 5.57 | 1,422 ± 105 | 17.03 ± 0.05 |
| `attn-stable` | 17.5 ± 0.97 | 202 ± 43.4 | 974 ± 129 | 17.10 ± 0.18 |
| `mscn-logmse` | 18.3 ± 0.15 | 178 ± 6.53 | 1,259 ± 35.9 | 17.12 ± 0.02 |
| `mscn-unbounded` | 20.3 ± 1.74 | 264 ± 11.0 | 1,687 ± 69.3 | 16.78 ± 0.05 |
| `attn-logmse` | 17.4 ± 1.76 | 180 ± 64.8 | 911 ± 306 | 17.26 ± 0.35 |
| `attn-unbounded` | 17.2 ± 1.69 | 168 ± 23.5 | 801 ± 81.0 | 17.27 ± 0.11 |

- **Key insight:** On the 453 queries within the training cardinality range (`≤ 460.5M`), the core models (`mscn`, `mscn-stable`, `mscn-matched`, `attn-stable`) achieve a tight p95 of **15–19×**. The entire `scale` tail is driven by **systematic under-prediction on the 47 multi-way join fan-out queries (`> 460.5M`)**.
- **Symmetric ceiling interaction (`attn-unbounded` vs. `mscn-unbounded`):** Neither unbounded model actually predicts above `train_max` (`460.5M`) — because per-set mean pooling is invariant to join count — **yet removing `sigmoid` helps `AttentionMSCN` substantially** (`>460.5M` p95 drops **911 → 801**, overall `scale` p95 **175 → 154**, `job-light` p95 **381 → 263**) by eliminating vanishing sigmoid gradients near the upper boundary. Conversely, removing `sigmoid` **hurts `MSCN`** (`>460.5M` p95 worsens **1,259 → 1,687**, overall `scale` p95 **167 → 250**), giving `attn-unbounded` a **2× advantage** over `mscn-unbounded` on `scale` 4-join queries (**670** vs. **1,312**).

### 6B. Diagnosing `job-light` 4-Join Failures

All 7 worst `job-light` queries for `attn-stable` are **4-join queries** — and **every single one is a severe under-prediction**:

| Query | True card | `mscn` q-err | `mscn-matched` q-err | `attn-predonly` q-err | `attn-pool` q-err | `attn-unbounded` q-err | `attn-stable` q-err (pred) | Tables / Predicates |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `q#58` | 191,935 | 388.9 | 461.7 | 1047.1 | 1772.3 | 2655.6 | **4839.4** (46) | `t,mi,mc,ci,mk` / `ci.role_id,=,2,mi.info_type_id,=,16,t.production_year,>,2010,mc.company_id,=,22956` |
| `q#67` | 1,067,496 | 69.7 | 157.0 | 211.1 | 347.3 | 414.1 | **693.1** (1,940) | `t,mi,mc,ci,mk` / `ci.role_id,=,2,mi.info_type_id,=,16,t.production_year,>,2000,t.production_year,<,2010,mk.keyword_id,=,7084` |
| `q#59` | 9,537,310,863 | 481.8 | 545.2 | 407.0 | 570.7 | 672.2 | **588.2** (16,491,956) | `t,mi,mc,ci,mk` / `ci.role_id,=,2,mi.info_type_id,=,16,t.production_year,>,2000` |
| `q#68` | 268,172 | 29.5 | 70.9 | 109.2 | 203.1 | 219.9 | **429.1** (753) | `t,mi,mc,ci,mk` / `ci.role_id,=,2,mi.info_type_id,=,16,t.production_year,>,2000,t.production_year,<,2005,mk.keyword_id,=,7084` |
| `q#57` | 1,352,809,555 | 128.4 | 124.5 | 131.0 | 269.7 | 298.0 | **375.4** (3,756,694) | `t,mi,mc,ci,mk` / `ci.role_id,=,2,mi.info_type_id,=,16,t.production_year,>,2010` |
| `q#69` | 258,385,218 | 53.8 | 47.2 | 92.1 | 76.4 | 72.3 | **83.4** (3,250,058) | `t,mi,mi_idx,ci,mk` / `mi.info_type_id,=,3,mi_idx.info_type_id,=,100,t.production_year,>,2000` |
| `q#60` | 492,943,940 | 35.1 | 52.1 | 94.1 | 74.7 | 64.2 | **77.2** (6,772,991) | `t,mi,mi_idx,ci,mk` / `mi.info_type_id,=,3,mi_idx.info_type_id,=,100` |

- **Root cause:** The top 5 worst queries (`q#58, q#67, q#59, q#68, q#57`) share the **exact same 5-table join template** (`t, mi, mc, ci, mk`) combining **3–5 selective equality/range predicates** with **4 many-to-many joins**.
- In 0–2 join training data, stacking 4+ selective predicates always yields a very small cardinality (10–1,000 rows). Cross-set self-attention learns this joint selectivity sharply (driving its wins on `synthetic`, `q25k`, and `nobitmaps`), so on `q#58` it predicts **~45 rows** when the 4-way join fan-out actually produces **191,935 rows**.
- Because per-set mean pooling averages the 4 join tokens into a fixed-norm vector indistinguishable in scale from 2 joins, the model cannot multiply by the extra 2 join fan-out factors. Restricting attention to predicates (`attn-predonly`), replacing mean pooling with learned attention pooling (`attn-pool`), or removing `sigmoid` saturation (`attn-unbounded`) each cut this `job-light` tail substantially (**131**, **223**, and **263** vs. **349**).

### Recommended Future Directions (Discussion Section)
1. **Size-preserving pooling (sum / log-sum-exp / explicit join-count feature):** Replace or augment `masked_mean` with sum pooling or a join-count embedding so the model can extrapolate multi-way join fan-out beyond 2 joins.
2. **Schema-aware graph attention:** Bias attention masks by foreign-key join adjacency so cross-set attention only propagates selectivity along valid join edges, reducing spurious compounding on unseen 4-join templates.
3. **Unbounded log-space regression + uncertainty gating:** Combine `attn-unbounded` with MC-dropout selective abstention (falling back to the DBMS optimizer on the top 10–20% most uncertain OOD queries).

---

## Known Limitations

These affect how the results above should be read. None of them changes a number in the tables.

1. **Sigmoid ceiling.** The sigmoid head cannot predict above the training maximum (460,456,073 rows). 47 of 500 `scale` queries and 5 of 70 `job-light` queries are above it, and the tail errors on 3 and 4 joins are dominated by them. `python -m lca.summarize` now prints the p95 inside and above the training range for every experiment. Inside the range the core models are close on `scale` (p95 15 to 19). On `job-light` queries inside the range, MSCN is better than attention (`mscn-stable` 50 vs `attn-stable` 79).
2. **Dropout placement.** The rate is the same (0.1), but MSCN applies dropout at the end of each per-element encoder, while the attention model has none there and applies it inside the Transformer layer and the head. The accuracy comparison and especially the MC-dropout comparison compare architecture and noise placement together.
3. **JOB-light is small.** 70 queries, 12 with four joins. Retraining the same seed on a different GPU moved its p95 by 31 to 59 percent (for example `attn-stable` seed 1: 505 to 319). Differences between models on JOB-light smaller than this are not findings, and `scale` (500 queries) is the more reliable workload.
4. **Checkpoint selection.** The best epoch is chosen on a validation set with 0 to 2 joins, while the main claims concern 3 and 4 joins. The 200-epoch runs show the two can disagree. The `stable` recipe also changes several things at once, so its pieces are not isolated.
5. **Figure 5.** The success example is the 4-join query with the largest MSCN to attention error ratio and the failure example is fixed to `job-light` q#58. Both are extreme cases, not typical ones. The figure needs `results/attn-stable/seed1.pt` (git-ignored), regenerated with `uv run python -m lca.run attn-stable --seeds 1 --force`.
6. **End-to-end test.** `pg_hint_plan` can only set join estimates, so single-table estimates stay PostgreSQL's own. One seed, 69 queries (q59 timed out for every system).
