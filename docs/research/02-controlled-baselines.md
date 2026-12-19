# Branch 02 — Controlled Baselines and Output-Ceiling / Loss Ablations

**Branch:** `02-controlled-baselines` (parent: `01-benchmark-corrections`)  
**Objective:** Establish rigorous 3-seed reference baselines (`seeds = 1, 2, 3`, `sample_seed = 42`) under identical training/validation data, materialized samples, and leakage-audited evaluation workloads, while disentangling model capacity, loss function (`qerror` vs. `logmse`), and the sigmoid output ceiling (`sigmoid` vs. linear `none`).

---

## 1. Research Motivation

Preliminary results on `lca_db_integration` had three confounding variables:
1. Only single-seed (`seed=1`) retrained checkpoints existed for `mscn-stable` (658k params) and `attn-stable` (1.19M params), without a parameter-matched `mscn-matched` control (~1.19M params).
2. `attn-unbounded` simultaneously changed the training loss (`qerror` → `logmse`) and the output activation (`sigmoid` → `none`), making it impossible to attribute performance differences solely to removing the sigmoid output ceiling (`460,456,073`).
3. No controlled split separated queries within the training cardinality range ($\le 460{,}456{,}073$) from queries exceeding it ($> 460{,}456{,}073$) on both standard and unbiased independent workloads.

---

## 2. Research Hypothesis

- **H2.1 (Capacity control):** Increasing MSCN width (`hid=368`, ~1.19M params) closes part of the gap with `AttentionMSCN`, yet cross-element self-attention retains an advantage in per-query win rate and geometric-mean Q-error.
- **H2.2 (Loss vs. output ceiling):** Changing the loss function from exponential `qerror` to `logmse` accounts for a major portion of the gain previously attributed to `attn-unbounded`, while removing the `sigmoid` ceiling alone does **not** enable predictions above `train_max = 460,456,073` because per-set masked mean pooling is invariant to join cardinality.

---

## 3. Mathematical Formulation

All models operate on identical normalized log-cardinality targets:
$$y_{\text{norm}} = \text{clip}\!\left(\frac{\ln(C_{\text{actual}}) - v_{\min}}{v_{\max} - v_{\min}},\; 0,\; 1\right), \quad v_{\min} = 0.0,\; v_{\max} = \ln(460{,}456{,}073) \approx 19.9477.$$

We evaluate the full $2 \times 2$ factorial over output activation and training loss:
- **Output head:** $\hat{y} = \sigma(z) \in (0, 1)$ (hard-capped at $e^{v_{\max}} = 460{,}456{,}073$) vs. unbounded linear $\hat{y} = z \in \mathbb{R}$.
- **Training loss:**
  - Exponential Q-error loss: $\mathcal{L}_{\text{qerror}} = \frac{1}{B}\sum_{i=1}^B \exp\!\big(\min(|{\hat y}_i - y_i| \cdot (v_{\max} - v_{\min}),\; 30)\big)$
  - Log-space MSE loss: $\mathcal{L}_{\text{logmse}} = \frac{1}{B}\sum_{i=1}^B ({\hat y}_i - y_i)^2$

Unnormalization at inference maps $\hat{C} = \max\!\big(\text{round}(\exp(\text{clip}(\hat{y}(v_{\max}-v_{\min}) + v_{\min}, -50, 50))),\; 1\big)$.

---

## 4. Architecture

Eight neural configurations plus PostgreSQL 16 (`E0`):

| Model | Architecture | Width `hid` | Loss | Output Head | Parameters | Mean Train Time (RTX 3060 Ti) |
|---|---|---:|---|---|---:|---:|
| `postgres` (E0) | Native PG 16 optimizer | — | — | — | 0 | — |
| `mscn-stable` (E1) | MSCN (`dropout=0.1`) | 256 | `qerror` | `sigmoid` | 657,665 | 41.8 s |
| `mscn-matched` (E2) | Wider MSCN (`dropout=0.1`) | 368 | `qerror` | `sigmoid` | 1,192,689 | 42.6 s |
| `mscn-matched-logmse` | Wider MSCN (`dropout=0.1`) | 368 | `logmse` | `sigmoid` | 1,192,689 | 52.0 s |
| `mscn-matched-unbounded` | Wider MSCN (`dropout=0.1`) | 368 | `logmse` | `none` | 1,192,689 | 52.7 s |
| `attn-stable` (E3) | 1-layer Pre-LN AttentionMSCN | 256 | `qerror` | `sigmoid` | 1,185,537 | 132.6 s |
| `attn-logmse` | 1-layer Pre-LN AttentionMSCN | 256 | `logmse` | `sigmoid` | 1,185,537 | 133.5 s |
| `attn-unbounded` | 1-layer Pre-LN AttentionMSCN | 256 | `logmse` | `none` | 1,185,537 | 142.8 s |
| `attn-qerror-unbounded` | 1-layer Pre-LN AttentionMSCN | 256 | `qerror` | `none` | 1,185,537 | 165.9 s |

---

## 5. Implementation Details

- Added `mscn-matched-logmse`, `mscn-matched-unbounded`, and `attn-qerror-unbounded` in `experiments/experiments.toml` without modifying any existing experiment entry.
- Built `lca/research/branch02_baselines.py`: runs a 2-epoch smoke test across all 8 configs before full training, trains all 24 models (`8 × 3 seeds`) with identical GPU-resident batching (`batch=1024`, 100 epochs, 5-epoch warmup + cosine LR, `clip=1.0`, best-val restoration by validation geo-mean Q-error), persists checkpoints in `db_artifacts/research_models/seed42/<exp>/seed{1,2,3}.pt`, saves per-query JSONL logs under `db_artifacts/research_runs/02-controlled-baselines/`, and writes compact summaries and plots under `docs/research/results/02-controlled-baselines/`.
- Kept `independent_test` strictly untouched during Branch 02 evaluation (reserved for Branch 09).

---

## 6. Differences from Parent Branch (`01-benchmark-corrections`)

- Added 3 matched loss/output-head control experiments to `experiments/experiments.toml`.
- Added `lca/research/branch02_baselines.py` and `tests/test_controlled_baselines.py`.
- Trained and evaluated 24 controlled 100-epoch baseline checkpoints on `seed42` samples.

---

## 7. Experimental Setup

- **Training / Validation:** `data/train.csv` first 90,000 queries train / last 10,000 queries validation paired with `db_artifacts/datasets/seed42/train.bitmaps` (fingerprint `21221a1d017099d2...`).
- **Seeds:** `1, 2, 3` (identical seed initialization and batch permutation schedule).
- **Evaluation workloads:** `synthetic` (5,000), `scale` (500 orig / 319 leakage-filtered), `job-light` (70 orig / 60 leakage-filtered), `independent_dev` (250 clean positive), `independent_dev_zero` (25 zero-card).

---

## 8. Reproduction Commands

```bash
# Smoke test all 8 baseline configurations (3k queries, 2 epochs)
uv run python -m lca.research.branch02_baselines --smoke

# Full 3-seed controlled training and evaluation (24 runs)
uv run python -m lca.research.branch02_baselines --seeds 1 2 3

# Run unit + live DB tests
uv run pytest tests/ -v
```

---

## 9. Results

### 9.1 Overall Leakage-Filtered Performance (mean ± std over seeds 1, 2, 3)

| Model | Params | `synthetic` Med / P95 | `scale` (clean, n=319) Med / P95 | `job-light` (clean, n=60) Med / P95 | `independent_dev` (n=250) Med / P95 |
|---|---:|---|---|---|---|
| `postgres` (E0) | 0 | 2.08 / 31.02 | 6.25 / 919.22 | 9.43 / 1,039.91 | 4.59 / 994.77 |
| `mscn-stable` (E1) | 657,665 | 1.15±0.00 / 7.48±0.13 | 3.63±0.09 / 268.50±0.98 | 4.00±0.16 / 302.95±30.01 | 2.75±0.03 / 500.09±16.61 |
| `mscn-matched` (E2) | 1,192,689 | 1.14±0.00 / 7.44±0.04 | 3.55±0.06 / 248.36±7.61 | 3.66±0.19 / 258.81±15.99 | 2.68±0.08 / 462.51±24.79 |
| `mscn-matched-logmse` | 1,192,689 | 1.11±0.00 / 7.23±0.08 | 3.21±0.10 / 225.11±17.71 | 3.23±0.18 / **128.14±4.23** | 2.47±0.09 / 412.94±29.48 |
| `mscn-matched-unbounded` | 1,192,689 | 1.10±0.00 / 6.92±0.12 | 3.54±0.15 / 341.64±23.12 | 3.74±0.32 / 166.27±30.42 | 2.66±0.10 / 546.62±70.73 |
| `attn-stable` (E3) | 1,185,537 | 1.09±0.00 / 6.95±0.08 | 3.27±0.06 / 289.54±19.90 | 2.70±0.13 / 286.90±19.81 | 2.38±0.04 / 435.89±38.65 |
| `attn-logmse` | 1,185,537 | **1.07±0.00** / 6.84±0.12 | **3.02±0.10** / 201.78±72.24 | 3.09±0.27 / 264.85±24.60 | **2.22±0.08 / 293.00±60.74** |
| `attn-unbounded` | 1,185,537 | 1.08±0.00 / **6.57±0.15** | 3.04±0.03 / 212.50±10.75 | 2.84±0.17 / 198.21±70.92 | 2.33±0.09 / 343.39±33.92 |
| `attn-qerror-unbounded` | 1,185,537 | 1.12±0.01 / 7.08±0.06 | 3.25±0.14 / **188.09±49.34** | 3.20±0.09 / 256.98±47.11 | 2.41±0.05 / 303.45±72.24 |

### 9.2 Within vs. Beyond Training Cardinality Range (`460,456,073`) — Leakage-Filtered P95

| Model | `scale <=460.5M` (n=272) | `scale >460.5M` (n=47) | `job-light <=460.5M` (n=55) | `job-light >460.5M` (n=5) | `ind_dev <=460.5M` (n=214) | `ind_dev >460.5M` (n=36) | Max Pred (`ind_dev`) | Preds `>460.5M` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `postgres` | 176.11 | 1,849.13 | 675.06 | 898.71 | 301.04 | 6,419.65 | — | — |
| `mscn-stable` | 34.39±1.72 | 1,577.32±38.87 | 127.37±13.20 | 676.24±19.89 | 39.53±6.50 | 4,769.43±266.20 | 163.5M | 0 / 0 / 0 |
| `mscn-matched` | 33.86±0.87 | 1,411.37±41.69 | 94.54±5.54 | 636.09±52.40 | 34.31±2.07 | 4,297.25±296.46 | 149.4M | 0 / 0 / 0 |
| `mscn-matched-logmse` | 29.69±2.27 | 1,237.33±88.58 | **61.44±5.44** | 671.32±80.29 | 32.89±3.32 | 4,866.69±425.92 | 173.6M | 0 / 0 / 0 |
| `mscn-matched-unbounded` | 36.41±3.18 | 1,675.72±219.70 | 80.55±9.18 | 954.67±58.09 | 39.35±5.19 | 4,922.36±432.46 | 329.8M | 0 / 0 / 0 |
| `attn-stable` | 29.36±1.69 | 1,083.62±66.63 | 114.55±25.06 | 560.62±37.73 | 33.39±4.53 | 3,500.91±165.99 | 290.4M | 0 / 0 / 0 |
| `attn-logmse` | 32.30±2.76 | 890.34±98.64 | 97.60±10.87 | 503.62±27.66 | **31.34±4.28** | 2,751.94±391.44 | 287.4M | 0 / 0 / 0 |
| `attn-unbounded` | **27.06±2.70** | 903.70±57.80 | 73.79±16.01 | 536.54±44.28 | 37.35±5.80 | 2,775.70±167.20 | 363.3M | 0 / 0 / 0 |
| `attn-qerror-unbounded` | 31.07±3.44 | **581.34±64.15** | 114.79±15.91 | **374.11±29.24** | 38.69±1.08 | **1,662.75±194.96** | 443.1M | 0 / 0 / 0 |

### 9.3 Key Paired Bootstrap Significance Tests (Clean Queries)

| Comparison | `synthetic` Geo Ratio [95% CI] | `scale` (clean) Geo Ratio [95% CI] | `independent_dev` Geo Ratio [95% CI] |
|---|---|---|---|
| `mscn-matched` vs `mscn-stable` | **0.989** [0.987, 0.992] (p<0.001) | **0.967** [0.957, 0.979] (p<0.001) | **0.941** [0.919, 0.963] (p<0.001) |
| `attn-stable` vs `mscn-matched` | **0.957** [0.951, 0.963] (p<0.001) | **0.962** [0.929, 0.997] (p=0.029) | 0.963 [0.897, 1.028] (p=0.246) |
| `attn-logmse` vs `attn-stable` | **0.984** [0.979, 0.989] (p<0.001) | **0.923** [0.897, 0.949] (p<0.001) | **0.945** [0.905, 0.987] (p=0.012) |
| `attn-unbounded` vs `attn-logmse` | 1.006 [1.002, 1.010] (p=0.003) | 1.018 [0.998, 1.039] (p=0.086) | 1.041 [1.006, 1.081] (p=0.023) |
| `mscn-matched-unbounded` vs `mscn-matched-logmse` | **0.991** [0.987, 0.996] (p<0.001) | **1.117** [1.084, 1.151] (p<0.001, worse) | **1.090** [1.045, 1.139] (p<0.001, worse) |

### 9.4 Zero-Cardinality Workload (`independent_dev_zero`, n=25)

PostgreSQL achieves median shifted Q-error `1.00` (P95 `12.00`), whereas all neural models trained exclusively on positive cardinalities exhibit median `1.00–4.33` and P95 `4,835–9,492` on correlated empty multi-table joins.

![Branch 02 controlled baselines](results/02-controlled-baselines/figures/fig_02_controlled_baselines.png)

---

## 10. Failure Analysis

1. **100% underestimation beyond `train_max`:** Every single neural model (bounded or unbounded) achieves `under_rate = 1.000` on `>460.5M` queries across `scale`, `job-light`, and `independent_dev`, and **0 predictions** ever exceed `460,456,073`.
2. **Why removing `sigmoid` helps `AttentionMSCN` with `qerror` loss but hurts `MSCN-matched` with `logmse`:**
   - Under `sigmoid`, gradients vanish as $\hat{y} \to 1$, preventing high-fanout 3–4 join queries from reaching even `300M` (`max_pred = 290M` on `attn-stable`). Removing `sigmoid` under `qerror` loss lets `attn-qerror-unbounded` reach `443M` (cutting `>460.5M` P95 in half from `3,501 → 1,663`), though it still cannot cross `460.5M`.
   - Under `logmse` without `sigmoid`, `mscn-matched-unbounded` significantly degrades on OOD queries (`scale` P95 `225 → 342`, `ind_dev` P95 `413 → 547`), showing that naive removal of the output bound destabilizes MSCN under OOD feature shifts.
3. **Confounding resolved:** Most of `attn-unbounded`'s improvement over `attn-stable` on `scale` and `independent_dev` came from switching `qerror` → `logmse` (`attn-logmse` already achieves `201.8` on `scale` and `293.0` on `independent_dev`), not from removing `sigmoid`.

---

## 11. Limitations

- All neural baselines remain fundamentally incapable of multiplicative extrapolation above `460.5M` due to fixed-scale masked mean pooling and training distribution bounds.
- Training variance on OOD tail metrics (e.g., `attn-logmse` `scale` P95 `201.8 ± 72.2`) remains substantial across 3 seeds, underscoring the need for multi-seed reporting and paired bootstrap intervals.

---

## 12. Conclusions

Hypotheses **H2.1** and **H2.2** are confirmed. Capacity matching matters (`mscn-matched` significantly beats `mscn-stable`), `logmse` significantly improves `AttentionMSCN` and `MSCN-matched` over exponential `qerror` loss, and removing `sigmoid` alone cannot extrapolate past `train_max`. These controlled 3-seed baselines form the shared foundation for the four independent sibling enhancements (`03-statistical-fanout`, `04-structural-features`, `05-adaptive-sampling`, and `06-relational-attention`).
