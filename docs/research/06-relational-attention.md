# Branch 06 — Database-Structure-Aware Relational Self-Attention

**Branch:** `06-relational-attention` (parent: `02-controlled-baselines`; independent sibling of `03`, `04`, `05`)  
**Objective:** Test whether encoding explicit SQL query-graph relations inside Transformer self-attention — via learnable per-head relational logit biases (`attn-relbias`) or hard connectivity masking (`attn-relmask`) — improves accuracy and mitigates attention collapse on 3–4 join queries without adding fanout statistics, structural features, or adaptive sampling.

---

## 1. Research Motivation

In standard `AttentionMSCN`, every table, predicate, and join token can attend freely to every other token without knowing which predicate belongs to which table or which tables a join connects. Prior failure analysis on JOB-light Query #59 showed that unrestricted attention collapses onto a single zero-match predicate (`mc.company_id = 22956`) and its table (`mc`), drowning out the other three joined tables (`mi`, `ci`, `mk`). Injecting explicit SQL graph structure into self-attention directly tests whether relational inductive bias prevents spurious cross-token interactions.

---

## 2. Research Hypothesis

- **H6.1 (Soft relational bias):** Adding learnable per-head biases $B_{h, R_{i,j}}$ indexed by discrete SQL graph relations improves query representation while preserving full cross-set reachability.
- **H6.2 (Hard connectivity masking):** Restricting attention strictly to adjacent SQL graph relations (`rel_mode="hard_mask"`) reduces spurious selectivity collapse onto unrelated branches (such as JOB-light #59), potentially trading off global multi-table context on other queries.

---

## 3. Mathematical Formulation

For concatenated token sequence $X = [H_{\text{tables}};\; H_{\text{predicates}};\; H_{\text{joins}}] \in \mathbb{R}^{L \times d}$ and head $h \in \{1,\dots,H\}$:
$$\text{Attention}_h(Q_h, K_h, V_h) = \text{softmax}\!\left(\frac{Q_h K_h^T}{\sqrt{d_k}} + B_h + M_{\text{pad}} + M_{\text{rel}}\right) V_h$$
where:
- $R \in \{0, \dots, 10\}^{L \times L}$ encodes 11 directed, order-agnostic SQL query-graph relations:
  `0: UNRELATED`, `1: SELF`, `2: PRED_TO_TABLE`, `3: TABLE_TO_PRED`, `4: JOIN_TO_TABLE`, `5: TABLE_TO_JOIN`, `6: SAME_TABLE_PREDS`, `7: TABLES_JOINED`, `8: JOINS_SHARE_TABLE`, `9: PRED_TO_ADJ_JOIN`, `10: JOIN_TO_ADJ_PRED`.
- In `attn-relbias` (`rel_mode="bias"`): $(B_h)_{i,j} = b_{h, R_{i,j}}$ is a learnable scalar parameter initialized to $0$ (recovering exact baseline attention at initialization), and $M_{\text{rel}} = 0$.
- In `attn-relmask` (`rel_mode="hard_mask"`): $B_h = 0$ and $(M_{\text{rel}})_{i,j} = -\infty$ whenever $R_{i,j} = \text{UNRELATED}$ ($i \ne j$).
- $M_{\text{pad}}$ masks all padded key positions to $-\infty$ (leaving each padded query's diagonal unmasked to prevent `NaN` softmax rows, while padded outputs remain strictly masked out before pooling).

Because $R_{i,j}$ depends solely on SQL identity and adjacency (not token index order), permutation invariance and padding invariance are mathematically exact.

---

## 4. Architecture

- `RelationalAttentionMSCN` (`lca/research/relational_attention.py`): replaces `nn.TransformerEncoderLayer` with a Pre-LN `RelationalTransformerLayer` (`RelationalSelfAttention` + 2-layer FFN).
- **Parameter counts & CPU latency (`independent_dev`, single-query warm median):**

| Variant | `rel_mode` | Parameters | $\Delta$ Params | Relation Build (ms) | NN Forward (ms) | Mean Train Time (GPU) |
|---|---|---:|---:|---:|---:|---:|
| `attn-stable` (unrestricted) | `none` (PyTorch MHA) | 1,185,537 | 0 | 0.000 | 0.754 | 132.6 s |
| `attn-relbias` (E9) | `bias` | 1,185,581 | **+44** | 0.039 | 0.895 | 322.4 s |
| `attn-relmask` (ablation) | `hard_mask` | 1,185,537 | **0** | 0.039 | 0.883 | 113.1 s |

*(Note: `attn-relbias` and `attn-relmask` incur ~0.13–0.14 ms extra CPU inference time over PyTorch's fused C++ `MultiheadAttention` kernel due to explicit Python attention score indexing; GPU training of `attn-relbias` is slower due to backward scatter-add into the 44-element `rel_bias` parameter.)*

---

## 5. Implementation Details

- `lca/research/relational_attention.py`: relation matrix builder (`build_relation_matrix`, `build_relation_batch`), `RelationalSelfAttention`, `RelationalTransformerLayer`, and `RelationalAttentionMSCN` with `extract_attention()` and `get_learned_biases()`.
- `lca/research/branch06_relational.py`: smoke test, 3-seed controlled training/evaluation, CPU latency benchmark, learned relational bias heatmap, and head-averaged attention maps for JOB-light #59 and `scale` #171.
- `tests/test_relational_attention.py`: verifies all 11 relation types, exact permutation and padding invariance across all modes, zero-init equivalence to unrestricted attention, and strictly zero `UNRELATED` weights under `hard_mask`.

---

## 6. Differences from Parent Branch (`02-controlled-baselines`)

- Strictly independent of Branches `03`, `04`, and `05`.
- Added `lca/research/relational_attention.py`, `lca/research/branch06_relational.py`, and `tests/test_relational_attention.py`.

---

## 7. Experimental Setup

- Identical `seed42` samples, 90k/10k train/val split, 100 epochs, `qerror` loss, `sigmoid` head, `seeds = 1, 2, 3` as Branch 02.
- Evaluated on `synthetic`, `scale` (orig + clean), `job-light` (orig + clean), `independent_dev`, and `independent_dev_zero`.

---

## 8. Reproduction Commands

```bash
uv run pytest tests/test_relational_attention.py -v
uv run python -m lca.research.branch06_relational --smoke
uv run python -m lca.research.branch06_relational --seeds 1 2 3
```

---

## 9. Results

### 9.1 Controlled 3-Seed Evaluation (Leakage-Filtered Med / Geo / P95, mean ± std)

| Model | `synthetic` Med / Geo / P95 | `scale` (clean) Med / Geo / P95 | `job-light` (clean) Med / Geo / P95 | `independent_dev` Med / Geo / P95 |
|---|---|---|---|---|
| `mscn-matched` | 1.14 / 1.51 / 7.44±0.04 | 3.23 / 5.51 / **248.36±7.61** | 3.72 / 6.07 / 258.81±15.99 | 2.69 / 5.63 / 462.51±24.79 |
| `attn-stable` | 1.09 / 1.45 / 6.95±0.08 | **3.01 / 5.30** / 289.54±19.90 | 3.09 / 5.50 / 286.90±19.81 | **2.44 / 5.42 / 435.89±38.65** |
| `attn-relbias` (E9) | **1.08 / 1.44** / 6.84±0.12 | 3.03 / 5.49 / 325.24±27.96 | 3.18 / 5.60 / 294.14±63.21 | 2.61 / 5.56 / 546.73±61.27 |
| `attn-relmask` | 1.10 / 1.45 / **6.80±0.20** | 3.24 / 5.52 / 321.09±45.27 | **2.61 / 5.06 / 179.83±124.78** | 2.53 / 5.66 / 495.91±71.70 |

### 9.2 Within vs. Beyond `train_max` (`460.5M`) — Clean P95

| Model | `scale <=460.5M` | `scale >460.5M` | `ind_dev <=460.5M` | `ind_dev >460.5M` |
|---|---:|---:|---:|---:|
| `attn-stable` | **29.36±1.69** | **1,083.62±66.63** | 33.39±4.53 | **3,500.91±165.99** |
| `attn-relbias` | 32.37±1.37 | 1,138.79±35.24 | **31.28±3.47** | 3,979.41±226.87 |
| `attn-relmask` | 30.15±2.38 | 1,380.66±120.77 | 31.59±6.50 | 3,706.33±885.64 |

### 9.3 Paired Bootstrap Comparisons vs. `attn-stable` (Clean Queries)

- `attn-relbias`: `synthetic` `geo_ratio = 0.998 [0.995, 1.001]` (`p=0.194`, neutral); `scale` `1.035 [1.021, 1.051]` (`p<0.001`, **slightly worse**); `job-light` `1.018` (`p=0.325`); `independent_dev` `1.026 [0.993, 1.059]` (`p=0.116`).
- `attn-relmask`: `job-light` improves (`geo_ratio = 0.915 [0.807, 1.029]`, win rate **61.7%**, P95 `286.9 → 179.8`), while `scale` (`1.040`) and `independent_dev` (`1.045`) slightly degrade.

### 9.4 Learned Relational Biases & Attention Visualizations

![Learned relational bias weights](results/06-relational-attention/figures/fig_06_learned_relational_biases.png)
![Attention heatmaps on JOB-light #59](results/06-relational-attention/figures/fig_06_attn_job_light_q59.png)
![Attention heatmaps on scale #171](results/06-relational-attention/figures/fig_06_attn_scale_q171.png)

---

## 10. Failure Analysis

1. **Why `attn-relbias` slightly degrades OOD `scale` and `independent_dev` (negative finding preserved):** Inspecting the learned per-head bias table (`seed 1`) reveals that the model places its largest positive bias on `JOINS_SHARE_TABLE` (`mean = +0.310`, up to `+0.533` in Head 1) and `JOIN_TO_ADJ_PRED` (`mean = +0.150`), and negative bias on `SELF` (`-0.125`). During 0–2 join training, each join shares `title` with at most **1** other join; on 4-join evaluation queries, each join shares `title` with **3** other joins, multiplying the `JOINS_SHARE_TABLE` bias mass and perturbing OOD representations on `>460.5M` queries (`ind_dev >460.5M` P95 `3,501 → 3,979`).
2. **JOB-light Query #59 (`actual = 191,935`) — Hard masking mitigates attention collapse:** In `fig_06_attn_job_light_q59.png`, unrestricted `attn-stable` routes heavy attention from unrelated tokens onto `P:mc.company_id=22956` and `T:mc`, yielding `pred = 42` (`Q-error = 4,569.9`). Soft bias (`attn-relbias`) reduces this modestly (`pred = 91`, `Q-error = 2,109.2`), whereas hard connectivity masking (`attn-relmask`) strictly blocks direct attention between `mc`'s predicate and unrelated tables `mi`/`ci`/`mk`, raising the prediction 7× to **`295`** (`Q-error = 650.6` — cutting `job-light` clean P95 from `286.9 → 179.8`).

---

## 11. Limitations

- A single relational Transformer layer only propagates information 1 hop under `hard_mask` (so predicates on different child tables cannot interact directly, explaining the slight ~4% degradation on `scale` / `independent_dev`).
- Soft relational biases overfit the 0–2 join star topology (`JOINS_SHARE_TABLE` density shift from 1 to 3 adjacent joins).
- Standalone relational attention does not address the `460.5M` multiplicative fan-out ceiling.

---

## 12. Conclusions

**H6.1 is not confirmed standalone on OOD star joins** (`attn-relbias` is neutral in-distribution and slightly worse by `2.6%–3.5%` geo-mean on OOD `scale` and `independent_dev` due to `JOINS_SHARE_TABLE` density shift). **H6.2 is partially confirmed:** `attn-relmask` reduces attention collapse on JOB-light Query #59 by **7×** and cuts `job-light` clean P95 from `286.9 → 179.8`, at the cost of a small geo-mean drop on `scale` and `independent_dev`. Both relational modes will remain cleanly configurable in Branch 08 so dev ablations can test whether relational attention helps when paired with residual fanout learning (where multiplicative join scaling is handled explicitly!).
