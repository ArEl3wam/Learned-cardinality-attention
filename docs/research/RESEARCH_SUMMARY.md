# Research Summary — Enhanced Learned Cardinality Estimation

**Repository:** `https://github.com/ArEl3wam/Learned-cardinality-attention`  
**External Reviewer Entry Point:** [`docs/research/INDEPENDENT_REVIEW.md`](INDEPENDENT_REVIEW.md)  
**Offline Verification Guide:** [`docs/research/REPRODUCE.md`](REPRODUCE.md)  
**Database:** IMDb (PostgreSQL 16.8, `62,121,470` rows, 6 participating tables, 20 B-tree indexes)  
**Training / Validation Split:** `data/train.csv` — `90,000` training queries (0–2 joins, max cardinality `460,456,073`) / `10,000` validation queries; deterministic `seed42` materialized samples (`1,000` base rows; nested `1k ⊂ 10k ⊂ 100k` for adaptive sampling).

> **Research Question:** Can incorporating database-specific statistical information, explicit query structure, adaptive nested sampling, relational self-attention, and learned log-space residual corrections improve the accuracy, robustness, and 3–4 join out-of-distribution (OOD) generalization of attention-based cardinality estimation trained only on 0–2 joins?

**Short Answer (Corrected & Independently Confirmed on Fresh Queries):** **Yes — substantially, but selectively, and not via self-attention.** Across both the corrected `independent_test` (`n = 1,000`) and the pre-registered fresh `confirmation_pos` (`n = 2,500`, `500` per join `0..4`, `0` canonical overlap with all `106,857` prior queries), combining **pairwise join fanout statistics**, **unrestricted log-space residual estimation**, and **nested `1k ⊂ 10k ⊂ 100k` adaptive sampling** reduces overall P95 Q-error by `19.6×–30.0×` relative to PostgreSQL 16 (`confirmation_pos`: `1,491.9 → 49.7` for `E12b`) and `5.7×–7.0×` relative to `AttentionMSCN-stable` (`349.7 → 49.7`), reduces beyond-`train_max` (`>460.5M`) Geo-Mean Q-error by `7.35×–8.83×` (`p_Holm = 0.0007`), and reduces zero-cardinality shifted Geo-Mean by `4.2×–5.2×` (`p_Holm = 0.0007`) relative to non-adaptive baselines — at `0.711 ms` median warm CPU latency (excluding SQL parsing).

Equally important, controlled parameter-matched ablations, Branch `10` statistical corrections, and the Branch `14` fresh confirmation benchmark did not support four prior hypotheses:
1. **Attention vs. parameter-matched MSCN (H1 — Not Supported):** At matched parameter counts (`~1.19M`), `AttentionMSCN` (`E3`) does not outperform `MSCN-matched` (`E2`) overall (`confirmation_pos` Geo `5.34` vs `5.27`, `p_Holm = 0.232`) and has significantly higher P95 (`349.7` vs `281.1`, `p = 0.0001`).
2. **Combined Attention vs. Combined MSCN overall (H4 — Confirmed in favor of MSCN):** Under identical 3-pillar enhancements, `E12b` (`comb-mscn-res-adapt`) outperforms `E12` (`comb-res-adapt`) on both `independent_test` (`Geo 3.33` vs `3.51`, `p_Holm = 0.0022`) and `confirmation_pos` (`Geo 3.29` vs `3.39`, `p_Holm = 0.0015`; `P95 49.74` vs `60.96`, `p = 0.0002`), while training ~`3×` faster and running `31%` faster on CPU (`0.711 ms` vs `1.030 ms` excluding parsing). Median Q-error differed in direction across the two workloads: `E12b` had the slightly lower median on `independent_test` (`1.97` vs `2.00`, `p = 0.503`), whereas `E12` had the slightly lower median on `confirmation_pos` (`1.91` vs `1.98`, `p = 0.0477`, 95% CI includes `1.0`).
3. **Combined Attention 3–4 join P95 niche (H5 — Contradicted):** Branch `09`'s earlier non-significant point-estimate advantage for `E12` on `independent_test`'s smaller 3–4 join bins (`n = 200` each; Branch `10` `p = 0.633` / `0.393`) was not reproduced on Branch `14`'s 2.5× larger fresh confirmation set: the standalone 3-join P95 comparison (`37.46` vs `30.45`, `p = 0.272`) remains statistically inconclusive, whereas the standalone 4-join P95 (`201.88` vs `130.96`, `p = 0.0003`) and pooled 3+4-join P95 (`115.06` vs `93.69`, `p_Holm = 0.0015`) statistically favor `E12b`.
4. **Combining all five enhancements (H6 — Contradicted):** Adding structural features and relational attention biases (`E12c`) yields higher Q-error across every tested slice (`confirmation_pos` Geo `3.57` vs `E12b` `3.29`, `p_Holm = 0.0007`; P95 `74.70` vs `49.74`).

> **Scope Caveat:** All claims in this repository pertain strictly to offline cardinality estimation accuracy and standalone Python/PyTorch inference timing on static IMDb star joins. **No production readiness or end-to-end PostgreSQL query-plan execution speedups are claimed**, as live optimizer integration experiments were not conducted.

---

## 1. Branch Hierarchy

Every research phase was implemented, verified, evaluated, documented, and pushed on its designated Git branch without rewriting history (branches `12` and `13` are reserved for future work):

```mermaid
flowchart TD
    BASE["lca_db_integration (4af1fbf)"] --> B01["01-benchmark-corrections (cb70e51)"]
    B01 --> B02["02-controlled-baselines (c2199de)"]
    B02 --> B03["03-statistical-fanout (38c1057)"]
    B02 --> B04["04-structural-features (989f5f5)"]
    B02 --> B05["05-adaptive-sampling (d09e07c)"]
    B02 --> B06["06-relational-attention (338c812)"]
    B03 --> B07["07-residual-learning (88baf02)"]
    B07 --> B08["08-combined-model (20c4e98)"]
    B04 -. "merged" .-> B08
    B05 -. "merged" .-> B08
    B06 -. "merged" .-> B08
    B08 --> B09["09-final-evaluation (1e795bf)"]
    B09 --> B10["10-evaluation-corrections (ef57f78)"]
    B10 --> B11["11-reproducibility (5dedf41)"]
    B11 --> B14["14-confirmation-benchmark (786c31e -> 0fe2d90)"]
    B14 --> B15["15-final-stabilization (HEAD)"]
```

| Branch | Parent | Key Contribution | Tests | Documentation |
|---|---|---|---:|---|
| `01-benchmark-corrections` | `lca_db_integration` | Semantic SQL canonicalization, leakage audit, unbiased star-count workloads, frozen dev/test manifests (`postgres`/`mscn_s1`/`attn_s1` evaluated on `independent_test`), JSONL logging, `--allow-destructive` guard | 52 passed | [`01-benchmark-corrections.md`](01-benchmark-corrections.md) |
| `02-controlled-baselines` | `01-benchmark-corrections` | 3-seed baselines (8 neural configs + PG 16), parameter-matched `MSCN-matched`, 2×2 loss × ceiling disentanglement | 55 passed | [`02-controlled-baselines.md`](02-controlled-baselines.md) |
| `03-statistical-fanout` | `02-controlled-baselines` | Training-only pairwise & independence fanout estimators + Variant C hybrid | 60 passed | [`03-statistical-fanout.md`](03-statistical-fanout.md) |
| `04-structural-features` | `02-controlled-baselines` | 4 toggleable query/table/predicate structural feature groups; OOD query-count ablation | 58 passed | [`04-structural-features.md`](04-structural-features.md) |
| `05-adaptive-sampling` | `02-controlled-baselines` | Reproducible nested `1k ⊂ 10k ⊂ 100k` samples (`seed42`), $\tau$/tier trade-off, 8 scalar adaptive features | 59 passed | [`05-adaptive-sampling.md`](05-adaptive-sampling.md) |
| `06-relational-attention` | `02-controlled-baselines` | 11-relation directed SQL query-graph attention biases and hard connectivity masking | 58 passed | [`06-relational-attention.md`](06-relational-attention.md) |
| `07-residual-learning` | `03-statistical-fanout` | Unrestricted log-space residual estimation over pairwise fanout $C_{\text{base}}$ | 63 passed | [`07-residual-learning.md`](07-residual-learning.md) |
| `08-combined-model` | `07-residual-learning` | Unified configurable `CombinedConfig`, adaptive-to-fanout coupling, dev selection, leave-one-out ablations | 78 passed | [`08-combined-model.md`](08-combined-model.md) |
| `09-final-evaluation` | `08-combined-model` | Full 21-estimator evaluation across 3 seeds on 7 workloads, failure analysis, runtime benchmarks *(corrected in Br. 10)* | 81 passed | [`09-final-evaluation.md`](09-final-evaluation.md) |
| `10-evaluation-corrections` | `09-final-evaluation` | Fixed JOB-light #59 SQL predicate bug programmatically; replaced broken bootstrap p-values with query-clustered `B=10,000` CIs + `R=10,000` permutation tests + Holm–Bonferroni; corrected test-set history; upgraded PG cache to v2 metadata-validated; fixed 4 runtime benchmark bugs | 96 passed | [`10-evaluation-corrections.md`](10-evaluation-corrections.md) |
| `11-reproducibility` | `10-evaluation-corrections` | Compact version-controlled `research_artifacts/` (`5.33 MB` initial), all 8 workloads, `402,249` raw predictions, 51 `.pt` SHA-256 checksums, standalone stdlib+NumPy offline verifier (`scripts/verify_research_results.py`, fresh-clone verified) | 102 passed | [`11-reproducibility.md`](11-reproducibility.md), [`REPRODUCE.md`](REPRODUCE.md), [`ARTIFACT_INDEX.md`](ARTIFACT_INDEX.md) |
| `14-confirmation-benchmark` | `11-reproducibility` | Pre-registered (`786c31e`) fresh confirmation benchmark (`2,500` positive + `250` zero queries, `0` canonical overlap with `106,857` prior queries), formal H1–H6 tests, offline verification, external reviewer summary (`0fe2d90`) | **107 passed** | [`14-confirmation-protocol.md`](14-confirmation-protocol.md), [`14-confirmation-benchmark.md`](14-confirmation-benchmark.md), [`INDEPENDENT_REVIEW.md`](INDEPENDENT_REVIEW.md) |
| `15-final-stabilization` | `14-confirmation-benchmark` | Documentation-only consistency stabilization across `README.md` and all summary/reproducibility reports; zero changes to code, models, or raw artifacts | **107 passed** | [`README.md`](../../README.md), [`INDEPENDENT_REVIEW.md`](INDEPENDENT_REVIEW.md), [`REPRODUCE.md`](REPRODUCE.md) |

---

## 2. Experiment Matrix (21 Frozen Estimators)

All 21 estimators share identical training queries (`train[:90k]`), validation queries (`train[90k:]`), `seed42` base samples, training seeds (`1, 2, 3`), and frozen evaluation workloads (`51` unique neural `.pt` checkpoints cryptographically verified via SHA-256):

| ID | Estimator | Backbone | Structural | Pairwise Fanout | Residual Head | Adaptive (1k–100k) | Relational Attn | Params | Train Time (GPU) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **E0** | `E0_postgres` | PG 16.8 Planner | — | — | — | — | — | `0` | — |
| **E1** | `E1_mscn_stable` | MSCN (256) | No | No | No | No | No | `657,665` | `41.8 s` |
| **E2** | `E2_mscn_matched` | MSCN (matched) | No | No | No | No | No | `1,192,689` | `42.6 s` |
| **E3** | `E3_attn_stable` | AttentionMSCN | No | No | No | No | No | `1,185,537` | `132.6 s` |
| **E3b** | `E3b_attn_unbounded` | AttentionMSCN (LogMSE/lin) | No | No | No | No | No | `1,185,537` | `142.8 s` |
| **E4** | `E4_stat_pairwise` | Analytic | No | Yes | No | No | No | `0` | `0.0 s` |
| **E4b** | `E4b_stat_indep` | Analytic (indep) | No | No | No | No | No | `0` | `0.0 s` |
| **E5** | `E5_stat_hybrid` | E4 ($\ge 3$j, non-empty) + E3 | No | Yes | No | No | No | `1,185,537` | `132.6 s` |
| **E6** | `E6_mscn_struct` | MSCN | All 4 | No | No | No | No | `680,961` | `47.5 s` |
| **E6b** | `E6b_mscn_matched_struct` | MSCN-matched | All 4 | No | No | No | No | `1,224,049` | `46.3 s` |
| **E7** | `E7_attn_struct` | AttentionMSCN | All 4 | No | No | No | No | `1,208,833` | `132.9 s` |
| **E8** | `E8_attn_adaptive` | AttentionMSCN | No | No | No | Yes | No | `1,187,585` | `128.7 s` |
| **E8b** | `E8b_mscn_adaptive` | MSCN | No | No | No | Yes | No | `659,713` | `40.3 s` |
| **E9** | `E9_attn_relbias` | AttentionMSCN | No | No | No | No | Bias (11 rels) | `1,185,581` | `322.4 s` |
| **E9b** | `E9b_attn_relmask` | AttentionMSCN | No | No | No | No | Hard Mask | `1,185,537` | `113.1 s` |
| **E10** | `E10_mscn_residual` | MSCN | No | Yes | Yes | No | No | `667,105` | `41.9 s` |
| **E10b** | `E10b_mscn_matched_residual` | MSCN-matched | No | Yes | Yes | No | No | `1,205,713` | `42.6 s` |
| **E11** | `E11_attn_residual` | AttentionMSCN | No | Yes | Yes | No | No | `1,194,977` | `130.0 s` |
| **E12** | `E12_comb_attn` | **AttentionMSCN** | No | **Yes** | **Yes** | **Yes** | No | **`1,197,025`** | `130.6 s` |
| **E12b** | **`E12b_comb_mscn`** | **MSCN-matched** | No | **Yes** | **Yes** | **Yes** | No | **`1,208,657`** | **`43.7 s`** |
| **E12c** | `E12c_comb_all5` | AttentionMSCN | Token | Yes | Yes | Yes | Bias | `1,199,117` | `324.9 s` |

---

## 3. Architecture Diagram (`lca/research/combined.py`)

```mermaid
flowchart LR
    SQL["Input SQL Query"] --> PARSE["SQLGlot Parser"]
    PARSE --> BM1K["Base 1k Sample Bitmaps (1,000 bits / table)"]
    BM1K --> ADAPT{"use_adaptive_sampling?<br/>(matches <= 0 -> 10k -> 100k)"}
    ADAPT -- "Yes" --> AFEATS["8 Scalar Adaptive Features + Refined (m_i, N_i)"]
    ADAPT -- "No" --> BASEC["Base 1k Counts (m_i, 1000)"]

    AFEATS --> STAT["StatisticalFanoutEstimator<br/>(Pairwise or Independence -> log C_base + Stat Context)"]
    BASEC --> STAT

    BM1K --> TOK["Table / Predicate / Join Token Encoders<br/>(+ optional Structural & Adaptive features)"]
    AFEATS --> TOK

    TOK --> ENC{"Backbone"}
    ENC -- "MSCN-matched (E12b)" --> MPOOL["Independent Set MLPs + Masked Mean Pooling"]
    ENC -- "AttentionMSCN (E12)" --> TENC["Transformer Encoder<br/>(+ optional Relational Bias / Mask)"]
    TENC --> APOOL["Masked Mean Pooling"]

    STAT --> HEAD["Head MLP (+ Stat Context MLP)"]
    MPOOL --> HEAD
    APOOL --> HEAD

    HEAD --> RES["Unrestricted Log Residual f_theta(X)"]
    STAT --> SUM(("log C_base + f_theta(X)"))
    RES --> SUM
    SUM --> OUT["exp(clip(., 0, 40)) -> Cardinality Estimate"]
```

---

## 4. Comparative Results: Original (`independent_test`) vs. Fresh Confirmation (`confirmation_pos`)

Note on test-set history (documented honestly in Branch `10`): `independent_test` (`n = 1,000`) was previously accessed on Branch `01` by `postgres`, `mscn_s1`, and `attn_s1` (never by Branches `02`–`08`). Branch `14`'s `confirmation_pos` (`n = 2,500`, `500` per join `0..4`) and `confirmation_zero` (`n = 250`) are **genuinely fresh, pre-registered, zero-overlap** workloads.

### 4.1 Focus Estimators Side-by-Side (3-Seed Mean ± Sample Std `ddof=1`)

| Estimator | `ind_test` (`n=1,000`) Geo / P95 | `conf_pos` (`n=2,500`) Geo (±std) / P95 (±std) | `conf_pos` 3-Join P95 | `conf_pos` 4-Join P95 | `conf_pos` `>460.5M` (`n=317`) Geo / P95 | `conf_pos` Empty-1k (`n=662`) Geo / P95 | `conf_zero` (`n=250`) Shifted Geo / P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **E0** `postgres` | `8.69` / `1,022.7` | `9.61±0.00` / `1,491.9±0.0` | `552.5` | `9,046.3` | `133.2` / `5,267.1` | `19.09` / `6,608.1` | **`1.47` / `14.0`** |
| **E1** `mscn_stable` | `5.50` / `302.8` | `5.49±0.02` / `302.6±6.3` | `90.4` | `2,369.4` | `186.7` / `4,607.9` | `6.42` / `194.2` | `22.92` / `14,997.9` |
| **E2** `mscn_matched` | `5.29` / `280.8` | `5.27±0.15` / `281.1±24.7` | `91.2` | `2,158.3` | `170.3` / `4,176.5` | `6.24` / `173.2` | `25.41` / `16,502.7` |
| **E3** `attn_stable` | `5.32` / `343.4` | `5.34±0.10` / `349.7±28.1` | `79.2` | `2,367.5` | `160.6` / `3,294.9` | `6.75` / `283.4` | `18.43` / `13,629.2` |
| **E4** `stat_pairwise` | `5.74` / `207.0` | `6.15±0.00` / `315.7±0.0` | `85.1` | `835.2` | `28.9` / `376.1` | `24.37` / `1,389.5` | `38.29` / `43,584.1` |
| **E5** `stat_hybrid` | `3.87` / `86.0` | `3.99±0.00` / `108.4±3.1` | `48.6` | `392.2` | `28.7` / `358.2` | `6.75` / `283.4` | `18.43` / `13,629.2` |
| **E8** `attn_adaptive` | `4.91` / `303.1` | `4.71±0.08` / `296.9±19.1` | `75.1` | `2,331.0` | `161.6` / `3,492.0` | `4.77` / `112.4` | `3.52` / `190.9` |
| **E10b** `mscn_matched_res` | `3.67` / `61.0` | `3.73±0.09` / `63.8±2.7` | `32.1` | `183.2` | `19.5` / `96.7` | `6.55` / `163.2` | `17.92` / `35,570.8` |
| **E11** `attn_residual` | `3.75` / `69.4` | `3.77±0.07` / `70.3±7.1` | `43.1` | `231.2` | `21.9` / `105.3` | `6.25` / `154.0` | `16.97` / `14,888.9` |
| **E12c** `comb_all5` | `3.65` / `73.3` | `3.57±0.17` / `74.7±4.3` | `48.5` | `289.5` | `23.2` / `120.9` | `4.90` / `133.7` | `4.60` / `237.9` |
| **E12** `comb_attn` | `3.51` / `62.4` | `3.39±0.08` / `61.0±6.1` | `37.5` | `201.9` | `21.9` / `105.9` | `4.57` / `97.9` | `4.01` / `161.6` |
| **E12b** **`comb_mscn`** | **`3.33` / `52.2`** | **`3.29±0.05` / `49.7±2.9`** | **`30.5`** | **`131.0`** | **`19.3` / `85.2`** | **`4.34` / `85.3`** | `4.00` / `176.9` |

### 4.2 Consistency Across All Six Clean Positive Workloads (Geo-Mean / P95)

| Estimator | `synthetic` (`5,000`) | `scale` Clean (`319`) | `job-light` Clean (`60`) | `ind_dev` (`250`) | `ind_test` (`1,000`) | `confirmation_pos` (`2,500`) |
|---|---:|---:|---:|---:|---:|---:|
| **E0** PostgreSQL 16 | `2.96` / `31.02` | `12.49` / `919.22` | `14.69` / `1,039.9` | `8.42` / `994.77` | `8.69` / `1,022.7` | `9.61` / `1,491.9` |
| **E2** MSCN-matched | `1.51` / `7.44` | `5.51` / `248.36` | `6.07` / `258.8` | `5.63` / `462.51` | `5.29` / `280.8` | `5.27` / `281.1` |
| **E3** Attn-stable | `1.45` / `6.95` | `5.30` / `289.54` | `5.50` / `286.9` | `5.42` / `435.89` | `5.32` / `343.4` | `5.34` / `349.7` |
| **E5** Stat Hybrid | `1.45` / `6.95` | `3.61` / `62.84` | **`3.30` / `70.2`** | `3.84` / `68.93` | `3.87` / `86.0` | `3.99` / `108.4` |
| **E11** Attn + residual | `1.39` / `6.27` | `3.64` / `47.46` | `4.80` / `106.6` | `3.75` / `59.05` | `3.75` / `69.4` | `3.77` / `70.3` |
| **E12** Comb-Attn | **`1.30`** / `4.14` | `3.49` / `46.57` | `4.39` / `83.8` | `3.32` / `55.61` | `3.51` / `62.4` | `3.39` / `61.0` |
| **E12b** **`Comb-MSCN`** | **`1.30` / `4.00`** | **`3.41` / `45.89`** | `4.32` / `73.9` | **`3.29` / `48.51`** | **`3.33` / `52.2`** | **`3.29` / `49.7`** |

---

## 5. Corrected & Confirmed Statistical Significance

All statistical tests use query-clustered paired bootstrap CIs (`B = 10,000`, seed `42`, unit of observation = query, targeting `seed_mean_of_metrics`) paired with two-sided query-level sign-flip permutation tests (`R = 10,000`, Phipson–Smyth floor `0.0001`) and Holm–Bonferroni multiple-comparison control (`alpha = 0.05`):

- **H1 (`E3` vs `E2`, `all_positive`):** `independent_test` Geo ratio `1.0052` (`p_Holm = 0.733`), P95 ratio `1.2229` (`p_Holm = 0.043`); `confirmation_pos` (`n = 2,500`) Geo ratio `1.0119 [0.993, 1.031]` (`p_Holm = 0.232`), P95 ratio `1.2440 [1.123, 1.348]` (`p = 0.0001`). **Not supported.**
- **H2 (`E11` vs `E3` beyond `train_max`):** `confirmation_pos` (`n = 317`) Geo ratio **`0.1360 [0.125, 0.148]`** (`p_Holm = 0.0007`, `d_z = -2.617`); `E12b` vs `E2` ratio `0.1133` (`100%` win rate); `E12b` vs `E4` ratio `0.6688` (`p_Holm = 0.0007`). **Strongly confirmed.**
- **H3 (`E8` vs `E3` on empty 1k & zero cardinality):** `confirmation_pos` `empty_1k_bitmap` (`n = 662`) Geo ratio **`0.7064 [0.652, 0.765]`** (`p_Holm = 0.0007`); `confirmation_zero` (`n = 250`) shifted Geo ratio **`0.1912 [0.149, 0.243]`** (`p_Holm = 0.0007`). **Strongly confirmed** (while PostgreSQL retains a `2.73×` shifted Geo advantage over `E12b` on `actual == 0`).
- **H4 (`E12b` vs `E12` overall):** `independent_test` (`n = 1,000`) Geo ratio `0.9498` (`1 / 1.0528`, `p_Holm = 0.0022`); `confirmation_pos` (`n = 2,500`) Geo ratio **`0.9709 [0.956, 0.986]`** (`p_Holm = 0.0015`), P95 ratio **`0.8159 [0.738, 0.901]`** (`p = 0.0002`). **Confirmed.**
- **H5 (`E12` vs `E12b` on 3–4 join P95):** On `independent_test` (`n = 200` per bin), differences were non-significant (`p = 0.633` / `0.393`); on `confirmation_pos`, 3-join P95 alone (`37.46` vs `30.45`, `p = 0.272`) remains statistically inconclusive, while 4-join P95 (`201.88` vs `130.96`, `p = 0.0003`) and pooled 3+4-join P95 (`n = 1,000`, ratio **`1.2281 [1.054, 1.408]`**, `p_Holm = 0.0015`) statistically favor `E12b`. **Contradicted.**
- **H6 (`E12c` vs `E12b` overall):** `confirmation_pos` (`n = 2,500`) Geo ratio **`1.0848 [1.066, 1.103]`** (`p_Holm = 0.0007`), P95 ratio `1.5018`. **Contradicted.**

---

## 6. Corrected Runtime & Accuracy Trade-Offs (Branch 10 Direct Measurements)

Warm single-query CPU timings (`n = 200` queries, uniform warmup across all model families, module-level imports, direct measurement of `E10b` and per-query `E5` routing):

| Tier | Representative Model | `conf_pos` Geo / P95 | Warm CPU (Excl. Parse, Median / P95) | Warm CPU (End-to-End Median) | Extra RAM |
|---|---|---:|---:|---:|---:|
| Native Planner | **E0** PostgreSQL 16.8 | `9.61` / `1,491.9` | `0.3185 ms` / `1.1472 ms` *(plan)* | `0.5461 ms` *(EXPLAIN wall)* | `0.00 MB` |
| Ultra-Fast Analytic | **E4** Stat Pairwise | `6.15` / `315.7` | **`0.0605 ms`** / `0.0791 ms` | `1.2445 ms` | `0.22 MB` |
| Low-RAM Residual | **E10b** MSCN-M + Residual | `3.73` / `63.8` | `0.6336 ms` / `0.7103 ms` | `1.8145 ms` | `4.82 MB` |
| **Recommended Research Model** | **`E12b` Comb-MSCN** | **`3.29` / `49.7`** | **`0.7111 ms`** / `0.9613 ms` | **`1.9172 ms`** | `26.36 MB` |
| Attention Combined | **E12** Comb-Attn | `3.39` / `61.0` | `1.0300 ms` / `1.2498 ms` | `2.1990 ms` | `26.31 MB` |
| All-5 Combined | **E12c** Comb-All-5 | `3.57` / `74.7` | `1.5032 ms` / `1.7539 ms` | `2.6735 ms` | `26.32 MB` |

---

## 7. Main Positive & Negative Findings

### Supported Positive Findings
1. **Leakage and selection-bias auditing materially changes benchmark results (Branch 01):** Semantic canonicalization caught `181/500` `scale` overlaps, `10/70` `job-light` overlaps, and `7/150` legacy unseen overlaps with `train[:90k]`. Removing estimator-dependent query filtering exposed ceiling underestimation on queries exceeding `train_max = 460.5M`.
2. **Domain inductive bias (pairwise fanout + log-space residual) improves OOD extrapolation (Branches 03, 07, 14):** Anchor-plus-residual learning (`log C_hat = log C_base + f_theta(X)`) reduces beyond-`train_max` Geo-Mean Q-error by `7.35×–8.83×` (`p_Holm = 0.0007`) and significantly outperforms both pure statistical fanout (`E4`) and heuristic routing (`E5`).
3. **Nested adaptive sampling (`1k ⊂ 10k ⊂ 100k`) complements residual learning on rare/empty queries (Branches 05, 08, 14):** Reduces empty-1k positive Geo-Mean by `27%–34%` and zero-cardinality shifted Geo-Mean by `4.2×–5.2×` (`71×–201×` shifted P95 reduction, `p_Holm = 0.0007`) at `0.0706 ms` median CPU sampling overhead.
4. **Parameter-matched DeepSets (`MSCN-matched`) outperforms Transformer self-attention (`AttentionMSCN`) under identical domain features (Branches 08, 10, 14):** `E12b` significantly beats `E12` overall (`p_Holm = 0.0015`) and on pooled 3+4-join and 4-join P95 (`p_Holm = 0.0015` / `p = 0.0003`; 3-join P95 alone is inconclusive, `p = 0.272`), trains ~`3×` faster, and runs `31%` faster on CPU.

### Confirmed Negative / Refuted Findings
1. **Unbounded linear heads alone do not fix `>460.5M` extrapolation (Branch 02):** `E3b_attn_unbounded` emitted `0` predictions above `460.5M` without an analytical base estimator.
2. **Query-count structural features and learnable relational attention biases hurt OOD generalization (Branches 04, 06, 08, 14):** Combining all five enhancements (`E12c`) yields higher Q-error than simpler 3-pillar models on every evaluated slice (`p_Holm = 0.0007`).
3. **Attention weights on JOB-light #59 are observational diagnostics only (Branch 10):** After correcting the Branch `09` SQL predicate error (`t.production_year > 2010` instead of `2000 < year < 2005`; `13` tokens instead of `14`; true `mk` fanout `×64.69` instead of `×109.55`; cross-table correlation `1.151×` instead of `1.648×`), `T:mc` alone receives `47.99% ± 6.59%` 3-seed mean mass (vs `1/13 = 7.69%` single-token uniform baseline) and `T:mc + P:mc.company_id=22956` combined receive `69.35%` 3-seed mean mass (vs `2/13 = 15.38%` two-token uniform baseline), **but attention weights alone are not causal proof of prediction failure**.
4. **Attention does NOT hold a 3–4 join P95 advantage over MSCN (Branch 14 — H5 Contradicted):** The earlier small-sample point win on `independent_test` (`n=200/join`) was not reproduced on `confirmation_pos` (`n=1,000` pooled 3+4 joins favors `E12b`, `p_Holm = 0.0015`; 4-join favors `E12b`, `p = 0.0003`; 3-join alone is statistically inconclusive, `p = 0.272`).

---

## 8. Recommended Final Research Architecture

- **Recommended Research Architecture — `E12b_comb_mscn` (`comb-mscn-res-adapt`):**
  - `CombinedConfig(model="mscn", base_experiment="mscn-matched", use_pairwise_fanout=True, use_residual_learning=True, residual_loss="huber", stat_context_mode="full", use_adaptive_sampling=True, adaptive_threshold=0, adaptive_max_tier=100_000, use_structural_features=False, use_relational_attention=False)`.
  - **Justification:** Statistically verified best overall and 3–4 join accuracy across both `independent_test` and fresh `confirmation_pos` (`Geo 3.29 ± 0.05`, `P95 49.74 ± 2.92`, `4-join P95 130.96`, `>460.5M P95 85.18`), lowest seed variance, fastest neural training (`43.7 s`), and lowest CPU inference latency among combined models (`0.711 ms` excluding SQL parsing).
- **Low-Memory Research Alternative (<5 MB RAM) — `E10b_mscn_matched_residual`:**
  - Omits the 22.8 MB nested 100k sample store while retaining `confirmation_pos` `Geo 3.73`, `P95 63.75` (`0.634 ms` CPU excluding parsing), at the cost of high zero-cardinality overestimation (`Z-geo 17.92`).
- **Explicit Non-Claim:** Neither `E12b` nor `E10b` is claimed to be production-ready or to accelerate live PostgreSQL query execution; evaluating plan quality and end-to-end execution latency inside a live query optimizer remains future work.

---

## 9. Remaining Limitations & Future Work

1. **Higher-order (3–5 way) join degree skew:** Pairwise join statistics still underestimate extreme 5-way unfiltered IMDb joins, leaving a ~`19–22×` median residual error floor on queries `>460.5M`.
2. **Zero-cardinality precision vs. database catalogs:** PostgreSQL 16's exact column MCVs/histograms (`Z-geo 1.47`, `Z-p95 14.0`) remain significantly sharper than `E12b` (`Z-geo 4.00`, `Z-p95 176.9`) on `actual == 0`.
3. **Static star-join scope:** All experiments use read-only IMDb star joins rooted at `title`; cyclic/chain multi-key schemas and dynamic `INSERT`/`UPDATE`/`DELETE` workloads remain untested.
4. **No live optimizer integration:** End-to-end PostgreSQL query plan selection and execution latency under learned cardinality injection were not benchmarked.
