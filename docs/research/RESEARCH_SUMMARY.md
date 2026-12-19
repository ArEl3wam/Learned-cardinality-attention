# Research Summary — Enhanced Learned Cardinality Estimation

**Repository:** `Learned-cardinality-attention`  
**Base Branch:** `lca_db_integration`  
**Database:** IMDb (PostgreSQL 16.8, 62,121,470 rows, 6 participating tables, 20 B-tree indexes)  
**Training / Validation Split:** `data/train.csv` — 90,000 training queries (0–2 joins, max cardinality `460,456,073`) / 10,000 validation queries; deterministic `seed42` materialized samples (`1,000` base rows; nested `1k ⊂ 10k ⊂ 100k` for adaptive sampling).

> **Research Question:** Can incorporating database-specific statistical information, explicit query structure, adaptive nested sampling, relational self-attention, and learned log-space residual corrections improve the accuracy, robustness, and 3–4 join out-of-distribution (OOD) generalization of attention-based cardinality estimation trained only on 0–2 joins?

**Short Answer:** **Yes — dramatically, but selectively.** Combining **pairwise join fanout statistics**, **log-space residual estimation**, and **nested 1k–100k adaptive sampling** reduces `independent_test` ($n = 1{,}000$, 0–4 joins) P95 Q-error by **16.4×–19.6×** over PostgreSQL 16 (`1,022.7 → 62.4 / 52.2`) and **5.5×–6.6×** over `AttentionMSCN-stable` (`343.4 → 62.4 / 52.2`), cuts beyond-`train_max` (`>460.5M`) P95 error by **31.7×–41.3×**, and lowers zero-cardinality shifted P95 by **58×–89×** relative to non-adaptive residual learning — at **0.71–0.99 ms** median warm CPU latency (excluding SQL parsing). Equally important, controlled ablations **refuted** three widely assumed ideas: (1) combining all five enhancements simultaneously (`comb-all-5`) degrades OOD accuracy relative to the 3-pillar architecture ($p < 0.0001$); (2) learnable relational attention biases and raw query-count structural features hurt 3–4 join extrapolation; and (3) once the right domain inductive biases are supplied, **parameter-matched `MSCN` (`E12b`) significantly outperforms `AttentionMSCN` (`E12`)** (`Geo 3.33` vs. `3.51`, $p < 0.0001$; `P95 52.2` vs. `62.4`), trains **3× faster**, runs **28% faster on CPU**, and avoids empty-bitmap attention hijacking.

---

## 1. Branch Hierarchy

Every research phase was implemented, verified, evaluated, documented, and pushed on its exact required Git branch:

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
    B04 -. "merged cleanly" .-> B08
    B05 -. "merged cleanly" .-> B08
    B06 -. "merged cleanly" .-> B08
    B08 --> B09["09-final-evaluation (HEAD)"]
```

| Branch | Parent | Key Contribution | Automated Tests | Documentation |
|---|---|---|---:|---|
| `01-benchmark-corrections` | `lca_db_integration` | Semantic SQL canonicalization, leakage audit, unbiased star-count workloads, frozen dev/test manifests, JSONL logging, `--allow-destructive` DB guard | 52 passed | [01-benchmark-corrections.md](01-benchmark-corrections.md) |
| `02-controlled-baselines` | `01-benchmark-corrections` | 3-seed baselines (8 neural configs + PG 16), parameter-matched `MSCN-matched`, 2×2 loss $\times$ ceiling disentanglement | 55 passed | [02-controlled-baselines.md](02-controlled-baselines.md) |
| `03-statistical-fanout` | `02-controlled-baselines` | Training-only pairwise & independence fanout estimators + Variant C hybrid; exact reproduction of all 8 exploratory targets (`0.00` discrepancy) | 60 passed | [03-statistical-fanout.md](03-statistical-fanout.md) |
| `04-structural-features` | `02-controlled-baselines` | 4 toggleable query/table/predicate structural feature groups; token-level vs. OOD query-count ablation | 58 passed | [04-structural-features.md](04-structural-features.md) |
| `05-adaptive-sampling` | `02-controlled-baselines` | Reproducible nested `1k ⊂ 10k ⊂ 100k` samples (`seed42`), $\tau$/tier trade-off, 8 compact adaptive table features | 59 passed | [05-adaptive-sampling.md](05-adaptive-sampling.md) |
| `06-relational-attention` | `02-controlled-baselines` | 11-relation directed SQL query-graph attention biases and hard connectivity masking; permutation/padding invariance | 58 passed | [06-relational-attention.md](06-relational-attention.md) |
| `07-residual-learning` | `03-statistical-fanout` | Unrestricted log-space residual estimation over pairwise fanout $C_{\text{base}}$; Huber/LogMSE/Q-error ablations | 63 passed | [07-residual-learning.md](07-residual-learning.md) |
| `08-combined-model` | `07-residual-learning` | Unified independently configurable architecture (`CombinedConfig`), adaptive-to-fanout coupling, dev selection, leave-one-out ablations | 78 passed | [08-combined-model.md](08-combined-model.md) |
| `09-final-evaluation` | `08-combined-model` | Unsealed 3-seed evaluation of E0–E12 + 8 controls on `independent_test` & `independent_test_zero`, JOB-light #59 & worst-20 failure analysis, full runtime benchmarks | 81 passed | [09-final-evaluation.md](09-final-evaluation.md) |

---

## 2. Experiment Matrix

All 21 evaluated estimators share identical training queries (`train[:90k]`), validation queries (`train[90k:]`), `seed42` base samples, training seeds (`1, 2, 3`), and frozen evaluation workloads:

| ID | Estimator | Backbone | Structural | Pairwise Fanout | Residual Head | Adaptive (1k–100k) | Relational Attn | Params | Train Time (GPU) | Extra RAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | `postgres` | PG 16 Planner | — | — | — | — | — | 0 | — | 0.00 MB |
| **E1** | `mscn-stable` | MSCN (256) | No | No | No | No | No | 657,665 | 41.8 s | 2.73 MB |
| **E2** | `mscn-matched` | MSCN (matched) | No | No | No | No | No | 1,192,689 | 42.6 s | 4.77 MB |
| **E3** | `attn-stable` | AttentionMSCN | No | No | No | No | No | 1,185,537 | 132.6 s | 4.74 MB |
| **E3b** | `attn-unbounded` | AttentionMSCN (LogMSE/lin) | No | No | No | No | No | 1,185,537 | 142.8 s | 4.74 MB |
| **E4** | `stat_pairwise` | Analytic | No | Yes | No | No | No | 0 | 0.0 s | 0.22 MB |
| **E4b** | `stat_indep` | Analytic (indep) | No | No | No | No | No | 0 | 0.0 s | 0.22 MB |
| **E5** | `stat_hybrid` | E4 ($\ge 3$j, non-empty) + E3 | No | Yes | No | No | No | 1,185,537 | 132.6 s | 4.74 MB |
| **E6** | `mscn-struct` | MSCN | All 4 | No | No | No | No | 680,961 | 47.5 s | 2.81 MB |
| **E6b** | `mscn-matched-struct` | MSCN-matched | All 4 | No | No | No | No | 1,224,049 | 46.4 s | 4.89 MB |
| **E7** | `attn-struct` | AttentionMSCN | All 4 | No | No | No | No | 1,208,833 | 132.9 s | 4.83 MB |
| **E8** | `attn-adaptive` | AttentionMSCN | No | No | No | Yes | No | 1,187,585 | 128.7 s | 26.27 MB |
| **E8b** | `mscn-adaptive` | MSCN | No | No | No | Yes | No | 659,713 | 40.3 s | 24.26 MB |
| **E9** | `attn-relbias` | AttentionMSCN | No | No | No | No | Bias (11 rels) | 1,185,581 | 322.4 s | 4.74 MB |
| **E9b** | `attn-relmask` | AttentionMSCN | No | No | No | No | Hard Mask | 1,185,537 | 113.2 s | 4.74 MB |
| **E10** | `mscn-residual` | MSCN | No | Yes | Yes | No | No | 667,105 | 41.9 s | 2.76 MB |
| **E10b** | `mscn-matched-residual` | MSCN-matched | No | Yes | Yes | No | No | 1,205,713 | 42.6 s | 4.82 MB |
| **E11** | `attn-residual` | AttentionMSCN | No | Yes | Yes | No | No | 1,194,977 | 130.0 s | 4.78 MB |
| **E12** | `comb-res-adapt` | **AttentionMSCN** | No | **Yes** | **Yes** | **Yes** | No | **1,197,025** | 130.6 s | 26.31 MB |
| **E12b** | `comb-mscn-res-adapt` | **MSCN-matched** | No | **Yes** | **Yes** | **Yes** | No | **1,208,657** | **43.7 s** | 26.36 MB |
| **E12c** | `comb-all-5` | AttentionMSCN | Token | Yes | Yes | Yes | Bias | 1,199,117 | 324.9 s | 26.32 MB |

---

## 3. Architecture Diagrams

### 3.1 Unified Configurable Combined Pipeline (`lca/research/combined.py`)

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

## 4. Comparative Results

### 4.1 Headline Unsealed Benchmark (`independent_test`, $n = 1{,}000$, 0–4 Joins, 3 Seeds)

| Model | Median | Geo-Mean (±std) | P95 (±std) | P99 | 3-Join P95 | 4-Join P95 | Empty-1k P95 | >460.5M P95 | `ind_test_zero` Shifted P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** PostgreSQL 16 | 3.88 | 8.69±0.00 | 1,022.7±0.0 | 9,841.4 | 772.3 | 7,641.9 | 7,679.0 | 2,644.2 | **3.65** |
| **E1** MSCN-stable | 2.49 | 5.50±0.04 | 302.8±6.1 | 3,194.6 | 77.9 | 3,195.8 | 105.0 | 4,347.9 | 2,045.4 |
| **E2** MSCN-matched | 2.46 | 5.29±0.11 | 280.8±21.0 | 2,829.2 | 71.6 | 2,841.5 | 101.2 | 4,173.5 | 2,348.4 |
| **E3** Attn-stable | 2.41 | 5.32±0.07 | 343.4±32.3 | 2,733.0 | 73.3 | 2,743.9 | 197.9 | 3,227.9 | 2,992.3 |
| **E4** Stat Pairwise | 3.13 | 5.74±0.00 | 207.0±0.0 | 1,878.4 | 109.2 | 408.1 | 1,240.4 | 271.1 | 18,122.2 |
| **E5** Stat Hybrid | 2.15 | 3.87±0.03 | 86.0±1.7 | 489.0 | 37.5 | 393.7 | 197.9 | 271.1 | 2,992.3 |
| **E7** Attn + struct | 2.28 | 5.25±0.11 | 312.9±22.6 | 2,528.4 | — | — | — | — | — |
| **E8** Attn + adaptive | 2.08 | 4.91±0.04 | 303.1±24.4 | 2,832.9 | 61.9 | 2,839.9 | 160.0 | 3,572.1 | 46.2 |
| **E9** RelAttn (bias) | 2.46 | 5.53±0.05 | 379.4±4.9 | 3,244.2 | — | — | — | — | — |
| **E10** MSCN + res | 2.33 | 3.71±0.08 | 63.1±3.4 | 298.6 | — | — | — | — | 3,124.8 |
| **E11** Attn + res | 2.28 | 3.75±0.09 | 69.4±4.5 | 339.1 | 49.3 | 204.6 | 163.7 | 107.3 | 3,248.2 |
| **E12c** Comb-All-5 | 2.07 | 3.65±0.12 | 73.3±13.4 | 332.4 | 35.2 | 291.3 | 129.9 | 121.0 | 118.9 |
| **E12** Comb-Attn | 2.00 | 3.51±0.06 | 62.4±3.5 | 316.0 | **30.3** | **184.4** | 137.1 | 101.8 | 56.0 |
| **E12b** **Comb-MSCN** | **1.97** | **3.33±0.03** | **52.2±3.7** | **272.3** | 32.4 | 215.4 | **100.7** | **78.1** | **36.5** |

### 4.2 Consistency Across All Five Positive Workloads (Leakage-Filtered Geo-Mean / P95)

| Estimator | `synthetic` (5,000) | `scale` Clean (319) | `job-light` Clean (60) | `ind_dev` (250) | `ind_test` (1,000) |
|---|---:|---:|---:|---:|---:|
| **E0** PostgreSQL 16 | 2.96 / 31.02 | 12.49 / 919.22 | 14.69 / 1,039.9 | 8.42 / 994.77 | 8.69 / 1,022.7 |
| **E2** MSCN-matched | 1.51 / 7.44 | 5.51 / 248.36 | 6.07 / 258.8 | 5.63 / 462.51 | 5.29 / 280.8 |
| **E3** Attn-stable | 1.45 / 6.95 | 5.30 / 289.54 | 5.50 / 286.9 | 5.42 / 435.89 | 5.32 / 343.4 |
| **E5** Stat Hybrid | 1.45 / 6.95 | 3.61 / 62.84 | **3.30 / 70.2** | 3.84 / 68.93 | 3.87 / 86.0 |
| **E11** Attn + residual | 1.39 / 6.27 | 3.64 / 47.46 | 4.80 / 106.6 | 3.75 / 59.05 | 3.75 / 69.4 |
| **E12** Comb-Attn | **1.30** / 4.14 | 3.49 / 46.57 | 4.39 / 83.8 | 3.32 / 55.61 | 3.51 / 62.4 |
| **E12b** **Comb-MSCN** | **1.30 / 4.00** | **3.41 / 45.89** | 4.32 / 73.9 | **3.29 / 48.51** | **3.33 / 52.2** |

---

## 5. Statistical Significance and Uncertainty

Across `independent_test` ($n = 1{,}000$, paired bootstrap $B = 2{,}000$, 3-seed per-query geometric means):
- **`E12b` vs. `E0` PostgreSQL:** 73.5% win rate; Geo ratio **`0.384`** (`[0.347, 0.425]`, $p < 0.0001$); P95 ratio **`0.050`** (`[0.036, 0.080]`, $p < 0.0001$).
- **`E12b` vs. `E3` AttentionMSCN-stable:** 74.1% win rate; Geo ratio **`0.626`** (`[0.586, 0.668]`, $p < 0.0001$); P95 ratio **`0.141`** (`[0.111, 0.218]`, $p < 0.0001$).
- **`E12b` vs. `E5` Stat Hybrid:** 66.0% win rate; Geo ratio **`0.861`** (`[0.812, 0.910]`, $p < 0.0001$); P95 ratio **`0.587`** (`[0.469, 0.802]`, $p = 0.003$).
- **`E12b` vs. `E11` Attn+Residual:** 56.2% win rate; Geo ratio **`0.888`** (`[0.854, 0.922]`, $p < 0.0001$); P95 ratio **`0.768`** (`[0.629, 0.968]`, $p = 0.028$).
- **`E12` vs. `E12c` (All-5):** 57.0% win rate; Geo ratio **`0.963`** (`[0.947, 0.980]`, $p < 0.0001$).
- **`E12b` vs. `E12` (MSCN-matched vs. AttentionMSCN under identical combined features):** 55.8% win rate; Geo ratio **`0.950`** (`1 / 1.053`, 95% CI `[0.928, 0.972]`, $p < 0.0001$).
- **Low seed-to-seed variance:** `E12b` exhibits `±0.03` geo-mean std across seeds (the lowest of all neural models!), versus `±0.11` for `E2` and `±0.12` for `E12c`.

---

## 6. Summary of Ablation Studies

| Branch | Ablation Variable | Key Empirical Outcome |
|---|---|---|
| **Br. 02** | 2×2 Loss (`qerror` vs `logmse`) $\times$ Head (`sigmoid` vs `linear`) | `logmse` drove the majority of `attn-unbounded`'s gain over `attn-stable`; removing `sigmoid` *alone* did **not** yield a single prediction above `460.5M` (0/135 queries beyond `train_max`) |
| **Br. 04** | Structural feature groups (`query_counts`, `query_sel`, `table_struct`, `pred_struct`) | Raw OOD `query_counts` shifted `+2.4σ / +3.6σ` on 3–4 joins and hurt OOD P95 (`484.9 → 541.5`), whereas in-distribution token features (`table_struct + pred_struct`) improved standalone `AttentionMSCN` OOD P95 (`484.9 → 284.0`) |
| **Br. 05** | Adaptive threshold $\tau \in \{0, 2, 5\}$ & max tier (`10k` vs `100k`) | $\tau = 0, \text{max\_tier} = 100\text{k}$ resolved 82.6% of empty 1k tables on `independent_dev` and 12/12 on `job-light` at only $+0.037\text{ ms}$ median CPU latency |
| **Br. 06** | Relational attention (`none` vs `bias` vs `hard_mask`) | Learnable biases hurt OOD (`independent_test` P95 `343.4 → 379.4`) due to denser `JOINS_SHARE_TABLE` edges on 4 joins; hard masking prevented attention hijacking on JOB-light #59 (`4,740 → 671`) |
| **Br. 07** | Residual loss (`logmse`, `huber`, `qerror`) $\times$ context (`reliability` vs `full`) | Huber ($\delta = 1.0$) + `full` stat context achieved the best balance of OOD extrapolation and robustness (`scale` clean P95 `47.5`), enabling multi-billion-row predictions |
| **Br. 08** | Leave-one-component-out from `comb-all-5` on `independent_dev` | Removing **Pairwise Fanout**: P95 **3.9× worse** (`69 → 267`); removing **Residual Head**: `>460.5M` P95 **9.0× worse** (`149 → 1,350`); removing **Adaptive Sampling**: empty-1k P95 **2.1× worse** (`32.5 → 67.3`); removing **Structural + Relational**: P95 **improved** (`69 → 52`) |

---

## 7. Accuracy vs. Latency Trade-Offs

| Tier | Representative Model | `ind_test` Geo / P95 | Warm CPU (Excl. Parse) | Warm CPU (End-to-End) | Batched $B=256$ CUDA | Extra RAM |
|---|---|---:|---:|---:|---:|---:|
| Native Planner | **E0** PostgreSQL 16 | 8.69 / 1,022.7 | 0.28 ms *(plan)* | **0.51 ms** *(wall)* | — | 0.00 MB |
| Ultra-Fast Analytic | **E4** Stat Pairwise | 5.74 / 207.0 | **0.064 ms** | 1.325 ms | — | 0.22 MB |
| Low-RAM Residual | **E10b** MSCN-M + Residual | 3.67 / 61.0 | 0.585 ms *(E10)* | 1.883 ms | ~0.004 ms/q | **4.82 MB** |
| **Pareto Optimal** | **E12b Comb-MSCN** | **3.33 / 52.2** | **0.711 ms** | **1.981 ms** | **0.0050 ms/q** | 26.36 MB |
| Best Attention | **E12 Comb-Attn** | 3.51 / 62.4 | 0.987 ms | 2.279 ms | 0.0073 ms/q | 26.31 MB |
| Dominated (All-5) | **E12c Comb-All-5** | 3.65 / 73.3 | 1.482 ms | 2.780 ms | — | 26.32 MB |

- Python SQLGlot parsing (`1.262 ms` median) accounts for >55% of total wall time; in an embedded planner with an existing AST, `E12b` adds just **`0.711 ms`** median (`0.962 ms` P95) — less than `0.4%` of PostgreSQL's median `200.4 ms` actual SQL execution time (on 40/50 completed stratified test queries; 10/50 timed out at 10 s).

---

## 8. Main Findings

1. **Original benchmark methodology masked severe leakage and selection bias:** Semantic canonicalization revealed **181/500** `scale` queries, **10/70** `job-light` queries, and **7/150** legacy unseen queries overlapped with `train[:90k]`. Filtering leakage increased baseline `scale` P95 from `193.7 → 289.5`, and removing the estimator-dependent `pg_est > 150M` filter exposed catastrophic ceiling failure on the 13.5% of unbiased 0–4 join queries exceeding `train_max = 460.5M`.
2. **Domain inductive bias dominates model complexity for OOD join extrapolation:** Log-space residual learning over analytical pairwise join fanout ($\log \hat{C} = \log C_{\text{base}} + f_\theta(X)$) unlocked genuine multi-billion-row extrapolation (`max_pred > 10B`) where every direct neural predictor (including unbounded linear heads) emitted **0 predictions** above `460.5M`.
3. **Adaptive nested sampling is the missing counterpart to residual learning:** Without adaptive sampling, residual models suffered catastrophic zero-cardinality errors (`ind_test_zero` shifted P95 `3,248.2`) and empty-1k tail errors. Coupling nested 1k $\subset$ 10k $\subset$ 100k counts directly into $C_{\text{base}}^{\text{adapt}}$ and the table encoder resolved 82.6% of empty-1k tables and cut zero-cardinality shifted P95 by **58×–89×** at `+0.037 ms` median sampling cost.
4. **Attention hijacking explains JOB-light Query #59:** Live PostgreSQL decomposition and attention weight extraction proved that in `AttentionMSCN`, the single empty-1k `movie_companies` table token + `mc.company_id=22956` predicate token absorbed **77.87%** of all self-attention probability mass across 14 tokens (`54.62%` on `T:mc` alone), overwriting the $\times 109.6$ unfiltered `movie_keyword` fanout multiplier.
5. **Parameter-matched DeepSets (`MSCN-matched`) outperforms Transformer self-attention (`AttentionMSCN`) once the problem is properly formulated:** `E12b` (`comb-mscn-res-adapt`) outperformed `E12` (`comb-res-adapt`) on `independent_test` (`Geo 3.33` vs. `3.51`, $p < 0.0001$; `P95 52.2` vs. `62.4`), `scale` clean (`45.9` vs. `46.6`), `job-light` clean (`73.9` vs. `83.8`), and `independent_dev` (`48.5` vs. `55.6`), while training 3× faster and running 28% faster on CPU.

---

## 9. Failed and Negative Hypotheses (Honesty Log)

1. **Unbounded linear head alone fixes `>460.5M` extrapolation (Branch 02 — Refuted):** Removing the sigmoid ceiling (`attn-unbounded`, `mscn-matched-unbounded`) produced **0 / 135** predictions above `460.5M` because standard neural encoders cannot extrapolate multiplicative join growth beyond their training label range without an analytical base estimator.
2. **Explicit query-level structural counts help OOD generalization (Branch 04 — Refuted):** Raw `num_joins` / `num_tables` features shifted `+2.4σ` to `+3.6σ` on 3–4 joins and degraded OOD P95; adding structural features on top of `comb-res-adapt` degraded `independent_dev` P95 from `52.0 → 73.9 / 84.1`.
3. **Learnable relational self-attention biases improve 3–4 join OOD generalization (Branch 06 — Refuted):** `attn-relbias` slightly degraded `independent_test` (`Geo 5.32 → 5.53`, `P95 343.4 → 379.4`) because `JOINS_SHARE_TABLE` positive biases fired 3× more densely on 4-join queries than on 2-join training queries.
4. **Combining all five enhancements yields the best model (Branch 08 — Refuted):** `comb-all-5` was significantly outperformed by the parsimonious 3-pillar models on `independent_dev` ($p = 0.004$), `job-light` ($p = 0.002$), and `independent_test` ($p < 0.0001$) while adding 2.5× training overhead and +50% CPU inference latency.
5. **Transformer self-attention is strictly superior to MSCN at matched parameter budget (Branches 02, 07, 08, 09 — Refuted):** After matching parameters (`~1.19M`), `MSCN-matched` matched `AttentionMSCN` at the baseline level (`p = 0.729` geo; better P95 `280.8` vs. `343.4`), slightly edged it out with residual learning (`E10b` vs. `E11`), and significantly beat it in the final combined architecture (`E12b` vs. `E12`, $p < 0.0001$).

---

## 10. Recommended Final Architecture

- **Primary Production & Research Recommendation — `E12b` (`comb-mscn-res-adapt`):**
  - **Configuration:** `CombinedConfig(model="mscn", base_experiment="mscn-matched", use_pairwise_fanout=True, use_residual_learning=True, residual_loss="huber", stat_context_mode="full", use_adaptive_sampling=True, adaptive_threshold=0, adaptive_max_tier=100_000, use_structural_features=False, use_relational_attention=False)`.
  - **Why:** Best overall accuracy on unsealed `independent_test` (`Med 1.97`, `Geo 3.33 ± 0.03`, `P95 52.2 ± 3.7`, `P99 272.3`), lowest `>460.5M` P95 (`78.1`), lowest zero-cardinality shifted P95 among all learned models (`36.5`), fastest neural training (`43.7 s`), lowest warm CPU inference latency among combined models (`0.711 ms` excluding parsing), and immune to cross-token empty-bitmap attention hijacking.
- **Best Attention-Based Architecture — `E12` (`comb-res-adapt`):**
  - Identical 3-pillar configuration on the `AttentionMSCN` backbone (`Med 2.00`, `Geo 3.51 ± 0.06`, `P95 62.4 ± 3.5`, best standalone 3-join `30.3` and 4-join `184.4` P95, `0.987 ms` CPU excluding parsing) when attention interpretability or token interaction is required.
- **Ultra-Low-Memory Alternative (<5 MB RAM) — `E10b` (`mscn-matched-residual`):**
  - Drops the 22.8 MB nested 100k sample store while retaining `Geo 3.67`, `P95 61.0`, `P99 268.0` on positive queries (at the cost of higher zero-cardinality overestimation).

---

## 11. Remaining Limitations

1. **Higher-order (3–5 way) join degree skew:** Pairwise join statistics underestimate the unfiltered 5-way IMDb star join by up to $103.9\times$ (`6.49B` vs. `674.1B`), creating a systematic residual floor ($\sim 20\times$ median error on queries $> 460.5\text{M}$).
2. **Zero-cardinality precision vs. database catalogs:** Even with 100k nested sampling (`shifted P95 = 36.5`), PostgreSQL's exact column MCVs and histograms (`shifted P95 = 3.65`) remain substantially sharper on empty results.
3. **Static IMDb schema & read-only workload:** All experiments evaluated static IMDb star joins rooted at `title` without dynamic `INSERT`/`UPDATE`/`DELETE` drift or cyclic/chain multi-key join topologies.
4. **No live PostgreSQL query optimizer integration:** Plan quality and end-to-end SQL execution speedups under learned estimates were not measured.

---

## 12. Future Work

1. **Skew-aware higher-order fanout priors (sketch / HyperLogLog / degree histograms):** Replace or augment the pairwise geometric heuristic with lightweight per-table join-key degree histograms (e.g., top-$k$ heavy-hitter `movie_id` exact join counts + uniform tail) to eliminate the $103.9\times$ unfiltered 5-way skew gap analytically.
2. **PostgreSQL catalog / MCV fusion for zero-cardinality pruning:** Incorporate lightweight exact-domain / Bloom-filter or PostgreSQL `pg_stats` MCV features into `E12b` to combine learned multi-join accuracy with PostgreSQL's near-exact zero-cardinality detection.
3. **End-to-end PostgreSQL optimizer integration:** Inject `E12b` estimates into PostgreSQL via `pg_hint_plan` or a custom cardinality hook (compiled via ONNX Runtime / LibTorch C++ to eliminate Python SQLGlot parsing overhead) and benchmark actual end-to-end query execution latency on JOB, JOB-light, and `independent_test`.
4. **Generalization beyond star joins and under data updates:** Extend the pairwise-fanout + residual + adaptive framework to cyclic/chain join graphs (STATS-CEB, TPC-DS) and incremental reservoir updates for dynamic databases.
