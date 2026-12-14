# Data and test workloads

All queries run against **IMDb** (the database of the Join Order Benchmark, Leis et al., VLDB 2015) and use the same 6 tables: `title`, `cast_info`, `movie_info`, `movie_info_idx`, `movie_companies`, `movie_keyword`. Every join goes through `title`. Each query comes with its **true cardinality**, so no database is needed.

| Set | File | Queries | Joins | Where it comes from | What it tests |
|---|---|---|---|---|---|
| Training | `data/train.csv` | 100,000: first 90% train, last 10% **validation** (val stays fixed to the last 10k for `q25k`/`q50k`) | 0 to 2 | MSCN's random query generator | (what the model learns from) |
| **synthetic** | `workloads/synthetic.*` | 5,000 | 0 to 2 | same generator as training | unseen queries from the training distribution (the easy case) |
| **scale** | `workloads/scale.*` | 500: 115 / 115 / 107 / 88 / 75 for 0 to 4 joins | 0 to 4 | same generator, more joins allowed | **generalizing to more joins than in training**: our main test |
| **JOB-light** | `workloads/job-light.*` | 70: 3 / 32 / 23 / 12 for 1 to 4 joins | 1 to 4 | hand-written, from the Join Order Benchmark | realistic queries; small, so noisy across seeds |

**Important structural note (sigmoid ceiling on 3–4 join queries).** The training set's maximum true cardinality is **460,456,073** (0–2 joins). Because MSCN's final `sigmoid` clamps predictions to `[min_val, max_val]` of training, any `sigmoid`-headed model faces an unavoidable lower bound on queries whose true cardinality exceeds the training maximum:
- `synthetic`: **0 / 5,000** queries exceed train max (max 433.6M).
- `scale`: **47 / 500** queries (9.4%, all 3–4 joins) exceed train max, up to **464.2B** (**1,008×** train max).
- `JOB-light`: **5 / 70** queries (7.1%, all 3–4 joins) exceed train max, up to **9.54B** (**20.7×** train max).

Keep `sigmoid` by default for direct comparability with MSCN, note this ceiling in error analysis, and compare against `attn-unbounded` (`output_act = "none"`, `loss = "logmse"`) in Phase S1.

Each workload has a `.csv` (tables # joins # predicates # true cardinality), a `.bitmaps` file (for each table in the query, which of 1,000 sampled rows pass its predicates) and a `.sql` file with the readable SQL.

**Metric.** q-error = max(estimate / true, true / estimate); 1 is perfect. We report median, 90th, 95th, 99th percentile, max and mean. The tail (95th and up) is what matters for query plans and where differences show.

**Reference numbers** (Kipf et al. 2019, checked against the arXiv PDF):

| | Median | 90th | 95th | 99th | Max | Mean |
|---|---|---|---|---|---|---|
| synthetic, MSCN (Table 2) | 1.18 | 3.32 | 6.84 | 30.51 | 1,322 | 2.89 |
| synthetic, PostgreSQL (Table 2) | 1.69 | 9.57 | 23.9 | 465 | 373,901 | 154 |
| JOB-light, MSCN (Table 4) | 3.82 | 78.4 | 362 | 927 | 1,110 | 57.9 |
| JOB-light, PostgreSQL (Table 4) | 7.93 | 164 | 1,104 | 2,912 | 3,477 | 174 |
| scale, 4 joins, 95th only (text) | | | MSCN 2,397, PostgreSQL 4,077 | | | |

**Pilot runs before this repository** (4-core CPU, 95th percentile q-error):

| | seeds | synthetic | scale | scale, 4 joins | JOB-light |
|---|---|---|---|---|---|
| MSCN, original training | 3 | 7.9 ± 0.2 | 140 ± 17 | 750 ± 57 | 54 ± 28 |
| MSCN, stable training | 3 | 7.4 ± 0.3 | 202 ± 107 | 972 ± 332 | 199 ± 131 |
| Attention, stable training | 1 | 8.4 | 100 | 494 | 98 |
