# Data and Test Workloads

All queries run against **IMDb** (Join Order Benchmark, Leis et al., VLDB 2015) over 6 tables (`title`, `cast_info`, `movie_info`, `movie_info_idx`, `movie_companies`, `movie_keyword`), with true cardinalities and 1,000-row sample bitmaps per table.

| Set | File | Queries | Joins | Role |
|---|---|---:|---|---|
| Training | `data/train.*` | 100,000 (90k train / fixed last 10k val) | 0–2 | Training and model selection |
| **synthetic** | `workloads/synthetic.*` | 5,000 | 0–2 | In-distribution generalization |
| **scale** | `workloads/scale.*` | 500 (115/115/107/88/75 for 0–4 joins) | 0–4 | Primary OOD join-count generalization test |
| **JOB-light** | `workloads/job-light.*` | 70 (3/32/23/12 for 1–4 joins) | 1–4 | Realistic hand-written queries |

**Training maximum ceiling:** Maximum true cardinality in `data/train.csv` is **460,456,073** (`log = 19.95`), so `sigmoid`-headed models cannot predict above it:
- `synthetic`: 0 / 5,000 exceed train max
- `scale`: 47 / 500 (9.4%, all 3–4 joins) exceed train max (up to 464.2B = 1,008×)
- `JOB-light`: 5 / 70 (7.1%, all 3–4 joins) exceed train max (up to 9.54B = 20.7×)

**Metric:** `q-error = max(pred / true, true / pred)` (1.0 is perfect).

**Reference numbers (Kipf et al., CIDR 2019):**

| Workload / Model | Median | 90th | 95th | 99th | Max | Mean |
|---|---:|---:|---:|---:|---:|---:|
| synthetic — MSCN | 1.18 | 3.32 | 6.84 | 30.51 | 1,322 | 2.89 |
| synthetic — PostgreSQL | 1.69 | 9.57 | 23.9 | 465 | 373,901 | 154 |
| JOB-light — MSCN | 3.82 | 78.4 | 362 | 927 | 1,110 | 57.9 |
| JOB-light — PostgreSQL | 7.93 | 164 | 1,104 | 2,912 | 3,477 | 174 |
| scale (4 joins, 95th only) | — | — | MSCN 2,397 / PG 4,077 | — | — | — |
