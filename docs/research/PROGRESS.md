# Research Project Progress Log

Tracks branch completion, verified Git ancestry, tests, and artifacts across all 9 research phases so work can be resumed cleanly across sessions.

| Branch | Parent | Status | Tests | Summary Artifact | Doc |
|---|---|---|---:|---|---|
| `01-benchmark-corrections` | `lca_db_integration` | Completed | 52 passed | `docs/research/results/01-benchmark-corrections/` | `docs/research/01-benchmark-corrections.md` |
| `02-controlled-baselines` | `01-benchmark-corrections` | Completed | 55 passed | `docs/research/results/02-controlled-baselines/` | `docs/research/02-controlled-baselines.md` |
| `03-statistical-fanout` | `02-controlled-baselines` | Completed | 60 passed | `docs/research/results/03-statistical-fanout/` | `docs/research/03-statistical-fanout.md` |
| `04-structural-features` | `02-controlled-baselines` | Completed | 58 passed | `docs/research/results/04-structural-features/` | `docs/research/04-structural-features.md` |
| `05-adaptive-sampling` | `02-controlled-baselines` | Completed | 59 passed | `docs/research/results/05-adaptive-sampling/` | `docs/research/05-adaptive-sampling.md` |
| `06-relational-attention` | `02-controlled-baselines` | Completed | 58 passed | `docs/research/results/06-relational-attention/` | `docs/research/06-relational-attention.md` |
| `07-residual-learning` | `03-statistical-fanout` | Completed | 63 passed | `docs/research/results/07-residual-learning/` | `docs/research/07-residual-learning.md` |
| `08-combined-model` | `07-residual-learning` | Completed | 78 passed | `docs/research/results/08-combined-model/` | `docs/research/08-combined-model.md` |
| `09-final-evaluation` | `08-combined-model` | Completed | 81 passed | `docs/research/results/09-final-evaluation/` | `docs/research/09-final-evaluation.md`, `docs/research/RESEARCH_SUMMARY.md` |

## Frozen Artifact Fingerprints

- **Materialized 1,000-row samples (`seed42`):** `21221a1d017099d2fe8b800c86f1449f61b860ebc31d3ce045af484fe423b668`
- **Nested adaptive samples (`seed42`, 1k ⊂ 10k ⊂ 100k):** `244e6fbf9245c38e...` (full SHA-256 in `docs/research/manifests/adaptive_samples_manifest.json`)
- **`independent_dev` (250 pos):** `928990cb81c4cdd195fa0927aea243184c28405c8f9a3f413341fc1c0978ad0e`
- **`independent_dev_zero` (25 zero):** `cc28f2f5bb97c19ead547f29f337c493f68c1b792cdb68bf05511f11cb23db2f`
- **`independent_test` (1,000 pos, frozen):** `d759a46951a942fce37fa2694d1156a599cc331cefe61fb726e4d565f0600756`
- **`independent_test_zero` (50 zero, frozen):** `24629deb4c17656ff8ac45ecbec87f9464ae718f0876c5ed29dc9dc6b91965c8`
