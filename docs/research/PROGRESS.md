# Research Project Progress Log

Tracks branch completion, verified Git ancestry, commit hashes, automated tests, and frozen artifact fingerprints across all completed research phases (branches `12` and `13` are reserved for future research).

| Branch | Parent | Commit | Status | Tests | Summary Artifact | Documentation |
|---|---|---|---|---:|---|---|
| `01-benchmark-corrections` | `lca_db_integration` | `cb70e51` | Completed | 52 passed | `docs/research/results/01-benchmark-corrections/` | [`01-benchmark-corrections.md`](01-benchmark-corrections.md) |
| `02-controlled-baselines` | `01-benchmark-corrections` | `c2199de` | Completed | 55 passed | `docs/research/results/02-controlled-baselines/` | [`02-controlled-baselines.md`](02-controlled-baselines.md) |
| `03-statistical-fanout` | `02-controlled-baselines` | `38c1057` | Completed | 60 passed | `docs/research/results/03-statistical-fanout/` | [`03-statistical-fanout.md`](03-statistical-fanout.md) |
| `04-structural-features` | `02-controlled-baselines` | `989f5f5` | Completed | 58 passed | `docs/research/results/04-structural-features/` | [`04-structural-features.md`](04-structural-features.md) |
| `05-adaptive-sampling` | `02-controlled-baselines` | `d09e07c` | Completed | 59 passed | `docs/research/results/05-adaptive-sampling/` | [`05-adaptive-sampling.md`](05-adaptive-sampling.md) |
| `06-relational-attention` | `02-controlled-baselines` | `338c812` | Completed | 58 passed | `docs/research/results/06-relational-attention/` | [`06-relational-attention.md`](06-relational-attention.md) |
| `07-residual-learning` | `03-statistical-fanout` | `88baf02` | Completed | 63 passed | `docs/research/results/07-residual-learning/` | [`07-residual-learning.md`](07-residual-learning.md) |
| `08-combined-model` | `07-residual-learning` | `20c4e98` | Completed *(Q59 note superseded by Br. 10)* | 78 passed | `docs/research/results/08-combined-model/` | [`08-combined-model.md`](08-combined-model.md) |
| `09-final-evaluation` | `08-combined-model` | `1e795bf` | Completed *(superseded by Br. 10/11/14)* | 81 passed | `docs/research/results/09-final-evaluation/` | [`09-final-evaluation.md`](09-final-evaluation.md) |
| `10-evaluation-corrections` | `09-final-evaluation` | `ef57f78` | Completed | 96 passed | `docs/research/results/10-evaluation-corrections/` | [`10-evaluation-corrections.md`](10-evaluation-corrections.md) |
| `11-reproducibility` | `10-evaluation-corrections` | `5dedf41` | Completed *(fresh-clone verified)* | 102 passed | `research_artifacts/`, `scripts/verify_research_results.py` | [`11-reproducibility.md`](11-reproducibility.md), [`REPRODUCE.md`](REPRODUCE.md), [`ARTIFACT_INDEX.md`](ARTIFACT_INDEX.md) |
| `14-confirmation-benchmark` | `11-reproducibility` | Pre-reg `786c31e` / `0fe2d90` | Completed *(pre-registered & fresh-clone verified)* | **107 passed** | `research_artifacts/confirmation/`, `docs/research/results/14-confirmation-benchmark/` | [`14-confirmation-protocol.md`](14-confirmation-protocol.md), [`14-confirmation-benchmark.md`](14-confirmation-benchmark.md), [`INDEPENDENT_REVIEW.md`](INDEPENDENT_REVIEW.md), [`RESEARCH_SUMMARY.md`](RESEARCH_SUMMARY.md) |
| `15-final-stabilization` | `14-confirmation-benchmark` | `HEAD` | Completed *(documentation-only stabilization; zero code/artifact edits)* | **107 passed** | Identical frozen `research_artifacts/` (`34` files, `7.284 MB`) | [`README.md`](../../README.md), [`INDEPENDENT_REVIEW.md`](INDEPENDENT_REVIEW.md), [`RESEARCH_SUMMARY.md`](RESEARCH_SUMMARY.md), [`REPRODUCE.md`](REPRODUCE.md) |

*(Branches `12` and `13` are reserved for future research.)*

## Frozen Artifact Fingerprints (SHA-256)

- **Materialized 1,000-row samples (`seed42`):** `21221a1d017099d2fe8b800c86f1449f61b860ebc31d3ce045af484fe423b668`
- **Nested adaptive samples (`seed42`, `1k ⊂ 10k ⊂ 100k`):** `244e6fbf9245c38e7a2522e75b2631f82c40f48077decf0db600aa26f175a8d6`
- **`synthetic` (`5,000` pos):** `8d663893a70eac40b18cbbf7c52a16552bb8990cc133c09457593eb9425cfd8b`
- **`scale` (`500` pos; `319` clean):** `da2f2536c3ea034d9219a03d6e10a70f6f8961775c4cf01e7f910658adfa6ae3`
- **`job-light` (`70` pos; `60` clean):** `9a01a1a5b3c7fbf0d822577a5804eb8a1a1d6f895c372f92c87e6cb7af03abd7`
- **`legacy_unseen` (`162` total: `150` pos, `12` zero; `155` clean):** `69ee4f2dbb0ff0a8f10d406b4011907f4f429be7a4e4cf59c03eb4b81d1c415d`
- **`independent_dev` (`250` pos, seed `202601`, `170` direct / `80` grouped, frozen):** `928990cb81c4cdd195fa0927aea243184c28405c8f9a3f413341fc1c0978ad0e`
- **`independent_dev_zero` (`25` zero, seed `202701`, `25` direct, frozen):** `cc28f2f5bb97c19ead547f29f337c493f68c1b792cdb68bf05511f11cb23db2f`
- **`independent_test` (`1,000` pos, seed `202602`, `679` direct / `321` grouped, frozen):** `d759a46951a942fce37fa2694d1156a599cc331cefe61fb726e4d565f0600756`
- **`independent_test_zero` (`50` zero, seed `202702`, `50` direct, frozen):** `24629deb4c17656ff8ac45ecbec87f9464ae718f0876c5ed29dc9dc6b91965c8`
- **Branch 14 pre-registered protocol (`protocol.json`, commit `786c31e`):** `ffad4a12147d27e12a0fb00cd268407362750a0fa1b2d0fc976052d56af193a3`
- **`confirmation_pos` (`2,500` fresh pos, `500`/join `0..4`, seed `202614`, `1,721` direct / `779` grouped):** `144a6c91104565fcc49488d8d1cf6218696cb323db1b93b3d2d0936a952b8fcd`
- **`confirmation_zero` (`250` fresh zero, `50`/join `0..4`, seed `202714`, `250` direct):** `adacac6382b1499774aafd01486769b5b1c4e92d1271c606007019ab4754c156`
