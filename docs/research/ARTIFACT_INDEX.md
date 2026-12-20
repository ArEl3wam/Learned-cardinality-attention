# Research Artifact Index (`research_artifacts/`)

Complete inventory of all compact, version-controlled research artifacts committed across branches `11-reproducibility`, `14-confirmation-benchmark`, and `15-final-stabilization` for independent offline verification from GitHub alone.

**Total tracked files:** `34` (plus `artifact_inventory.json`)  
**Total size:** `7,637,766` bytes (`7.284 MB`)  
**Base 1k sample fingerprint (`seed42`):** `21221a1d017099d2fe8b800c86f1449f61b860ebc31d3ce045af484fe423b668`  
**Nested 1k ⊂ 10k ⊂ 100k sample fingerprint (`seed42`):** `244e6fbf9245c38e7a2522e75b2631f82c40f48077decf0db600aa26f175a8d6`

---

## 1. Benchmark Workloads (`research_artifacts/workloads/`)

Each `.json.gz` file preserves per-query `query_id`, `raw_sql`, `canonical_sql`, `canonical_hash`, `actual`, `num_joins`, `num_tables`, `num_predicates`, `ground_truth_method`, `in_train_90k`, `in_val_10k`, `in_train_or_val`, `matching_samples`, `empty_bitmap_tables`, `any_empty_bitmap`, `adaptive_counts`, `adaptive_sizes`, and `exceeds_train_max`.

| Workload | Queries (Pos / Zero) | Clean | Empty 1k | `>460.5M` | Workload Fingerprint (SHA-256) | File Size (Bytes) | File SHA-256 |
|---|---:|---:|---:|---:|---|---:|---|
| `synthetic` | `5,000` (`5,000` / `0`) | `5,000` | `1,039` | `0` | `8d663893a70eac40...25cfd8b` | `281,480` | `d6e227647a0ad195...a5` |
| `scale` | `500` (`500` / `0`) | `319` | `62` | `47` | `da2f2536c3ea034d...adfa6ae3` | `31,062` | `631d45f32e7ae6f7...6a` |
| `job-light` | `70` (`70` / `0`) | `60` | `12` | `5` | `9a01a1a5b3c7fbf0...f03abd7` | `4,326` | `a0ea60f59e552733...86` |
| `legacy_unseen` | `162` (`150` / `12`) | `155` | `41` | `0` | `69ee4f2dbb0ff0a8...1d1c415d` | `10,893` | `fb2029bb27da3b55...fb` |
| `independent_dev` *(frozen)* | `250` (`250` / `0`) | `250` | `68` | `36` | `928990cb81c4cdd1...0978ad0e` | `16,525` | `af81a55e0fcca693...53` |
| `independent_dev_zero` *(frozen)* | `25` (`0` / `25`) | `25` | `24` | `0` | `cc28f2f5bb97c19e...cb23db2f` | `2,562` | `148870da63132361...57` |
| `independent_test` *(frozen)* | `1,000` (`1,000` / `0`) | `1,000` | `243` | `135` | `d759a46951a942fc...f0600756` | `62,862` | `a029492514853420...03` |
| `independent_test_zero` *(frozen)* | `50` (`0` / `50`) | `50` | `50` | `0` | `24629deb4c17656f...b91965c8` | `4,110` | `ef5027ff73065004...ae3` |

---

## 2. Raw Model Predictions (`research_artifacts/predictions/`)

Columns: `workload,query_id,model_id,train_seed,sample_seed,actual,predicted` (`57` model-seed series per query = `3` deterministic estimators + `18` neural/hybrid estimators × `3` seeds).

| File | Rows | Bytes | SHA-256 | Provenance |
|---|---:|---:|---|---|
| [predictions/synthetic.csv.gz](../../research_artifacts/predictions/synthetic.csv.gz) | `285,000` | `2,984,938` | `6baee95546a9ddeb...962` | Frozen checkpoints (0 mismatches vs Br. 09) |
| [predictions/scale.csv.gz](../../research_artifacts/predictions/scale.csv.gz) | `28,500` | `282,041` | `b72bcac7d275524b...ff3` | Frozen checkpoints (0 mismatches vs Br. 09) |
| [predictions/job-light.csv.gz](../../research_artifacts/predictions/job-light.csv.gz) | `3,990` | `38,201` | `ab04cc23ee3250ff...336` | Frozen checkpoints (0 mismatches vs Br. 09) |
| [predictions/legacy_unseen.csv.gz](../../research_artifacts/predictions/legacy_unseen.csv.gz) | `9,234` | `87,682` | `86101148bd14ed39...938` | Evaluated on Br. 11 from identical frozen checkpoints |
| [predictions/legacy_unseen_branch01_baselines.csv.gz](../../research_artifacts/predictions/legacy_unseen_branch01_baselines.csv.gz) | `486` | `5,297` | `d518a09c1751af4f...97e` | Original Branch 01 `postgres`/`mscn_s1`/`attn_s1` |
| [predictions/independent_dev.csv.gz](../../research_artifacts/predictions/independent_dev.csv.gz) | `14,250` | `135,450` | `c64cdf493f7ed8b7...1ae` | Frozen checkpoints (0 mismatches vs Br. 09) |
| [predictions/independent_dev_zero.csv.gz](../../research_artifacts/predictions/independent_dev_zero.csv.gz) | `1,425` | `6,057` | `447bd5d396b6e786...427` | Frozen checkpoints (0 mismatches vs Br. 09) |
| [predictions/independent_test.csv.gz](../../research_artifacts/predictions/independent_test.csv.gz) | `57,000` | `646,216` | `7a7bad5319ea66a5...5f0` | Frozen checkpoints (0 mismatches vs Br. 09) |
| [predictions/independent_test_zero.csv.gz](../../research_artifacts/predictions/independent_test_zero.csv.gz) | `2,850` | `11,858` | `59cc37d6e24ac780...f60` | Frozen checkpoints (0 mismatches vs Br. 09) |

---

## 3. Experiment Metadata & Verification Evidence

| File | Bytes | SHA-256 | Purpose |
|---|---:|---|---|
| [metadata/models_metadata.json](../../research_artifacts/metadata/models_metadata.json) | `66,969` | `af1e3c14983c936b...e1e` | All 21 model configs, parameter counts, best epochs, training times, all 51 unique `.pt` SHA-256 fingerprints (+ 3 `E5` references to `E3`), source Git commits |
| [metadata/workloads_metadata.json](../../research_artifacts/metadata/workloads_metadata.json) | `8,051` | `6bd524e253088dad...8e2` | Workload fingerprints, overlap counts, sample fingerprints, Branch 09 cross-check |
| [metadata/environment_metadata.json](../../research_artifacts/metadata/environment_metadata.json) | `4,004` | `6a84cbc0915e0b16...0c1` | Python/dependency versions, PG 16.8 settings & table stats, hardware specs, branch commits |
| [metadata/published_summaries.json.gz](../../research_artifacts/metadata/published_summaries.json.gz) | `879,386` | `7cb83d083661dc7d...c35` | Canonical aggregate/stratified tables + paired statistical comparisons verified offline |
| [evidence/test_execution_summary.json](../../research_artifacts/evidence/test_execution_summary.json) | `229` | `5412ec69b472913c...a9a` | Structured pytest summary (`107 passed, 0 failed, 0 skipped`) |
| [evidence/test_execution.log](../../research_artifacts/evidence/test_execution.log) | `13,564` | `06f028f0e72baccb...9f4` | Complete verbose pytest execution log (`107 passed`) |
| [evidence/verification_report.json](../../research_artifacts/evidence/verification_report.json) | `2,359` | `6094438b47b1bf74...18d` | Machine-readable output of `scripts/verify_research_results.py --all` (`PASSED`, `95,514` checks) |
| [evidence/verification_summary.md](../../research_artifacts/evidence/verification_summary.md) | `1,697` | `bdbe8ea2c5f92028...4d1` | Human-readable offline verification summary |
| [artifact_inventory.json](../../research_artifacts/artifact_inventory.json) | — | *(self-manifest)* | Full machine-readable inventory with exact full 64-char SHA-256 checksums for every file above and below |

---

## 4. Branch 14 Fresh Confirmation Benchmark Artifacts (`research_artifacts/confirmation/`)

| File | Bytes | SHA-256 | Purpose |
|---|---:|---|---|
| [confirmation/protocol.json](../../research_artifacts/confirmation/protocol.json) | `48,204` | `ffad4a12147d27e1...3a3` | Pre-registered frozen protocol (21 estimators, 51 `.pt` checksums, H1–H6; commit `786c31e`) |
| [confirmation/confirmation_pos.json.gz](../../research_artifacts/confirmation/confirmation_pos.json.gz) | `172,510` | `09909828fa0234fc...55a` | `2,500` fresh positive queries (`500`/join `0..4`, seed `202614`, FP `144a6c91...952b8fcd`) |
| [confirmation/confirmation_pos_rejections.json.gz](../../research_artifacts/confirmation/confirmation_pos_rejections.json.gz) | `46,238` | `dc4ad4f5b3e10b5e...e84` | Complete log of `2,284` rejected positive candidates (`1,319` overlap, `945` zero, `20` single-table `cast_info` `800 ms` timeouts) |
| [confirmation/confirmation_pos_predictions.csv.gz](../../research_artifacts/confirmation/confirmation_pos_predictions.csv.gz) | `1,599,639` | `d081fa1324a5b434...4fb` | `142,500` full-precision predictions (`2,500 × 57` model-seed series) |
| [confirmation/confirmation_zero.json.gz](../../research_artifacts/confirmation/confirmation_zero.json.gz) | `18,224` | `c496f4595d526964...878` | `250` fresh zero-cardinality queries (`50`/join `0..4`, seed `202714`, FP `adacac63...ab4754c156`) |
| [confirmation/confirmation_zero_rejections.json.gz](../../research_artifacts/confirmation/confirmation_zero_rejections.json.gz) | `1,507` | `dd6a32cbcf600795...dae` | Complete log of `100` rejected zero candidates (`83` dup/overlap, `17` positive) |
| [confirmation/confirmation_zero_predictions.csv.gz](../../research_artifacts/confirmation/confirmation_zero_predictions.csv.gz) | `61,376` | `e162bf45f73a358e...2d5` | `14,250` full-precision predictions (`250 × 57` model-seed series) |
| [confirmation/confirmation_metadata.json](../../research_artifacts/confirmation/confirmation_metadata.json) | `7,857` | `037e45f9d752685c...7c3` | Execution metadata, checkpoint verification, rejection summary, workload fingerprints |
| [confirmation/confirmation_published_summaries.json.gz](../../research_artifacts/confirmation/confirmation_published_summaries.json.gz) | `94,392` | `dc95d02267a431c9...8e8` | Published confirmation tables + H1–H6 primary/secondary paired results verified offline |
