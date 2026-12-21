# Validation and scope of defense-minimal-v3

**Learning Cardinality Correction Factors with Self-Attention for SQL Queries**

The final model is **Attention-Based Cardinality Correction MSCN**. Its repository ID remains `attn-simple-residual` so every number can be traced to the archived experiment. The [README](README.md) contains the research argument, equations, model table and runnable examples.

## What the evidence supports

| Evidence | Observed result | Limit |
|---|---|---|
| Real query data and fixed samples | All 105,845 seed-42 queries matched the reference bitmaps, log estimates and raw features. All 105,570 available packed queries matched the original reader. | Uses the published samples and labels. No database was queried. |
| CPU reference comparison | All 39,540 paired neural outputs agreed exactly with identical initialized weights and inputs. Gradient tensors agreed on one 80-query minibatch per configuration and sample path. | Architecture and arithmetic checks with untrained weights. |
| Archived results | 83,550 direct run records checked. All 168 retained Branch 16 summary rows reproduced to the precision of the archive. | Historical model predictions were read from saved records. |
| Live statistical inference | All 5,845 evaluation rows agreed with the archived base estimates to the saved precision. The live report reproduced the verified overlap exclusions. | No neural checkpoint is needed for this part. |
| Trained neural inference | **Unavailable.** Historical model weights were absent from the supplied artifacts. | No retraining, no new test-set run, no claim of recovering the trained weights. |

## How to use the two packages

The ZIP is self-contained for data, source, documentation and saved results. Extract it, open `Cardinality-Correction-MSCN-v3` and run `python -m evaluation.report`. Dependencies for the model and tests are installed with `uv sync --locked`. The ZIP does not contain a virtual environment or Git history.

The bundle includes the V2 commit (`88e38dd`) and the V3 revision in a single local branch based on [main at aed0275](https://github.com/ArEl3wam/Learned-cardinality-attention/commit/aed02751a3921896b7386901b7253e602c89f773). Use an existing clone that contains that commit. Put `defense-minimal-v3.bundle` in the clone's root or replace the path below. The worktree command opens the new branch in a sibling directory, leaving your current branch and worktree in place.

```sh
git bundle verify ./defense-minimal-v3.bundle
git fetch ./defense-minimal-v3.bundle defense-minimal-v3:defense-minimal-v3
git worktree add ../defense-minimal-v3 defense-minimal-v3
cd ../defense-minimal-v3
python -m evaluation.report
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
```

If verification reports a missing prerequisite in a shallow checkout, fetch the original history containing `aed02751a3921896b7386901b7253e602c89f773` first or use the ZIP. The bundle is incremental. Only `defense-minimal-v3` is imported. The V2 branch and any other local branches are left alone. No GitHub push is involved.

## Physical changes

The source counts below include blank lines and comments. They exclude tests, dependencies, data and documentation. Earlier versions were counted under `lca/`. For V3, run `wc -l common/*.py models/*.py training/*.py inference/*.py evaluation/*.py`.

| Revision | Python source lines | Scope |
|---|---:|---|
| Original main | 1,040 | Original training and analysis code |
| First compact version | 542 | Earlier hybrid research direction |
| V2 | 635 | Shared neural class and a combined command |
| **V3** | **963** | Typed models and separate training, inference, evaluation and reporting commands |

V3 has 13 substantive modules. The three model files and the factory use 111 lines total. The other areas cover shared inputs and settings (290), training and loss functions (176), prediction (161), and evaluation, metrics and reporting (225). Most additional code handles named data structures, explicit types, saving and restoring weights and preprocessing, separate command interfaces and persistent evaluation outputs.

**Retained.** The scoped comparison contains original MSCN, parameter-matched MSCN, direct AttentionMSCN, two unbounded direct models, the proposed correction model and the deterministic statistical baseline. The architecture hierarchy is `MSCN` → `AttentionMSCN` → `CardinalityCorrectionMSCN`. A single factory picks the class, with no redundant output layers. Both the ablation and the learned correction use `StatisticalEstimator.estimate`.

**Removed in V3.** Both bounded LogMSE controls have been removed from the configuration map, command choices, packaged direct-results CSV and report. Dropping their six runs removes 33,420 per-query rows from V2. Both unbounded direct models retain their actual LogMSE objective. Since the bounded Q-error experiments differ in both objective and head, Chapter 4 measures whether those trained models happened to extrapolate. It gives no controlled estimate of the activation's individual effect.

**Outside the submission.** There is no adaptive sampling, pairwise fanout or pairwise residual model, hybrid switching, E12 family, alternate fallback, extra structural path or uncertainty head. Depth and attention-scope variants, learned pooling, unrelated loss and training-budget studies, relational attention, PostgreSQL services, general SQL parsing, plotting and hypothesis-test infrastructure remain in the historical project.

**Generated files.** A training run writes `model.pt` and `training_history.json` beneath `artifacts/`. Existing run folders are protected. The two `attn-stable` sample families have distinct paths even for the same training seed. Evaluation writes fresh timestamped directories beneath `results/runs/`. Archives remain read-only inputs under `results/archived/`. Test fixtures and evaluation outputs generated by validation are excluded from both packages.

## Source trail

| Source | Material used |
|---|---|
| [Original source and experiments](https://github.com/ArEl3wam/Learned-cardinality-attention/tree/aed02751a3921896b7386901b7253e602c89f773) | Original data, packed bitmaps, `experiments/experiments.toml`, model definitions, training, evaluation and 15 `results/<id>/seedN.json` records |
| [Branch 14](https://github.com/ArEl3wam/Learned-cardinality-attention/tree/0fe2d90b1feff75355da90acab1331c9638e419a) | Historical confirmation scope only. No confirmation scores were attributed to the final model. |
| [Branch 16 implementation](https://github.com/ArEl3wam/Learned-cardinality-attention/tree/119608103b97bdad0ece3282fb2ffbf2d7237918/lca/research) | `simple_residual.py`, `residual.py`, `branch16_simple_residual.py`, `runner.py`, `metrics.py` and `canonicalize.py` |
| [Branch 16 results](https://github.com/ArEl3wam/Learned-cardinality-attention/tree/119608103b97bdad0ece3282fb2ffbf2d7237918/docs/research/results/16-simple-residual-attention) | `predictions.csv.gz` for the base and correction, `summary.json` for metadata and normalization, `summary.csv` for independent comparison after recomputing metrics |
| [Archived comparator and workloads](https://github.com/ArEl3wam/Learned-cardinality-attention/tree/119608103b97bdad0ece3282fb2ffbf2d7237918/research_artifacts) | `E3_attn_stable` seed 1 predictions, canonical workloads and model metadata. The baseline originated in the controlled-baseline study. |

The local base was reconstructed from the exact GitHub tree and commit. All 120 tracked blob IDs, the tree ID and the original commit ID matched. The original and Branch 16 direct-model code, data encoder, loss module and training runner compared byte-for-byte equal. The latter branch extends the experiment definitions. The selected direct settings agree.

V2 was checked against these original implementations during the previous stabilization pass. V3 was checked directly against the frozen V2 implementation using the retained configurations. The result records were also compared separately to the original run files. The one-off cross-version checks require the reference sources and are distinct from the self-contained test suite.

## Data integrity and overlap

The first 90,000 training-file rows and last 10,000 validation rows had 90,000 and 10,000 unique canonical signatures respectively, with zero shared signatures. The vocabulary sizes and log bounds obtained using only the first 90,000 agree with those from all 100,000 rows. The count range is 1 to 460,456,073 and the upper natural log is 19.94772801931604. Training queries have at most two joins.

For the audit, the original SQL parser and canonicalizer normalized table and join order, aliases, equivalent integer predicates and redundant conditions. Each evaluation signature was checked against both training and validation. The recomputed hashes and overlap flags matched the archive. The original three workload CSVs had identical query tokens, ordering and labels to the parsed research workloads. The two development CSVs use the original parser's output. V3 keeps the verified IDs and overlap flags in `data/evaluation_data/query_index.csv.gz`, independently of the historical predictions. The first 16 hex characters of a SHA-256 digest of each input line, excluding its line ending, guard against accidentally scoring a reordered file. The canonicalization audit is preserved through these flags. The runtime report requires no SQL parser or database.

| Workload | Raw rows | Train overlaps | Validation overlaps | Used in report | Actual above maximum |
|---|---:|---:|---:|---:|---:|
| Synthetic | 5,000 | 0 | 0 | 5,000 | 0 |
| Scale | 500 | 181 | 0 | 319 | 47 |
| JOB-light | 70 | 10 | 0 | 60 | 5 |
| Development, positive | 250 | 0 | 0 | 250 | 36 |
| Development, zero | 25 | 0 | 0 | 25 | 0 |

For each table in the README the compared estimators share query IDs and actual counts. The numerical comparison between sample families is deliberately kept separate. The development workload has no detected training or validation overlap, but was used during project development. It cannot serve as fresh confirmation of a model selected using it.

### Two sample paths

- **Original runs.** The four packed bitmap files store a little-endian table count and 125 bytes per table. Every unpacked row was checked against the original reader for 100,000 training-file queries and 5,570 evaluation queries.
- **Research runs.** The fixed sample contains 1,000 rows per table sampled without replacement, with original row identity, values and null flags. For all 100,000 training-file queries and 5,845 workload queries, regenerated bitmaps matched the research implementation bit for bit. Every evaluation table hit count matched the archive. Scale 54 has 648 `cast_info` hits with the original packed data and 652 with seed 42. Mixing samples would silently change model inputs.
- **Identity check.** The seed-42 sample fingerprint is `21221a1d017099d2fe8b800c86f1449f61b860ebc31d3ce045af484fe423b668`. This is the research sample identifier. The SHA-256 digest of the bundled `samples.npz` file is `2eae74959b2ee277b055f5bb3cdec2989b9a8e652264b48a0e9adf76d10ee56c`. The loader verifies the file and checks research checkpoint fingerprints separately.

### Statistical features

For every seed-42 query, the reference log estimate, log join size, sum of log selectivities and empty count produced exactly the same raw context as the compact path. The training-only mean and population standard deviation matched the archived normalizer exactly in float32. The transformed training context matched the reference element by element. The values below are rounded for display.

| Feature | Mean | Population SD |
|---|---:|---:|
| Any empty | 0.18796666 | 0.39053512 |
| Fraction empty | 0.11787577 | 0.27692333 |
| Mean log selectivity | −2.07821345 | 1.98997641 |
| Log statistical count | 12.23898888 | 3.22430086 |
| Log unfiltered join | 16.14232826 | 1.34354305 |

The base is independent of the true count. The correction path only consumes these normalized features and the six query tensors. Validation labels are used for model selection. They do not enter normalization or inference.

## Model and arithmetic verification

**Direct and correction comparisons.** CPU checks used the same initialized parameters with strict state-dictionary loading, matching input tensors, evaluation mode and batches of 128. For each of five direct settings, all 5,570 original workload outputs agreed exactly. The fixed-sample direct comparator and correction model agreed on all 5,845 research queries each. This gives $5\times5{,}570 + 2\times5{,}845 = 39{,}540$ paired outputs. Decoded counts also matched. The checks covered one-hot vocabularies, numerical predicate features, valid placeholders, padding masks and parameter counts. All 100,000 training-file rows were encoded on each sample path in chunks and compared to V2. The live batched predictor matched decoded V2 predictions on all evaluation rows with the same initialized weights.

The initialization seed for this equivalence test was 73, unrelated to the archived training seeds. Direct and residual targets, loss values and learning rates for all 100 epochs were compared with the reference. A separate training-mode check reset the dropout generator identically and verified every gradient tensor on the first 80 training queries for each of seven model and sample combinations. No optimizer updates were made. Neither check tests convergence.

**Configuration audit.** The selected `mscn-unbounded` is the 256-wide `main` version. The two direct attention variants also use width 256. The 368-wide `mscn-matched` is a separate capacity control with Q-error loss. Historical `mscn-stable` is absent. The final model keeps the all-token pre-normalized attention layer, 5 → 32 → 32 context MLP, unbounded output, zero initialization of the final bias and Huber delta 1. The sample-based training path uses seeded permutations and the original path uses a seeded DataLoader.

**Fifteen bundled tests.** Run `uv run --locked python -m unittest discover -s tests -v`. Synthetic checks cover empty and full smoothing, null handling, conjunctions, train-only normalization, residual identity and doubling, clipping, Huber loss and Q-error conventions. Real-data checks cover Scale 54, both bitmap sources, placeholders and masks, label-free input, model sizes and output ranges, the development metrics and the sole direct out-of-range prediction. Additional checks cover schema recovery, canonical row ordering, checkpoint identity, overwrite protection, statistical evaluation of all five datasets and offline reporting. All 15 passed on Python 3.12, NumPy 2.5.5 and PyTorch 2.14.1 CPU.

**Checkpoint interface.** Temporary checkpoints with initialized weights exercised the direct and correction command paths, including a three-field custom query with no label. These files are excluded from delivery. The V3 checkpoint round trip used a frozen vocabulary, an identity normalizer and initialized model parameters. The prediction paths can be used without the training data. Training is explicit through `training.train --model ...`. Use `--describe` for inspection only. The original research checkpoint metadata records epoch 99 for seed-42 attention and epoch 95 for the correction, using zero-based epochs. The recorded correction validation geometric mean was 1.42308. Those are archive metadata.

## Metric reconstruction and precision

1. `results/archived/main.csv.gz` retains workload, query ID, model, seed, Q-error and predicted natural log count. There are 5 × 3 × 5,570 = 83,550 rows. Experiment identity, seed, shared configuration fields, 100 loss entries and the actual label sequence were checked in each source record. The per-query Q-errors are consistent with the rounded five-decimal log predictions, integer decoding and four-decimal Q precision. Recomputed raw median, P95, P99 and maximum differed from the archived aggregates by less than 0.000051. The report filters first, computes P95 separately per seed, then takes their arithmetic mean. The V3 post-filter archive preserves the original label alignment, Q-errors and logged predictions in all 45 model, seed and workload groups.
2. `results/archived/branch16.csv.gz` aligns the 11,690 base and correction rows with the 5,845 corresponding archived attention predictions. Each compact row retains query ID, workload, actual count, overlap, participating tables, hits, three predictions and the rounded predicted log correction. The export checks matched model, seed, labels, counts, base logs, empty flags and shifts. The archived research comparator files and workload metadata were checked against the supplied inventory digests.
3. The report recomputes the base from the hit counts and checks it against the archived base. It calculates positive Q or the separate zero score, rounds individual errors to four decimals, and uses inclusive linear interpolation for percentiles. Across **168** retained rows in the original summary, including raw and overlap-filtered modes where available, all counts matched and all five metrics agreed to absolute error below 0.000051. The checks include join counts, within and above maximum, empty and nonempty bitmaps, and zero results. The compact report prints the presentation subset.
4. The exported residual has six decimal places. For all 5,845 rows the saved integer prediction was inside the interval obtained by varying that residual by half a unit in the last displayed place before reconstruction. Exact scores use the saved integer. Full-precision live statistical scoring can differ in the final decimal from pre-rounded archived Q-errors.

### What remains unverified

The trained `.pt` files were unavailable. The packages do not contain model weights. The historical learned predictions, the full optimizer trajectories, GPU reproducibility, SQL execution and the end-to-end training outcome were therefore not independently regenerated. Archived runs also used different historical revisions and environments. In particular, `mscn` seed 1 records `-dirty` as its commit and lacks explicit `best_epoch`, `best_val`, `lr_schedule` and `save_ckpt` fields. Its saved metrics are retained. The current original MSCN configuration defines the training recipe, and exact provenance for that early run remains incomplete.

There is no fitted residual MSCN control with the same statistical inputs in the selected comparison. The evidence supports an exploratory improvement for the complete correction system on several tail metrics. It cannot establish an attention-only effect, a universal accuracy improvement or confirmation on an untouched workload.
