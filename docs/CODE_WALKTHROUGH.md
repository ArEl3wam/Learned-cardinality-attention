# Code Walkthrough

This document explains the current code in the order an experiment runs: configuration, data, models, loss, training and evaluation, aggregation and figures, and finally the end-to-end PostgreSQL test. The last section lists the problems that matter for interpreting the results.

Links point to the exact lines in the repository.

## The pipeline at a glance

| Step | What happens | Where |
|---|---|---|
| 1 | Read the experiment definition and apply overrides | [config.py](../lca/config.py), [experiments.toml](../experiments/experiments.toml) |
| 2 | Read queries and bitmaps, build the vocabulary, encode, pad | [data.py](../lca/data.py) |
| 3 | Build the model | [models/](../lca/models) |
| 4 | Train with the chosen loss | [run.py](../lca/run.py), [losses.py](../lca/losses.py) |
| 5 | Evaluate on validation and the three workloads | [run.py](../lca/run.py), [evaluate.py](../lca/evaluate.py) |
| 6 | Aggregate seeds, draw figures | [summarize.py](../lca/summarize.py), [analyze.py](../lca/analyze.py) |
| 7 | Inject estimates into PostgreSQL and time the queries | [lca/endtoend/](../lca/endtoend) |

Typical commands:

```
uv run python -m lca.run --list
uv run python -m lca.run attn-stable --seeds 1 2 3
uv run python -m lca.summarize
uv run python -m lca.analyze
```

---

## 1. Configuration

### [config.py](../lca/config.py)

Holds shared constants and turns an experiment name into one flat dictionary of settings.

- Constants (lines 5-11): project paths, the three test workloads, 1,000 sample bits per table, and the keys that only describe an experiment (extends, phase, question, abstract) and are removed before training.
- [`_resolve`, line 19](../lca/config.py#L19): follows the `extends` chain from the named experiment up to its parent and merges the dictionaries, with the child winning. Abstract parents are shared bases that are never run themselves.
- [`_parse_value`, line 27](../lca/config.py#L27): converts a command line override such as `epochs=5` to a bool, int, float or string.
- [`load_experiment`, line 39](../lca/config.py#L39): result is defaults, then the resolved experiment, then command line overrides, with the description keys dropped. Training only ever sees real hyperparameters.
- [`list_experiments`, line 48](../lca/config.py#L48): prints every non-abstract experiment with its phase and question.

### [experiments.toml](../experiments/experiments.toml)

Every experiment is a small table that extends a base and changes a few keys.

- `[defaults]`: the paper-style recipe. 100 epochs, batch 1,024, learning rate 1e-3, no clipping, no warm-up, no shuffling, q-error loss.
- `stable`: the shared training recipe. Gradient clipping 1.0, 5 warm-up epochs, cosine decay to 1 percent, shuffled batches, and restoring the best validation checkpoint.
- `mscn-base` and `attn-base` extend `stable` and set the model. `attn-base` is one Pre-LN layer, 4 heads, dropout 0.1, mean pooling, and it saves a checkpoint.
- Each experiment then changes one thing: width (`hid`), depth (`layers`), attention scope or pooling, training size (`queries`), bitmaps (`no_bitmaps`), loss, output activation, or the number of MC-dropout samples.

---

## 2. Data

### [data.py](../lca/data.py)

Every function here runs once per process, in this order.

**Reading**

- [`_read_csv`, line 22](../lca/data.py#L22): each line has four fields separated by `#`: tables, joins, predicates, true cardinality. Predicates arrive as one flat list and are cut into triples of column, operator and value. A query with no joins or no predicates produces a list holding one empty string, and that empty item is encoded as a real element later.
- [`_read_bitmaps`, line 34](../lca/data.py#L34): the binary file stores, per query, a 4 byte table count followed by 125 bytes (1,000 bits) per table. The bits are unpacked to a 0 or 1 matrix with one row per table. With `no_bitmaps` it returns zeros of the same shape, which is how the bitmap ablation is done.

**Building the vocabulary**

- [`_onehot`, line 46](../lca/data.py#L46): maps each distinct item to a unit vector.
- [`_build_schema`, line 52](../lca/data.py#L52): builds the four vocabularies (tables, predicate columns, operators, joins) from the training file, reads the min and max of every column from `column_min_max_vals.csv`, and takes the min and max of the log cardinality over the training labels. It also fixes the feature sizes: table vector is the number of tables plus 1,000 bitmap bits, predicate vector is columns plus operators plus one value, join vector is the number of joins. The schema is built once from the training file and reused for every test workload, so all of them share one vocabulary.
- [`_norm_labels`, line 66](../lca/data.py#L66): the model target is the log cardinality scaled to the range 0 to 1 with the training minimum and maximum, clipped to that range. Q-errors are always computed after converting back, so this clipping never affects reported metrics.

**Encoding and padding**

- [`_encode`, line 71](../lca/data.py#L71): turns each query into three lists of vectors. A table is its one-hot concatenated with its bitmap. A predicate is the column one-hot, the operator one-hot and the value scaled by the column min and max. A join is its one-hot. An empty predicate becomes an all-zero vector.
- [`_pad`, line 90](../lca/data.py#L90): queries have different numbers of tables, predicates and joins, so each set is padded with zero rows to a common length and a mask of 1 for real elements and 0 for padding is kept next to it.
- [`_make_dataset`, line 100](../lca/data.py#L100): packs the three padded sets, three masks and the normalized label into one tensor dataset. The order is tables, predicates, joins, three masks, label. The models and the end-to-end code rely on this order.

**Public entry points**

- [`load_schema`, line 107](../lca/data.py#L107): builds only the schema. Used by figure code and by the end-to-end export.
- [`load_train_data`, line 111](../lca/data.py#L111): encodes the training file. Training uses the first 90 percent of the first `num_queries` queries. When `num_queries` is at least 10,000, validation is always the same last 10,000 queries of the file, so experiments with less training data are still judged on the same validation set. It returns the datasets and the raw cardinalities of train and validation.
- [`load_workload`, line 133](../lca/data.py#L133): encodes a test workload with the training schema and returns the dataset plus the raw tables, predicates, joins and labels for analysis.

---

## 3. Models

### [mscn.py](../lca/models/mscn.py): the baseline

- [`mlp`, line 6](../lca/models/mscn.py#L6): two linear layers with ReLU, then dropout. This is the per-element encoder.
- [`masked_mean`, line 10](../lca/models/mscn.py#L10): averages the real elements of a set and ignores padding.
- [`MSCN`, line 14](../lca/models/mscn.py#L14): one encoder per set, masked mean per set, concatenation of the three results, then a small head ending in one number ([forward, line 24](../lca/models/mscn.py#L24)). The output goes through a sigmoid unless `output_act` is `none`. With width 256 this has 657,665 parameters, and width 368 (`mscn-matched`) gives a size close to the attention model's 1.19 million.

### [attention.py](../lca/models/attention.py): the proposed model

- [`AttentionMSCN.__init__`, line 24](../lca/models/attention.py#L24): the same three per-element encoders and head as MSCN, plus a learned type embedding (table, predicate, join), a Transformer encoder built from `layers` Pre-LN layers with feed-forward width twice the hidden size, and optional learned pooling modules.
- [`_encode_tokens`, line 43](../lca/models/attention.py#L43): encodes the three sets and adds the type embedding to each. For `scope = "all"` it joins all tokens and their masks into one sequence. For `scope = "predicates"` only the predicate tokens go to the encoder.
- [`forward`, line 53](../lca/models/attention.py#L53): runs the encoder with the padding mask, splits the result back into tables, predicates and joins, pools each set, concatenates and applies the head. The pooling is `masked_mean` by default.
- [`AttentionPool`, line 8](../lca/models/attention.py#L8): the learned pooling variant (`pool = "attn"`). One learned query vector attends over the set and its output replaces the mean.
- [`extract_attention`, line 70](../lca/models/attention.py#L70): recomputes the self-attention weights layer by layer and returns them for the heatmap figure. It only supports the Pre-LN layout used here.

### [models/__init__.py](../lca/models/__init__.py)

[`build_model`, line 8](../lca/models/__init__.py#L8) picks the class by `cfg["model"]` and passes the whole config. Both constructors take `**_`, so settings that do not apply to a model are ignored.

---

## 4. Loss

### [losses.py](../lca/losses.py)

[`compute_loss`, line 5](../lca/losses.py#L5) works on predictions and targets in the normalized log space.

- `logmse`: squared difference of the normalized values.
- `qerror`: the difference is multiplied by the label range to get the log q-error, then exponentiated and averaged. This is the mean q-error of the paper. The exponent is capped at 30 so a single bad prediction cannot overflow.
- `tail`: the mean log q-error plus a weighted mean of the worst fraction, which pushes the model to reduce its largest errors.

---

## 5. Training and evaluation

### [run.py](../lca/run.py)

Reading order: `main`, then `run_one`, which calls `train_model`.

- [`main`, line 146](../lca/run.py#L146): parses the experiment name, seeds, overrides, `--as` (save under another name) and `--force`. Seeds whose result file already exists are skipped unless forced. It loads the training data and the three workloads once, then runs each pending seed.
- [`epoch_lr`, line 25](../lca/run.py#L25): learning rate for an epoch. Linear warm-up for the first epochs, then cosine decay to 1 percent of the base rate when the schedule is cosine.
- [`train_model`, line 41](../lca/run.py#L41): Adam. Each epoch sets the learning rate, loops over batches, computes the loss, clips gradients if configured and steps. When `best_val` is on, it scores the validation set after every epoch with the geometric mean q-error, keeps a copy of the weights from the best epoch, and restores them at the end.
- [`predict`, line 36](../lca/run.py#L36): batched forward pass. `dropout_on` keeps dropout active, which is how MC-dropout samples are drawn.
- [`run_one`, line 82](../lca/run.py#L82): the full life of one run. It seeds Python, NumPy and PyTorch, builds the model, trains, then evaluates the train set, the validation set and each workload. For each workload it stores the q-error summary, the summary per join count, and per-query arrays (q-error, predicted log cardinality, true cardinality, number of joins). If `mc_samples` is set it also draws that many stochastic passes. The result goes to `results/NAME/seedN.json`, and a checkpoint to `seedN.pt` when `save_ckpt` is on.

### [evaluate.py](../lca/evaluate.py)

- [`qerrors`, line 5](../lca/evaluate.py#L5): converts a normalized prediction back to a row count (denormalize, exponentiate, round, never below 1) and returns the symmetric ratio to the truth.
- [`geo_mean`, line 12](../lca/evaluate.py#L12): geometric mean, used for checkpoint selection.
- [`stats`, line 16](../lca/evaluate.py#L16): median, 90th, 95th, 99th percentile, max and mean.
- [`_spearman`, line 25](../lca/evaluate.py#L25): rank correlation computed from average ranks.
- [`mc_dropout_report`, line 32](../lca/evaluate.py#L32): given repeated predictions, the spread across passes is the uncertainty. It reports the q-error of the averaged prediction, the Spearman correlation between spread and log q-error, and the q-error when keeping only the most certain queries.

---

## 6. Aggregation and figures

### [summarize.py](../lca/summarize.py)

- [`load_results`, line 12](../lca/summarize.py#L12): reads every `results/*/seed*.json`, skipping helper folders and the `e2e-` folders (the end-to-end checkpoints are not experiments).
- [`mean_std`, line 23](../lca/summarize.py#L23): mean and sample standard deviation over seeds.
- [`main`, line 57](../lca/summarize.py#L57): writes `results/SUMMARY.md` and `summary.csv`. Tables per workload, tail error by join count, a head-to-head of each attention run against its MSCN counterpart, and the uncertainty table.

### [analyze.py](../lca/analyze.py)

Draws the six figures from the result files. Figures 1 to 4 are plain summaries of the JSON results: tail error by join count, learning curves, architecture and data ablations, and loss, output ceiling and MC-dropout. Figure 6 shows predictions against truth around the training ceiling and the worst JOB-light queries. Figure 5 is different: it loads `results/attn-stable/seed1.pt` and calls `extract_attention` to draw attention heatmaps and the average attention flow between token types.

---

## 7. End-to-end test in PostgreSQL

The question: does injecting our estimates into a real optimizer change runtime? Files run in this order. See [ENDTOEND.md](ENDTOEND.md) for results.

- [Dockerfile](../endtoend/pg/Dockerfile): PostgreSQL 16 with the `pg_hint_plan` extension.
- [colab_train.ipynb](../endtoend/colab_train.ipynb): trains the four seed-1 checkpoints on a GPU. The local GPU is not supported by the pinned PyTorch build.
- [pg.py](../lca/endtoend/pg.py): `psql` sends SQL to the container and returns the text output. Every other script uses it.
- [sanity_counts.py](../lca/endtoend/sanity_counts.py): runs the 70 JOB-light queries in PostgreSQL and compares the counts with our labels. It proves the loaded database is the one the labels came from.
- [subplans.py](../lca/endtoend/subplans.py): an optimizer needs the size of every intermediate join, so this enumerates all connected table subsets of each query. `parse_joins` ([line 26](../lca/endtoend/subplans.py#L26)) extracts the two aliases of every join, `is_connected` ([line 36](../lca/endtoend/subplans.py#L36)) checks that a subset forms one joined group, and `subplans` ([line 53](../lca/endtoend/subplans.py#L53)) builds for each subset the SQL, the kept joins and predicates, and the table positions used to pick bitmap rows. 70 queries give 694 sub-plans.
- [truecards.py](../lca/endtoend/truecards.py): counts every sub-plan in PostgreSQL. This is the oracle. It is resumable and records a null for a timeout.
- [predict.py](../lca/endtoend/predict.py): loads a checkpoint, encodes every sub-plan with the same functions as training, predicts, converts to row counts and saves them. It then scores the full queries against the labels and compares with the training run, which verifies the loading and encoding.
- [run_pg.py](../lca/endtoend/run_pg.py): `hints_for` ([line 22](../lca/endtoend/run_pg.py#L22)) builds one `Rows` hint per multi-table sub-plan, `run_once` ([line 37](../lca/endtoend/run_pg.py#L37)) runs a query under `EXPLAIN ANALYZE` with a timeout, and `main` loops over queries and systems, repeating each run and appending the result to a file.
- [report.py](../lca/endtoend/report.py): total time per system, faster and slower counts, plan changes (`plan_sig`, [line 21](../lca/endtoend/report.py#L21), compares join order and operators) and bootstrap intervals. Queries where any system timed out are excluded.

---

## 8. Problems that matter

These affect how far the results can be trusted or what they mean. Everything smaller was left out on purpose. For each problem: what is wrong, which fix is already applied (no retraining needed), what is left, and what to expect from the remaining fix. Expectations are judgments based on the existing results, not measurements, and each one says how sure it is.

### 1. The sigmoid output caps the 3 and 4 join results

The label is scaled to 0 to 1 with the training minimum and maximum and the head ends in a sigmoid ([mscn.py:31](../lca/models/mscn.py#L31), [attention.py:67](../lca/models/attention.py#L67)), so no model can predict more than the largest training cardinality, 460 million rows. In `scale`, 47 of 500 queries (9.4 percent) exceed it, and 5 of 70 JOB-light queries do. On the 453 scale queries inside the training range the core models have p95 between 15 and 19 ([ANALYSIS.md](ANALYSIS.md), section 6A). The whole `scale` tail comes from the capped queries, so the headline 3 and 4 join numbers partly measure the ceiling and not the architecture.

Removing the sigmoid does not fix it by itself. The unbounded variants still do not predict above the training maximum, and the effect is opposite for the two models (it helps attention, hurts MSCN), so the head choice alone changes who looks better. The deeper cause is that a mean over tokens cannot grow with the number of joins.

Applied (no retraining): [summarize.py](../lca/summarize.py) now writes a table with p95 inside and above the training range for every experiment, and the limitation is stated in [ANALYSIS.md](ANALYSIS.md) and the report.

Remaining fix: change the model so it can exceed the training range, for example add the join count as an input feature to the head, or use sum pooling or a learned scale per set instead of a mean, with an unbounded output.

Rerun: retrain the experiments you want to compare under it, at minimum `mscn-base`, `attn-base` and `mscn-matched` (3 experiments x 3 seeds, 5 to 10 minutes each on GPU). The other experiments are untouched unless you want them all under the new head.

### 2. Dropout is placed differently in the two models

In MSCN every per-element encoder ends with dropout ([mscn.py:7](../lca/models/mscn.py#L7)). In the attention model the encoders are built with no dropout ([attention.py:30](../lca/models/attention.py#L30)) and dropout lives inside the Transformer layer and the head. The rate is the same, but it does not act in the same places. This can bias the accuracy comparison in either direction, and it makes the MC-dropout comparison unequal: the two models are perturbed in different places, so the Spearman correlations compare architecture and noise placement together.

Applied (no retraining): the claims in [ANALYSIS.md](ANALYSIS.md), `experiments.toml` and the report now say same rate, different placement, and the MC-dropout comparison is described as indicative.

Remaining fix: pass `dropout` to the three attention encoders (`mlp(feats, hid, dropout)`), one line each in [attention.py:30-32](../lca/models/attention.py#L30).

Rerun: all 14 attention experiments x 3 seeds, then regenerate tables and figures. MSCN results stay valid. A smaller check is to rerun only `attn-stable` and `attn-mc`.

### 3. JOB-light is too small and too unstable to rank models

JOB-light has 70 queries, only 12 with four joins. The same experiment with the same seed, rerun on a different GPU for the end-to-end test, moved the JOB-light p95 by 31 to 59 percent:

| Model, seed 1 | p95 original run | p95 rerun |
|---|---:|---:|
| `mscn-stable` | 119.8 | 82.5 |
| `attn-stable` | 505.0 | 319.3 |
| `mscn-nobitmaps` | 103.1 | 60.7 |
| `attn-nobitmaps` | 388.7 | 159.8 |

GPU training is not bit-for-bit repeatable, and on 70 queries that is enough to change the tail percentiles a lot. Differences smaller than this between models on JOB-light should not be read as findings. The `scale` workload (500 queries) is far more reliable.

Applied (no retraining): the report and [ANALYSIS.md](ANALYSIS.md) describe JOB-light as a small, noisy sanity check, and the in-range table shows the JOB-light gap is not only the ceiling (`mscn-stable` 50 vs `attn-stable` 79 on queries inside the training range).

Remaining fix: run more seeds (5 to 10) for the few models you want to compare on JOB-light.

Rerun: only the added seeds. `summarize.py` picks the new files up.

### 4. The checkpoint is chosen on in-distribution data, the claims are about out-of-distribution

`best_val` picks the epoch with the best geometric mean q-error on a validation set of 0 to 2 join queries ([run.py:65](../lca/run.py#L65)). The claims concern 3 and 4 joins, and the 200-epoch experiment shows the two goals can disagree: attention at 200 epochs has the best in-distribution p95 (6.82) but a worse 4-join `scale` p95 (760 to 814) and JOB-light p95 (349 to 471) than at 100 epochs. So the selection rule is tuned to a different target than the one being reported.

Applied (no retraining): stated as a limitation in [ANALYSIS.md](ANALYSIS.md) and the report, together with the note that the stable recipe changes several things at once.

Remaining fix: build a small validation set with 3 and 4 join queries (labels computed in PostgreSQL, as in the end-to-end step) and select the checkpoint on it, or use a fixed epoch count with no selection.

Rerun: effectively all experiments, because every run built on `stable` uses `best_val`. Using 3 and 4 join queries for selection also means `scale` is no longer fully held out, so those results would need a separate held-out set, with JOB-light as the only untouched workload.

### 5. Figure 5 uses a selected example and a checkpoint that is not in the repository

The "success" query in the heatmap is chosen among 4-join queries as the one with the largest MSCN to attention error ratio ([analyze.py:251](../lca/analyze.py#L251)), and the "failure" query is fixed to JOB-light q58 ([line 252](../lca/analyze.py#L252)). Both are illustrative extremes, not typical cases. The figure also needs `results/attn-stable/seed1.pt`, which is git-ignored, and because training is not exactly repeatable a retrained checkpoint can give a slightly different heatmap.

Applied (no retraining): a comment in [analyze.py](../lca/analyze.py) says both examples are extremes and gives the retrain command, `uv run python -m lca.run attn-stable --seeds 1 --force`.

Remaining fix: add a median-error 4-join example next to the two extremes, and say in the report text that the other two are selected.

Rerun: no experiments. One training run (`attn-stable`, seed 1, about 10 minutes) if the checkpoint is missing, then `python -m lca.analyze`.

### 6. The end-to-end hints cannot inject single-table estimates

`pg_hint_plan` can only set the row count of a join of two or more tables ([run_pg.py:22](../lca/endtoend/run_pg.py#L22)). Estimates for single tables, which is where the sample bitmaps help most, always stay PostgreSQL's own. So the test measures the models' join estimates only. A patched planner that reads every estimate from a file would test the full replacement. The result also rests on one seed, and q59 timed out for every system, so it is excluded.

Applied (no retraining): the limitation is written in the report (section 9.4), [ENDTOEND.md](ENDTOEND.md) and the deck.

Remaining fix: patch the planner so every estimate, including single tables, is read from a file (the approach of the public end-to-end cardinality benchmark patch for PostgreSQL), add seeds (retrain the four checkpoints per extra seed on Colab), and rerun q59 with a longer timeout.

Rerun: the end-to-end stage only, not the 75 training runs.

## Summary of fixes and expected outcomes

| Problem | Applied now (no retraining) | Remaining fix | Rerun cost | What to expect from the remaining fix |
|---|---|---|---|---|
| 1. Sigmoid ceiling | In-range and above-range table, limitation text | Join-count feature or sum pooling, unbounded head | 3 experiments x 3 seeds | In-range p95 should stay about 15 to 19. The 47 above-range queries should improve, but training has no 3 or 4 join queries, so a join-count input is an unseen value at test time and the gain is not guaranteed. A real gain needs 3 and 4 join training data. The attention vs MSCN gap on 3 and 4 joins could narrow or flip, which is the main thing to learn. Confidence: low on size, high that in-range numbers do not move. |
| 2. Dropout placement | Wording in docs, toml and report | Dropout in attention encoders | 14 attention experiments x 3 seeds | Accuracy differences are probably small, within the seed spread, since the rate is the same. The MC-dropout Spearman values for attention are the most likely to change, either way. If the 3 and 4 join gain survives, the headline claim is stronger. Confidence: medium on accuracy, low on uncertainty results. |
| 3. JOB-light noise | Wording, in-range table | 5 to 10 seeds on selected models | Added seeds only | Mean p95 should settle near the current values with narrower intervals, and attention should still be worse than MSCN on JOB-light. The point is a trustworthy interval, not a changed conclusion. Confidence: medium. |
| 4. Checkpoint selection | Stated as a limitation | Select on 3 and 4 join validation, or fixed epochs | Effectively all experiments | A later or earlier epoch gets chosen for several runs. The 200-epoch result suggests earlier stopping can help out of distribution, so 3 and 4 join and JOB-light p95 may improve for attention, but `scale` is then partly used for selection and cannot be reported as held out. Confidence: low. |
| 5. Figure 5 | Comment in code | Add a median example | None, figure only | A typical case will look less dramatic than the two extremes, which makes the figure more honest. |
| 6. End-to-end hints | Limitations written | Patched planner, more seeds, longer q59 timeout | End-to-end stage only | The 4-join speedup (about 23 percent) should persist, since the oracle gives 18 percent. Models that use bitmaps are the ones most likely to gain when single-table estimates are injected too. More seeds should narrow the intervals that now overlap 1.0 for MSCN. Whether attention becomes measurably faster than MSCN is open. Confidence: low. |

A pragmatic order if time allows: the free fixes are done, so do one combined retrain of the main comparison (`mscn-base`, `mscn-matched`, `attn-stable`) with dropout aligned (problem 2) and, if you also want problem 1, the join-count head. That answers the two questions most likely to change the headline result for about 9 to 18 training runs. Keep the other experiments with their stated caveats.
