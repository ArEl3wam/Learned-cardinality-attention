# Learning Cardinality Correction Factors with Self-Attention for SQL Queries

**Team 14 · MSc Deep Learning**
Ahmed Reda Elawam and Omar Adel Saber

Our original question was whether letting query elements interact before pooling would improve row-count estimates. Attention helped on some workloads, yet the largest joins still produced extreme errors. We found a ceiling in the output layer. Removing it made larger predictions possible, but the networks rarely made them. That led to our final question.

> If a simple formula gives us a starting row count, can a neural network learn how much to multiply it by?

**Attention-Based Cardinality Correction MSCN** is our answer. On 250 positive development queries, the learned correction reduced P95 Q-error to **135.22**, compared with **484.90** for direct AttentionMSCN and **1,148.52** for the statistical estimate alone. Direct AttentionMSCN retained a better median and a better worst case. This is an exploratory, single-seed result.

## A two-minute demo

Run commands from the project root. Start with the archived report. It works offline with Python 3.12 alone.

```sh
python -m evaluation.report
```

Read **Scale query 54** first. Its actual count is over a thousand times the largest training label. Then compare the three estimates on the 250 positive development queries. Use the original packed-bitmap results and the seed-42 results as separate comparisons.

For a live demonstration, prepare the locked CPU environment with `uv`. The first sync downloads dependencies. These commands display the proposed architecture, predict one row, evaluate the statistical base and run the tests. They require no trained weights and never start training.

```sh
uv sync --locked
uv run --locked python -m training.train --model attn-simple-residual --describe
uv run --locked python -m inference.predict --model simple_stat --dataset scale --row 54
uv run --locked python -m evaluation.evaluate --model simple_stat --dataset independent_dev
uv run --locked python -m unittest discover -s tests -v
```

Expect **255,474,055.84** rows on Scale 54 from the statistical estimator. The evaluation command writes a new run directory and prints the path. The original trained checkpoints were unavailable. All historical neural results come from saved predictions. See the [workflow](#running-the-project) and [validation notes](VALIDATION.md).

## How V3 is organized

| Folder | What you will find |
|---|---|
| `data/training_data/` | The original 100,000 queries and packed bitmaps, kept in the original order |
| `data/evaluation_data/` | Five named workloads, packed bitmaps where applicable, canonical IDs and overlap flags |
| `data/` | Shared catalog, fixed seed-42 samples and a frozen vocabulary for older checkpoints |
| `common/` | Typed query representation, encoder, experiment settings and statistical estimator |
| `models/` | Three neural classes and a small factory function |
| `training/` | Targets, losses, training, validation, checkpoint selection and serialization |
| `inference/` | Loading weights and predicting counts, including reconstruction from a log correction |
| `evaluation/` | Labeled evaluation, metrics and reporting |
| `artifacts/` | Locally generated model weights, preprocessing metadata and training histories |
| `results/archived/` | Frozen per-query records from the original experiments |
| `results/runs/` | New evaluation outputs, separated by model, sample source, training seed and timestamp |

**Follow a query through the project.** `read_queries` splits a row into a `Query` and a separate label. The predictor receives only query objects and bitmaps. Evaluation calls the predictor and uses the labels to score its output. Reporting can read those saved scores later without importing PyTorch.

## 1. Understanding MSCN

A query optimizer needs to predict how many rows a filter or join will return before executing it. Join order and intermediate result sizes can depend on that prediction. We study row-count accuracy. We did not time query plans.

For positive actual count $C$ and predicted count $\hat C$, the error is

$$
Q = \max(\hat C/C,\ C/\hat C).
$$

A prediction of 10 or 1,000 for an actual count of 100 gives the same Q-error of 10. Perfect is 1. The median describes the typical query. The geometric mean averages multiplicative errors. P95 describes the upper tail, while the maximum can be driven by one query.

### What reaches the network

MSCN means Multi-Set Convolutional Network. Each query has three sets of tokens. The token order inside a set carries no intended meaning.

| Set | Token contents | Width |
|---|---|---:|
| Tables | One-hot table identity plus the ordered 1,000-bit sample bitmap | 1,006 |
| Predicates | One-hot column (9), one-hot operator (3), normalized literal (1) | 13 |
| Joins | One-hot identity of a supported join or the empty join | 6 |

Take `ci.role_id > 1`. The predicate token identifies `ci.role_id` and `>`. Its last value is $(1-1)/(11-1)=0$ using the catalog range. The matching bitmap still contains 652 ones for the fixed seed-42 sample. The literal's normalized value and the fraction of matching rows answer different questions.

Each bit represents a specific sampled row. Multiple filters on a table are combined with AND. A comparison with a null value fails the filter. A table without filters has all 1,000 bits set. The bits say which sampled rows pass local filters, before joining. Their positions must remain consistent across training and inference.

Each set has its own two-layer MLP, shared across tokens in that set. A masked mean averages the encoded tokens, excluding padding. An absent predicate uses a valid zero token and a missing join uses the empty join category, as in the original encoder. The head receives the concatenation of the three means. In the original model, information from different sets first meets **after pooling**.

## 2. Introducing self-attention

A role filter can have a different effect depending on which other tables are joined. Could the network use those relationships before compressing the sets? AttentionMSCN adds a learned token-type embedding, concatenates the tokens and applies **one pre-normalized Transformer encoder layer** with four heads and a 512-wide feed-forward block. It splits the tokens back into sets and uses the same three masked means.

A larger model may improve simply because it has more parameters. Widening plain MSCN from 256 to 368 gives us a close capacity comparison under the same stabilized training schedule.

### Six neural configurations and one statistical baseline

| Role | Repository ID | Width | Parameters | Training target and loss | Head |
|---|---|---:|---:|---|---|
| Original MSCN | `mscn` | 256 | 657,665 | Normalized log count, Q-error | Sigmoid |
| Parameter-matched MSCN | `mscn-matched` | 368 | 1,192,689 | Normalized log count, Q-error | Sigmoid |
| AttentionMSCN | `attn-stable` | 256 | 1,185,537 | Normalized log count, Q-error | Sigmoid |
| Unbounded MSCN | `mscn-unbounded` | 256 | 657,665 | Normalized log count, MSE | Linear |
| Unbounded AttentionMSCN | `attn-unbounded` | 256 | 1,185,537 | Normalized log count, MSE | Linear |
| Attention-Based Cardinality Correction MSCN | `attn-simple-residual` | 256 | 1,194,977 | Log correction, Huber | Linear |

`simple_stat` exposes the statistical part of the last approach with zero trainable parameters. The six configurations share three classes. `MSCN` implements independent token processing. `AttentionMSCN` extends it by applying attention before the shared means. `CardinalityCorrectionMSCN` extends attention with five statistical inputs and a linear log-correction head. The output head is constructed once per model.

**Training.** The first 90,000 rows of `data/training_data/train_100000.csv` train the model. The last 10,000 form the validation set. Runs use Adam, batch size 1,024 and 100 epochs. The original `mscn` uses fixed learning rate 0.001, fixed order, no dropout, no gradient clipping and the last epoch. The repository's separate `mscn-stable` uses width 256 with stabilized training. It is omitted here. The matched model uses width 368.

All other retained neural runs shuffle, warm up for five epochs to 0.001, use cosine decay to 0.00001, clip the gradient norm at 1 and restore the best validation geometric mean Q-error. Dropout is 0.1 in the stabilized head and in either the plain MSCN token MLPs or the Transformer. The direct Q-error objective uses the mean exponential of absolute log error, capped at 30 before exponentiation.

### First result · original packed bitmaps

Each cell is the mean of three **per-seed P95 Q-errors** for seeds 1, 2 and 3 after removing queries overlapping training or validation. This is a filtered reanalysis of the saved `main` runs. Lower is better.

| Model | Synthetic · 5,000 | Scale · 319 | JOB-light · 60 |
|---|---:|---:|---:|
| Original MSCN | 8.05 | 177.35 | 73.31 |
| Parameter-matched MSCN | 7.45 | 234.14 | 126.12 |
| AttentionMSCN | 7.02 | 305.61 | 431.97 |

Against the matched model, attention improved Synthetic P95. It worsened Scale and JOB-light P95. The original MSCN even had the lowest P95 on those two workloads. Its training recipe differs, so the matched comparison is the more informative test of our first hypothesis.

## 3. Investigating extreme errors

The minimum training count is 1 and the maximum is $M=460{,}456{,}073$. The direct target and inverse are

$$
y = \ln(C)/\ln(M),\qquad \hat C \approx \exp(\hat y\ln M).
$$

A sigmoid restricts $\hat y$ to the unit interval. Even a model that recognizes an exceptionally large join cannot predict more than $M$ after rounding. For $C>M$ this implies $Q\ge C/M$.

**Scale query 54**, using one-based numbering, is a real example outside the training and validation sets.

```sql
SELECT COUNT(*)
FROM title t, movie_companies mc, cast_info ci, movie_info mi, movie_keyword mk
WHERE t.id = mc.movie_id
  AND t.id = ci.movie_id
  AND t.id = mi.movie_id
  AND t.id = mk.movie_id
  AND ci.role_id > 1;
```

The actual result is **464,212,226,736 rows**. Even a bounded prediction at the maximum has Q-error of at least

$$
464{,}212{,}226{,}736 / 460{,}456{,}073 \approx 1{,}008.16.
$$

This is a lower bound on the error for this query. It explains why improving the encoder alone cannot solve it.

## 4. Removing the sigmoid restriction

**Does allowing a prediction beyond the training maximum lead to useful extrapolation?** We replaced the sigmoid with a linear output and trained with mean squared error on the normalized log count. A prediction $\hat y>1$ can now produce a cardinality larger than $M$.

The table uses the same original packed samples, overlap exclusions and three seeds as Chapter 2. The crossing counts sum over seeds in Synthetic, Scale and JOB-light order.

| Linear model | Synthetic P95 | Scale P95 | JOB-light P95 | Predictions above $M$ |
|---|---:|---:|---:|---:|
| `mscn-unbounded` | 7.11 | 316.96 | 158.74 | 0 / 0 / 0 |
| `attn-unbounded` | 6.45 | 218.15 | 308.29 | 1 / 0 / 0 |

**Neither model crossed the training maximum on Scale or JOB-light in any seed.** Those datasets contained 47 and 5 actual counts above the training maximum. The single crossing was unbounded attention on Synthetic query 1,626, seed 2, where the true count was below the maximum.

This answers a question about the behavior of the trained models. The output activation and loss both change relative to the bounded Q-error runs. With the two bounded LogMSE controls omitted from V3, the difference in accuracy cannot be attributed to the activation alone.

Removing the ceiling made larger predictions possible. The networks still struggled to extrapolate. That motivated changing what the network learns to predict.

## 5. Rethinking the prediction problem

For a title with three companies and ten cast rows, joining both tables produces 30 combinations before any other joins. Additional child tables can multiply that count again. A local bitmap tells us which sampled rows pass a filter. It cannot tell us whether the same titles have unusually many rows in several tables. An empty sample also cannot distinguish a rare match from a truly empty result.

Earlier work in the project explored richer statistics and larger samples. We chose a simpler question for the defense. How much can we recover with one fixed sample per table, catalog row counts and a learned multiplier?

### Attention-Based Cardinality Correction MSCN

```mermaid
flowchart TD
    Q["SQL query as tables, filters and joins"] --> B["Fixed 1,000-row bitmaps"]
    Q --> T["Three token MLPs and type embeddings"]
    B --> T
    B --> S["Statistical estimate from hits and table sizes"]
    T --> A["One four-head self-attention layer"]
    A --> P["Three masked means, 768 values"]
    S --> C["Five normalized features, MLP to 32 values"]
    P --> H["Concatenate 800 values, then 256, then one linear output"]
    C --> H
    H --> R["Exponentiate the predicted log correction"]
    S --> E["Base row count"]
    E --> F["Multiply base by correction factor"]
    R --> F
    F --> Y["Safeguard and round the row count"]
```

The same estimate has two roles. It sets the scale of the final prediction and provides information to the neural head. The real count is used only to construct training targets and to evaluate predictions.

### One statistical estimate

Let $d$ be the number of tables, $N_i$ their catalog sizes and $m_i$ the number of matching bits for table $i$. In our star, the number of joins is $k=d-1$. Every table follows the same smoothed formula.

$$
s_i=\frac{m_i+0.5}{1001},\qquad
J=\frac{\prod_i N_i}{N_{\mathrm{title}}^k},\qquad
C_{\mathrm{stat}}=\max\left(1,\ J\prod_i s_i\right).
$$

**Why divide by the title count?** Start with the Cartesian product. If each child key independently picks one of $N_{\mathrm{title}}$ titles uniformly, the chance of matching a particular title is $1/N_{\mathrm{title}}$. Each equality contributes that factor. For a single table $k=0$, so the formula also works without a join. Skewed movie popularity, correlated filters and correlated numbers of child rows can all violate these assumptions. The formula is specific to this IMDb schema.

The code computes $\ln J=\sum_i\ln N_i-k\ln N_{\mathrm{title}}$ and $\ell=\max(0,\ln J+\sum_i\ln s_i)$. This avoids large intermediate products. Jeffreys smoothing makes zero hits give $0.5/1001$ and a full bitmap give $1000.5/1001$. Both cases use the same formula. The base-only prediction is $\exp(\min(40,\ell))$ and remains fractional.

### Worked example · Scale 54 again

| Table | Catalog rows | Seed-42 hits |
|---|---:|---:|
| `title` | 2,528,312 | 1,000 |
| `movie_companies` | 2,609,129 | 1,000 |
| `cast_info` | 36,244,344 | 652 |
| `movie_info` | 14,835,720 | 1,000 |
| `movie_keyword` | 4,523,930 | 1,000 |

Multiply the five catalog sizes and divide by $2{,}528{,}312^4$. This gives $J\approx392{,}706{,}692.25$. Applying the five smoothed selectivities gives

$$
C_{\mathrm{stat}}\approx392{,}706{,}692.25
\left(\frac{1000.5}{1001}\right)^4
\frac{652.5}{1001}
\approx255{,}474{,}055.84.
$$

### What the correction head sees

The feature order matters. All averages use the number of participating **tables**, including tables without a filter.

| Raw feature | Definition | Scale 54 |
|---|---|---:|
| Any empty bitmap | 1 if any $m_i=0$, else 0 | 0 |
| Fraction empty | Number of empty bitmaps divided by $d$ | 0 |
| Mean log selectivity | $\sum_i \ln(s_i)/d$ | −0.085988 |
| Log base | $\ell$ | 19.358631 |
| Log unfiltered join | $\ln J$ | 19.788574 |

Standardize each feature with its **training-only** mean and population standard deviation, flooring the latter at $10^{-6}$. Store those statistics with the checkpoint and reuse them at inference. A 5 → 32 → 32 ReLU MLP processes the five standardized values. Its output joins the three 256-dimensional pooled vectors. The head maps 800 → 256 → 1 with ReLU and dropout between the two linear layers. The final output is unrestricted.

### Learning a multiplier

The training target is the natural logarithm of a ratio. Huber loss with $\delta=1$ penalizes small log errors quadratically and large ones linearly. A large miss therefore has less influence than it would under squared log-residual error.

$$
r^*=\ln(\max(C,1))-\ell,\qquad
\hat r=f_\theta(\text{tokens},\text{context}),\qquad
\hat C\approx C_{\mathrm{stat}}\exp(\hat r).
$$

The implementation adds in log space and returns $\mathrm{round}(\exp(\mathrm{clip}(\ell+\hat r,0,40)))$. This numerical safeguard is far above the training maximum. If the base is 20 million and the actual is 30 million, the training target is $\ln(1.5)\approx0.4055$. Predicting 0 leaves the rounded base intact. Predicting $\ln 2$ doubles it to 40 million.

For Scale 54, the saved log correction was approximately **2.017512**. The corresponding factor of about **7.52** raised the estimate to **1,921,060,138**. The actual count was still about **242 times larger**. The logged residual was rounded to six decimals, so use the saved integer prediction to reproduce the exact score.

| Estimator on the same seed-42 query | Prediction | Q-error |
|---|---:|---:|
| Direct AttentionMSCN | 158,074,891 | 2,936.66 |
| Statistical estimate | 255,474,055.84 | 1,817.06 |
| Attention-Based Cardinality Correction MSCN | 1,921,060,138 | 241.64 |

The corrected model went beyond the old ceiling and still substantially underestimated the join. This example explains both the value and the limit of the idea.

## 6. Evaluating Attention-Based Cardinality Correction MSCN

Branch 16 used **training seed 1 and sample seed 42**. Its direct comparator is the archived `E3_attn_stable` run with those same seeds. The statistical estimator and correction use identical base estimates. The chapters above used the original packed samples and three training seeds. Compare models within each table. The previously frozen confirmation benchmark did not evaluate this final approach.

### Independent development workload · 250 positive queries

| Estimator | Median Q | Geometric mean Q | P95 Q | P99 Q | Maximum Q |
|---|---:|---:|---:|---:|---:|
| Direct AttentionMSCN | **2.47** | 5.42 | 484.90 | 2,765.80 | **3,738.80** |
| Statistical estimate alone | 7.16 | 13.03 | 1,148.52 | 7,544.59 | 28,250.39 |
| Learned correction | 2.60 | **4.38** | **135.22** | **316.57** | 5,182.98 |

**What does the ablation show?** Leaving the factor at 1 gives a weak base. Learning the factor reduced P95 by about 88% relative to that base and 72% relative to direct attention. The geometric mean also improved. The median and worst case were worse than direct attention. These are descriptive comparisons on a development set used during research.

**What can we attribute to attention?** The final model changes the target, loss, output head and statistical inputs together. A matched residual MSCN without attention would be needed to isolate attention's contribution. These results support the usefulness of the complete correction approach on this workload. They do not establish that it was the strongest model in the wider project.

### Where it worked and where it failed

The following are **P95 Q-errors** from the same seed-42 evaluation. The last two rows are subsets of the 250 positive development queries.

| Workload or subgroup | Queries | Direct attention | Statistical estimate | Learned correction |
|---|---:|---:|---:|---:|
| Synthetic | 5,000 | 6.90 | 179.38 | 6.34 |
| Scale | 319 | 287.34 | 948.20 | 109.56 |
| JOB-light | 60 | 310.00 | 291.77 | 145.77 |
| Development, actual above training maximum | 36 | 3,285.79 | 4,714.17 | 296.56 |
| Development, at least one empty bitmap | 68 | 35.60 | 1,229.88 | 76.80 |

- **Extrapolation was partial.** Of the actual counts above the maximum, the correction crossed it on 9 of 36 development queries, 9 of 47 Scale queries and 0 of 5 JOB-light queries. Direct attention and the base crossed it on none of these.
- **Empty samples remain difficult.** On those 68 positive cases, geometric mean Q rose from 4.59 to 5.09 against direct attention. Smoothing keeps a finite estimate but cannot supply missing information.
- **Other trade-offs remain.** On Synthetic, the maximum worsened from 1,283.38 to 2,036.12. On JOB-light the median rose from 2.83 to 3.43.

### True zero results · 25 separate queries

Ordinary Q-error is undefined when the actual count is zero. Branch 16 separately scores these queries with $\max(1,\hat C)$, a shifted measure. A bitmap with zero hits and an actual result of zero are different events.

| Estimator | Shifted median | Shifted geometric mean | Shifted P95 | Shifted maximum |
|---|---:|---:|---:|---:|
| Direct AttentionMSCN | 2.00 | 11.34 | 4,948.20 | 118,287.00 |
| Statistical estimate | 1.00 | 22.62 | 21,669.46 | 43,340.40 |
| Learned correction | 2.00 | 16.34 | 9,609.00 | 311,213.00 |

The corrected model had worse shifted geometric mean, P95 and maximum than direct attention. The model always returns at least one row. It cannot represent an exact zero.

**Conclusion for the defense.** Our first hypothesis received mixed support. A linear output removed an obstacle but did little to induce extrapolation. Learning a multiplier on a simple base substantially reduced large errors in this development comparison. We chose this version because the estimator, neural correction and failure cases can all be traced on one query.

## Running the project

### Choose an evaluation dataset

The filename suffix counts **queries**. Each bitmap represents **1,000 sampled table rows**. All files live in `data/evaluation_data/`. Use the short name with `--dataset`. The first three have paired packed bitmaps as well as a seed-42 path.

| Command name | CSV | Raw | After excluding overlaps |
|---|---|---:|---:|
| `synthetic` | `synthetic_in_distribution_5000.csv` | 5,000 | 5,000 |
| `scale` | `scale_join_generalization_500.csv` | 500 | 319 |
| `job-light` | `job_light_70.csv` | 70 | 60 |
| `independent_dev` | `independent_dev_250.csv` | 250 | 250 |
| `independent_dev_zero` | `independent_dev_zero_25.csv` | 25 | 25 |

Scale mixes 337 queries with zero to two joins and 163 with three or four. The latter exceed the training join range. This is why the file describes join generalization. The 181 Scale overlaps and 10 JOB-light overlaps were identified by canonical query comparisons. The evaluation index keeps each original ID and flag with a digest of the corresponding input row. A reordered row fails the check.

### Training and artifacts

`--list` and `--describe` inspect configurations without training. Omitting `--describe` when selecting a training model starts a full 100-epoch run. Only run the second group if you want new weights. Training on CPU may require substantial time and memory.

```sh
uv run --locked python -m training.train --list
uv run --locked python -m training.train --model attn-simple-residual --describe
```

```sh
uv run --locked python -m training.train --model attn-simple-residual --seed 1
uv run --locked python -m training.train --model attn-stable --seed42 --seed 1
uv run --locked python -m training.train --model mscn --seed 1
```

The training file stays intact. Its first 90,000 rows fit the vocabulary and, for correction, the context normalizer. The last 10,000 are reserved for validation. The final architecture always uses the fixed seed-42 samples. For `attn-stable`, add `--seed42` to select the research comparator. Omit it for the original packed sample. To reproduce the original training protocol use network seeds 1, 2 and 3 separately. The sample seed and network seed have different roles.

Training writes `artifacts/<model>/<packed-or-seed42>/seed_<n>/` and refuses to replace an existing run. For example, the first command above would create the following files.

| File | Contents |
|---|---|
| `artifacts/attn-simple-residual/seed42/seed_1/model.pt` | Weights, model configuration, encoding schema, table sizes, training seed, selected epoch, sample fingerprint and fitted normalizer |
| `artifacts/attn-simple-residual/seed42/seed_1/training_history.json` | Model settings and per-epoch learning rate, mean batch loss and validation geometric mean Q-error where applicable |

Weights and generated run outputs are ignored by Git. Keep the checkpoint together with the corresponding fixed sample source for future inference.

### Inference

The prediction command only prints estimates. It accepts a model name that resolves to a saved artifact, a trusted `--checkpoint` file, or `--model simple_stat`. The statistical option works immediately. The neural examples require weights.

```sh
uv run --locked python -m inference.predict --model simple_stat --dataset scale --row 54
uv run --locked python -m inference.predict --model attn-simple-residual --seed 1 --dataset scale --row 54
uv run --locked python -m inference.predict --checkpoint artifacts/attn-simple-residual/seed42/seed_1/model.pt --dataset scale --row 54
```

Row numbers start at 1 and refer to the original workload order, before overlap removal. The seed-42 predictor also accepts unlabeled queries. Save this one line as `query.csv`.

```text
title t,movie_companies mc#t.id=mc.movie_id#mc.company_type_id,=,2
```

```sh
uv run --locked python -m inference.predict --model simple_stat --queries query.csv
uv run --locked python -m inference.predict --model attn-simple-residual --queries query.csv
```

The first command should predict approximately 1,376,859.04 rows. The format is `tables#joins#predicates` with an optional fourth field for the actual count. The predictor never receives that label. This project accepts tokenized IMDb queries, numeric `=`, `<` and `>` predicates combined with AND, and title-centered equijoins using the original vocabulary. It does not parse arbitrary SQL. Packed models require matching built-in bitmap files. Neither predictor reads the training CSV.

### Evaluation and saved reports

Evaluation loads a labeled dataset, calls `Predictor.predict_batch` and scores the returned counts. `all` covers the five datasets for the seed-42 models and statistical estimator, or the three paired datasets for packed models. Only the first example runs without a checkpoint.

```sh
uv run --locked python -m evaluation.evaluate --model simple_stat --dataset all
uv run --locked python -m evaluation.evaluate --model attn-simple-residual --seed 1 --dataset independent_dev
uv run --locked python -m evaluation.evaluate --model attn-stable --seed42 --seed 1 --dataset scale
uv run --locked python -m evaluation.evaluate --model mscn --seed 1 --dataset all
```

Each invocation creates a timestamped folder beneath `results/runs/`. Each dataset produces a CSV with query ID, actual count, predicted count, error and overlap flag. `metrics.json` stores results for all rows and the overlap-excluded subset. True zero results have their own shifted score. Use the path printed after `Saved` to read an existing run. Replace `RUN_DIRECTORY` with that path.

```sh
python -m evaluation.report --run RUN_DIRECTORY
```

With no arguments, `python -m evaluation.report` reads only the frozen records under `results/archived/` and the table catalog. It recomputes the statistical estimate from archived hits. It uses the original neural predictions or stored Q-errors, with no inference or database access. Live scores use full precision. The archive retains the original four-decimal per-query Q-error convention.

## Source reading order

| Step | Concept | Implementation |
|---|---|---|
| 1 | Six neural configurations | [common/config.py](common/config.py) · `ModelConfig` and `MODELS` |
| 2 | Labels, query tokens, masks and samples | [common/data.py](common/data.py) · `read_queries`, `Query`, `Schema.fit`, `QueryEncoder.encode` and `bitmaps_for` |
| 3 | Independent encoders and pooling | [models/mscn.py](models/mscn.py) · `MSCN.forward` and `masked_mean` |
| 4 | Interaction before pooling | [models/attention_mscn.py](models/attention_mscn.py) · `AttentionMSCN.pool_tokens` |
| 5 | Statistical formula and feature order | [common/statistics.py](common/statistics.py) · `StatisticalEstimator.estimate` and `StatisticalEstimate.context` |
| 6 | Training-only normalization and correction head | [common/data.py](common/data.py) · `fit_normalizer` and [models/cardinality_correction_mscn.py](models/cardinality_correction_mscn.py) · `CardinalityCorrectionMSCN.forward` |
| 7 | Architecture selection | [models/factory.py](models/factory.py) · `build_model` |
| 8 | Targets, training, validation and serialization | [training/losses.py](training/losses.py) · `targets` and `compute_loss`, [training/train.py](training/train.py) · `train` and `save_artifacts` |
| 9 | Inference and log correction reconstruction | [inference/predict.py](inference/predict.py) · `Predictor.from_checkpoint`, `predict_batch` and `decode` |
| 10 | Workloads, Q-error and saved evidence | [evaluate.py](evaluation/evaluate.py) · `evaluate`, [metrics.py](evaluation/metrics.py) · `qerror`, [report.py](evaluation/report.py) · `archived_report` and `live_report` |
| 11 | Check the assumptions yourself | [tests/test_project.py](tests/test_project.py) |

## Oral defense rehearsal

- **Why use matched MSCN?** The parameter count differs from attention by about 0.6%. This limits the capacity difference in the first comparison.
- **Why use LogMSE for unbounded runs?** It measures squared error on the normalized log count. We can check whether those trained models extrapolate. The comparison does not isolate the effect of the activation.
- **Does the model use the true answer to predict the multiplier?** Only the training target uses it. At inference the model sees encoded query inputs and standardized statistical features.
- **Why can the geometric mean improve when the median worsens?** Fewer severe multiplicative errors can lower the average log error even if the middle query becomes slightly worse.
- **What claim survives the limitations?** The complete correction model lowered geometric mean and P95 on this one-seed development comparison. Empty samples and true zeros remained difficult, and the experiment did not isolate attention's contribution.

The baseline and data encoding follow Kipf et al., *Learned Cardinalities: Estimating Correlated Joins with Deep Learning*, CIDR 2019, as adapted in the [project repository](https://github.com/ArEl3wam/Learned-cardinality-attention). The original [MIT license](LICENSE) is retained.
