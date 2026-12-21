# Learning Cardinality Correction Factors with Self-Attention for SQL Queries

**Team 14 · MSc Deep Learning**
Ahmed Reda Elawam and Omar Adel Saber

Our original question was whether letting query elements interact before pooling would improve row-count estimates. Attention helped on some workloads, yet the largest joins still produced extreme errors. We found a ceiling in the output layer. Removing it made larger predictions possible, but the networks rarely made them. That led to our final question.

> If a simple formula gives us a starting row count, can a neural network learn how much to multiply it by?

**Attention-Based Cardinality Correction MSCN** is our answer. On 250 positive development queries, the learned correction reduced P95 Q-error to **135.22**, compared with **484.90** for direct AttentionMSCN and **1,148.52** for the statistical estimate alone. Direct AttentionMSCN retained a better median and a better worst case. This is an exploratory, single-seed result.

## A two-minute demo

Run the first command in this folder. It uses standard Python and the included prediction records, works offline and never starts training.

```sh
python -m lca.report
```

Start at **Scale query 54**. Its actual count is over a thousand times the largest training label. Then read the two result blocks separately. They use different samples and seed counts.

With Python 3.12 and `uv`, prepare the CPU environment once. The first sync downloads dependencies. The following commands inspect the network, calculate a real statistical estimate and run the checks.

```sh
uv sync --locked
uv run --locked python -m lca.run --list
uv run --locked python -m lca.run attn-simple-residual
uv run --locked python -m lca.run simple_stat --workload scale --row 54
uv run --locked python -m unittest discover -s tests -v
```

The included data support training and live statistical inference. Historical trained weights were unavailable. The report replays saved neural predictions. See [validation and scope](VALIDATION.md) for the distinction and the Git import instructions.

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

### The six models and two supporting controls

| Role | Repository ID | Width | Parameters | Training target and loss | Head |
|---|---|---:|---:|---|---|
| Original MSCN | `mscn` | 256 | 657,665 | Normalized log count, Q-error | Sigmoid |
| Parameter-matched MSCN | `mscn-matched` | 368 | 1,192,689 | Normalized log count, Q-error | Sigmoid |
| AttentionMSCN | `attn-stable` | 256 | 1,185,537 | Normalized log count, Q-error | Sigmoid |
| Unbounded MSCN | `mscn-unbounded` | 256 | 657,665 | Normalized log count, MSE | Linear |
| Unbounded AttentionMSCN | `attn-unbounded` | 256 | 1,185,537 | Normalized log count, MSE | Linear |
| Attention-Based Cardinality Correction MSCN | `attn-simple-residual` | 256 | 1,194,977 | Log correction, Huber | Linear |
| Bounded MSCN control | `mscn-logmse` | 256 | 657,665 | Normalized log count, MSE | Sigmoid |
| Bounded attention control | `attn-logmse` | 256 | 1,185,537 | Normalized log count, MSE | Sigmoid |

`simple_stat` exposes the statistical part of the last approach with zero trainable parameters. All eight neural configurations share one `MSCN` class.

**Training.** The first 90,000 rows of `data/train.csv` train the model. The last 10,000 form the validation set. Runs use Adam, batch size 1,024 and 100 epochs. The original `mscn` uses fixed learning rate 0.001, fixed order, no dropout, no gradient clipping and the last epoch. The repository's separate `mscn-stable` uses width 256 with stabilized training. It is omitted here. The matched model uses width 368.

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

A linear output permits $\hat y>1$. To isolate that change, both members of each pair below minimize MSE on the normalized log count. Comparing a Q-error model to an unbounded MSE model would change two variables at once.

| Same packed samples, split and three-seed P95 protocol | Synthetic | Scale | JOB-light |
|---|---:|---:|---:|
| `mscn-logmse` | 7.44 | 209.08 | 83.54 |
| `mscn-unbounded` | 7.11 | 316.96 | 158.74 |
| `attn-logmse` | 6.76 | 233.19 | 417.64 |
| `attn-unbounded` | 6.45 | 218.15 | 308.29 |

The effect was mixed. Attention improved on all three P95s. Plain MSCN deteriorated on Scale and JOB-light. **Neither unbounded model crossed the training maximum on Scale or JOB-light in any seed**, despite 47 and 5 true counts above it, respectively. The one crossing anywhere was unbounded attention on Synthetic query 1,626, seed 2. Its actual count was below the maximum.

Removing the ceiling changed what the models could represent. The training signal still gave them little reason to predict the size of unusually large joins. That suggested changing the prediction target.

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

## Reproduce, train and predict

**Saved results.** `python -m lca.report` uses the two compressed CSVs in `results/`. It recalculates the statistical estimate from the archived hits and measures both archived neural predictions for Branch 16. For `main` it uses each saved Q-error and predicted log count. It applies the same overlap exclusions across models. It never reads a checkpoint or calls a database.

**Live statistical inference.** The following commands regenerate bitmaps from the supplied seed-42 samples. They work without a model file.

```sh
uv run --locked python -m lca.run simple_stat --workload independent_dev
uv run --locked python -m lca.run simple_stat --workload independent_dev_zero
uv run --locked python -m lca.run simple_stat --workload scale --row 54
```

`lca.run` evaluates all rows of a selected file, preserving row numbers. For example, Scale has 500 raw rows and 319 after overlap removal. `lca.report` uses those 319. A live aggregate uses full precision, while archived per-query Q-errors were rounded to four decimals.

**Optional training.** No training is needed for the report or tests. Each command below explicitly starts a full 100-epoch run and refuses to overwrite an existing file. The included CPU environment favors easy setup. Full training on CPU may take considerable time and several GB of RAM.

```sh
uv run --locked python -m lca.run attn-simple-residual --train correction.pt --seed 1
uv run --locked python -m lca.run attn-stable --seed42 --train direct-seed42.pt --seed 1
uv run --locked python -m lca.run mscn --train original.pt --seed 1
```

Use the exact ID in the model table to train a different direct configuration. For the three-seed `main` protocol, use seeds 1, 2 and 3 with distinct filenames and omit `--seed42`. The final model always uses the seed-42 sample. For `attn-stable`, `--seed42` selects the matching research sample and batching procedure. Sample seed and network training seed have separate meanings.

**Neural inference.** Supply a matching trained checkpoint, for example from the optional commands above. The checkpoint selects the sample family. The main models use the original packed bitmaps for `synthetic`, `scale` and `job-light`. Seed-42 models can also use `independent_dev`, `independent_dev_zero` and compatible custom queries.

```sh
uv run --locked python -m lca.run attn-simple-residual --checkpoint correction.pt --workload independent_dev
uv run --locked python -m lca.run attn-stable --checkpoint direct-seed42.pt --workload scale --row 54
uv run --locked python -m lca.run mscn --checkpoint original.pt --workload job-light
```

**A query without a label.** This compact project consumes the repository's tokenized SQL format. It supports single tables and IMDb title-centered equijoins with the training vocabulary, numeric `=`, `<` and `>` predicates joined by AND. It has no general SQL parser. Save the following single line as `query.csv`. The three fields are tables, joins and predicates separated by `#`. An optional fourth field supplies an actual count for scoring only.

```text
title t,movie_companies mc#t.id=mc.movie_id#mc.company_type_id,=,2
```

```sh
uv run --locked python -m lca.run simple_stat --queries query.csv
uv run --locked python -m lca.run attn-simple-residual --checkpoint correction.pt --queries query.csv
```

The first command should show 1,000 title hits, 528 company hits and a statistical prediction near 1,376,859.04. The second needs weights. Without `--train` or `--checkpoint`, selecting a neural configuration only prints its architecture.

## Source reading order

| Step | Concept | Where to look |
|---|---|---|
| 1 | What varies between experiments | [config.py](lca/config.py) · `Experiment` and `EXPERIMENTS` |
| 2 | Separate labels, build one-hot maps and create tokens | [data.py](lca/data.py) · `read_queries`, `build_schema`, `encode`, `_pad` |
| 3 | Original packed samples and the fixed research sample | [data.py](lca/data.py) · `read_bitmaps`, `load_samples`, `sample_bitmaps` |
| 4 | Shared token encoders, attention, masked means and the head | [mscn.py](lca/models/mscn.py) · `mlp`, `masked_mean`, `MSCN.forward` |
| 5 | Base estimate and five features | [statistics.py](lca/statistics.py) · `catalog`, `statistical_estimate`, `base_cardinality` |
| 6 | Batched context and training-only standardization | [data.py](lca/data.py) · `statistics_batch`, `fit_normalizer`, `normalize` |
| 7 | Target, objective, prediction and checkpoint selection | [train.py](lca/train.py) · `targets`, `compute_loss`, `decode`, `train` |
| 8 | Rebuild the results and inspect the overlap filter | [report.py](lca/report.py) · `qerror`, `metrics`, `branch16`, `main_results`, `main` |
| 9 | Follow a live query or run the checks | [run.py](lca/run.py) · `bitmaps_for`, `evaluate`, `main` and [test_project.py](tests/test_project.py) |

## Oral defense rehearsal

- **Why use matched MSCN?** Its parameter count differs from attention by about 0.6%. It helps distinguish interaction modeling from extra capacity.
- **Why keep the two LogMSE controls?** They hold width, loss and training schedule fixed while the activation changes.
- **Does the model use the answer to calculate the correction?** Only the training target uses the true count. Inference needs the query, fixed samples, catalog and learned weights with their normalizer.
- **Why might the median worsen while the geometric mean improves?** A reduction in severe multiplicative misses can lower the average log error even when the middle query gets slightly worse.
- **What is the strongest defensible claim?** On this single-seed development comparison, the full correction model reduced geometric mean and P95 Q-error. The missing residual control and the empty-sample failures limit broader claims.

The baseline and data encoding follow Kipf et al., *Learned Cardinalities: Estimating Correlated Joins with Deep Learning*, CIDR 2019, as adapted in the [project repository](https://github.com/ArEl3wam/Learned-cardinality-attention). The original [MIT license](LICENSE) is retained.
