# Known Problems, Explained Simply

This file explains the six problems that affect how far our results can be trusted. Each section says what the problem is in plain words, gives a small example, says why it matters, and says what we already did and what is left. A short code-level version is in section 8 of [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md), and the full numbers are in [ANALYSIS.md](ANALYSIS.md).

## Words used in this file

- **Cardinality**: the number of rows a query returns. The database has to guess it before running the query.
- **Q-error**: how far off a guess is, as a ratio. Guessing 100 when the answer is 1,000 is a q-error of 10. Guessing 10,000 when the answer is 1,000 is also 10. A perfect guess is 1.
- **p95**: the 95th percentile. If we sort all the errors from smallest to largest, p95 is the error that 95 percent of the queries stay below. It tells us how bad the bad cases are.
- **Join**: combining two tables. A query with 4 joins combines 5 tables.
- **Training data**: the 100,000 example queries (with 0, 1 or 2 joins) the model learns from.
- **Test workloads**: queries the model has not learned from. `synthetic` looks like the training data, `scale` has queries with up to 4 joins, and JOB-light has 70 realistic hand-written queries.
- **Seed**: the starting dice roll of a training run. Two runs with different seeds are like two students who studied the same book in a different order. We use 3 seeds per experiment.
- **MSCN and attention**: the baseline model and our proposed model.

## Overview

| # | Problem | In one sentence | How much it matters |
|---|---|---|---|
| 1 | The answer ceiling | The models cannot say a number bigger than the biggest answer they saw in training | High, it shapes the 3 and 4 join results |
| 2 | Dropout placement | The two models get the same "difficulty setting" in different places | Medium, it can tilt the comparison |
| 3 | JOB-light is tiny | 70 queries is too few to rank models, and reruns move the numbers a lot | High for any JOB-light claim |
| 4 | Choosing the best version | We pick the best saved version using easy questions but report on hard ones | Medium |
| 5 | Figure 5 examples | The heatmap figure shows hand-picked extremes | Low, a presentation issue |
| 6 | Hints in PostgreSQL | We can only correct part of PostgreSQL's guesses | Medium for the end-to-end test |

---

## 1. The answer ceiling

### What it is

Our models do not output the row count directly. They output a number between 0 and 1 on a slider. Zero means "the smallest answer seen in training" and 1 means "the largest answer seen in training". The final row count is read off this slider.

The largest answer in the training data is 460,456,073 rows. So even if the model is completely sure, the biggest number it can ever say is about 460 million.

### Example

Take JOB-light query 59. Its true answer is 9,537,310,863 rows, about 9.5 billion. The model's slider cannot go past 460 million. Even a perfect "I think it is huge" would still be a guess at least 20 times too low.

This is not a rare case. In the `scale` workload, 47 of the 500 queries (9.4 percent) have answers above 460 million, some by up to 1,008 times. In JOB-light, 5 of 70 do.

### What the numbers show

We split the `scale` queries into those inside and those above the training range, and looked at p95 error:

| Model | Inside the range (453 queries) | Above the range (47 queries) |
|---|---:|---:|
| `mscn-stable` | 18.8 | 1,488 |
| `attn-stable` | 17.5 | 974 |

Inside the range the error is small, around 15 to 19 for the main models. Above the range it jumps to around a thousand. So almost the whole "bad tail" in the `scale` results comes from queries that no model was allowed to answer correctly.

### Why removing the ceiling does not fully fix it

We tried a version without the slider (`unbounded`). It still did not predict above 460 million. The reason is how the models read a query. They turn each table, join and filter into a small summary, and then take the **average** of the summaries.

An average hides how many things there are. The average of 5 and 5 is 5. The average of 5, 5, 5 and 5 is also 5. In the same way, a query with 4 similar joins looks almost the same to the model as one with 2 joins, even though 4 joins can multiply the answer far more. Nothing in the model grows when more joins are added, so it has no natural way to say "this one is much bigger".

### Why it matters

The headline result "attention is 28 percent better on 4-join queries" is partly a measurement of how both models struggle with the ceiling. If the ceiling were removed, the ranking between the two models could change. In our runs, removing the sigmoid helped attention and hurt MSCN, so the choice itself changes who looks better.

### What we did and what is left

- Done: `python -m lca.summarize` now prints the inside-range and above-range tables, and the docs and report state the limitation.
- Left: change the model so its output can grow with the number of joins, for example by giving it the join count as an extra input, or by adding up the summaries instead of averaging them. This needs retraining (about 3 experiments x 3 seeds).
- Expect: the inside-range numbers should barely move. The above-range numbers may improve, but the training data contains no 3 or 4 join queries, so the model has never seen what a large join count looks like. A reliable fix probably also needs training queries with 3 and 4 joins.

---

## 2. Dropout placement

### What it is

Dropout is a trick used during training. At each step, a random part of the model is switched off, so the model cannot lean too heavily on any single part. Think of a team where a few random members stay home each day, so everyone has to learn to do a bit of everyone's job.

The strength is set by a rate. We use 0.1 for both models, which means roughly 1 in 10 parts is switched off at a time. The rate is the same, but **where** it is applied is different:

- MSCN applies dropout in the first stage, to the summary of every single table, join and filter.
- The attention model does not apply it in that first stage. It applies it later, inside the attention step and at the final answer stage.

### Example

Two teachers both say "I will give students a hard exam 10 percent of the time". One does it in the first week of the course and the other in the last week. Both say "10 percent", but the students experience different things. Comparing the two classes tells us about the teachers' choices as well as the students.

### Why it matters

1. **Accuracy comparison.** Dropout acts like a mild brake that prevents memorizing. If one model gets the brake in more places, it may generalize a little better or a little worse for a reason that has nothing to do with attention.
2. **Uncertainty comparison.** We also used dropout to measure how unsure a model is: switch dropout on, ask the same question 30 times, and look at how much the answers change. A big spread means "unsure". If the noise is injected in different places, the spreads are not directly comparable. Our finding that attention's uncertainty is more useful on `scale` (+0.21 against -0.21) mixes the effect of architecture and the effect of where the noise is.

### What we did and what is left

- Done: the docs, the config descriptions and the report now say "same rate, different placement" and call the uncertainty comparison indicative.
- Left: add dropout to the attention model's first stage so both models match (three one-line changes), then rerun all 14 attention experiments with 3 seeds.
- Expect: accuracy numbers probably change by less than the normal seed-to-seed spread, because the rate is the same. The uncertainty numbers are the most likely to change, in either direction. If the 3 and 4 join gain survives, the main claim becomes stronger.

---

## 3. JOB-light is too small and too unstable

### What it is

JOB-light has 70 queries, and only 12 of them have 4 joins. When we look at the 95th percentile of 70 errors, we are really looking at the 3 or 4 worst queries. A handful of queries decides the whole number.

On top of that, training is not perfectly repeatable. Even with the same seed, running on a different computer gave a different model.

### Example

Imagine grading a class using only the 3 worst exam answers. Now let the same class retake the exam on another day. The three worst answers will be different, and so will the grade.

This is exactly what we saw. We trained the same four models again with the same seed on a different GPU:

| Model (seed 1) | p95 before | p95 after retraining |
|---|---:|---:|
| `mscn-stable` | 119.8 | 82.5 |
| `attn-stable` | 505.0 | 319.3 |
| `mscn-nobitmaps` | 103.1 | 60.7 |
| `attn-nobitmaps` | 388.7 | 159.8 |

Every number moved by between 31 and 59 percent, with no change to the method at all.

A single query shows it even better. For query 58 the same attention model, trained with three seeds, gave errors of 7,677, 4,921 and 1,919. That is a factor of 4 between runs of the same model.

### Why it matters

When we say "attention is worse than MSCN on JOB-light (349 against 100)", the direction is believable because it is large and shows up in many settings. But a claim like "model A is 20 percent better than model B on JOB-light" cannot be trusted, because the same model can move by more than that on its own.

There is a second finding hidden here. When we look only at the JOB-light queries inside the training range, MSCN is still better (p95 about 50 against 79 for attention). So the JOB-light gap is not only caused by the ceiling in problem 1.

### What we did and what is left

- Done: the report and docs describe JOB-light as a small sanity check with a large spread, and we lean on the 500-query `scale` workload for conclusions.
- Left: run 5 to 10 seeds for the models we want to compare on JOB-light.
- Expect: averages should stay near the current values, with narrower error bars. Attention should still be worse than MSCN there. The point is a trustworthy interval, not a changed conclusion.

---

## 4. Choosing the best saved version

### What it is

While a model trains, it goes through the training data many times. Each pass is called an epoch. We save the version of the model from the best epoch and use that one at the end. "Best" is decided by a quiz: the model answers 10,000 queries that were held back, and the epoch with the lowest average error wins.

The problem is that the quiz questions are easy ones. They have 0, 1 or 2 joins, the same as the training data. But the claims we make are about harder questions with 3 and 4 joins. We pick the winner using one skill and report it on another.

### Example

A student takes 200 practice rounds. We keep the round with the best score on easy quizzes. Then we test the student on a hard exam. The round that is best on easy quizzes is not necessarily best on the hard exam.

Our 200-epoch experiment shows exactly this for the attention model:

| | 100 epochs | 200 epochs |
|---|---:|---:|
| Easy questions (`synthetic` p95) | 7.02 | 6.82 (better) |
| 4-join questions (`scale` p95) | 760 | 814 (worse) |
| JOB-light p95 | 349 | 471 (worse) |

More training made the model better at what the quiz measures, and worse at what we care about.

There is a smaller related issue: our "stable" training recipe changed many things at once (gradient clipping, learning-rate warm-up, a decay schedule, shuffling, picking the best epoch). We know the whole bundle helps, but we did not test which parts matter.

### Why it matters

Our results may be slightly different from what we would get if we picked the version in a way that matches the goal. The comparison is still fair between the two models, because both use the same rule. The risk is that the rule is not ideal for either of them.

### What we did and what is left

- Done: stated as a limitation in the docs and the report.
- Left: build a validation set with 3 and 4 join queries (labelled by running them in PostgreSQL) and choose the best epoch on it, or train for a fixed number of epochs and skip the choice.
- Expect: for several runs a different epoch would be picked. Attention may improve on 3 and 4 joins, because the 200-epoch result suggests earlier stopping can help there. But if we choose using `scale` queries, `scale` can no longer be called a clean test, and only JOB-light stays untouched. This would be effectively a full rerun of the experiments.

---

## 5. Figure 5 shows hand-picked examples

### What it is

Figure 5 is a heatmap that shows which parts of a query the attention model looks at. It has two example queries:

- A **success**: the 4-join query where attention beats MSCN by the biggest margin.
- A **failure**: JOB-light query 58, which we know is the worst.

### Example

If a restaurant's website only shows its best dish and its worst dish, you learn something about the extremes but nothing about a normal meal. In the success example attention's error is 1.8 against 47 for MSCN. That is the best case, not the typical case.

### Why it matters

It is fine to show extremes to explain a mechanism, as long as the text says they are extremes. The risk is that a reader thinks they are typical. The figure also needs a saved model file (`seed1.pt`) that is not stored in the repository. A model retrained from scratch gives a slightly different picture, because of the repeatability issue in problem 3.

### What we did and what is left

- Done: a comment in `analyze.py` says both examples are extremes and gives the command to regenerate the saved model.
- Left: add a third, typical example (a query near the median error), and say in the report text that the other two were chosen.
- Rerun: none of the experiments. At most one training run of about 10 minutes.

---

## 6. We can only correct part of PostgreSQL's guesses

### What it is

For the end-to-end test we wanted PostgreSQL to use our estimates instead of its own. The tool we used, `pg_hint_plan`, lets us tell the optimizer "this join will return N rows". It does **not** let us say "this one table, after its filter, will return N rows".

Without the hook, the optimizer keeps its own guesses for every single-table filter, and only uses ours for joins of two or more tables.

### Example

Query: titles produced after 2004 that have a given company and keyword.

- "How many titles were produced after 2004?" is a single-table guess. PostgreSQL answers this itself, even in the runs labelled with our model.
- "How many rows come out when the title table is joined with the company table?" is a join guess. This one we replace.

The sample bitmaps, which are the model's strongest source of information, are about single tables. So the runs with our models still used PostgreSQL's own numbers for that first step.

### What the test showed

The 4-join queries ran about 23 percent faster with learned estimates, compared with 18 percent for the oracle (true values). Attention caused fewer harmful plan changes than MSCN (3 to 4 slower queries against 5 to 9), but the totals were too close to say attention is faster than MSCN. The result rests on one seed and 69 queries. Query 59 timed out for every system, including the oracle, and is left out.

### Why it matters

The test understates what a full replacement might do, especially for the models that use bitmaps. And because of the small sample, the small differences between our model and MSCN should not be treated as proven.

### What we did and what is left

- Done: these limits are written in the report (section 9.4), in `docs/ENDTOEND.md` and on the deck's end-to-end slide.
- Left: patch the optimizer so it reads every estimate, including single-table ones, from a file. Also retrain the four checkpoints for more seeds on Colab, and give query 59 a longer timeout.
- Expect: the 4-join speedup should persist, because even the oracle gives 18 percent. The bitmap models are the most likely to gain from injecting single-table estimates. More seeds would narrow the intervals that currently overlap 1.0 for MSCN. Whether attention becomes measurably faster than MSCN is an open question.

---

## How to read the results with these problems in mind

1. Trust the `scale` workload (500 queries, 3 seeds) more than JOB-light (70 queries).
2. Read the 3 and 4 join results together with the inside-range and above-range split, because the ceiling dominates the tail.
3. Treat the uncertainty comparison as a hint, not a result, until the dropout placement is aligned.
4. Treat the end-to-end result as "learned estimates can speed up 4-join queries", not as "attention is faster than MSCN".

## Which fixes need retraining

| Problem | Needs a retrain? | Size |
|---|---|---|
| 1. Ceiling | Yes, for the real fix | About 3 experiments x 3 seeds |
| 2. Dropout | Yes, for the real fix | 14 attention experiments x 3 seeds |
| 3. JOB-light | Only for extra seeds | The added seeds |
| 4. Best version | Yes, for the real fix | Effectively all experiments |
| 5. Figure 5 | No | One optional run of about 10 minutes |
| 6. Hints | Only the end-to-end stage | New checkpoints for extra seeds, and the timing run |

If time allows, the most informative single step is one combined retrain of `mscn-base`, `mscn-matched` and `attn-stable` with the dropout aligned, optionally with the join-count input from problem 1. That is about 9 to 18 training runs and it tests the two issues most likely to change the headline result.
