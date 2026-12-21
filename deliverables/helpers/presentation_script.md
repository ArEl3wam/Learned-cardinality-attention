# Presentation script (about 11 minutes)

Same text as the speaker notes in the .pptx. Slide 13 (end-to-end) can be dropped if time is short.

## Slide 1
[0:00-0:20, about 20 seconds]
Good morning, Professor. I'm presenting our project on attention-based pooling for learned cardinality estimation, with Omar.
The one-sentence question is this: when a database predicts how many rows a query returns, does letting the tables, joins and predicates of that query "talk to each other" fix the large errors that the standard learned model, MSCN, still makes?

## Slide 2
[0:20-0:40, about 20 seconds]
Here is the plan for the next eleven minutes. First the problem, then the baseline model and its weakness. Then our proposal, with the setup and why we made each design choice. Results take the most time, about three minutes. Then a short look at a test inside a real database, and a summary.
If we run short, the uncertainty slide is the one we can shorten.

## Slide 3
[0:40-1:40, about 60 seconds]
When a database runs a join query, the optimizer has to choose which tables to combine first. It decides using a guess of how many rows each intermediate result will have. That guess is the cardinality estimate.
If it is wrong, the plan can be wrong, and a one-second query can take an hour.
We measure error with the q-error: the larger of prediction over truth and truth over prediction. One is perfect, and over- and under-estimating count the same.
Look at the two examples. A guess of 150,000 against a true 191,935 is a q-error of 1.3, which is harmless. A guess of 45 for the same query is a q-error of about 4,300, and the optimizer would think the result is tiny. These two guesses are illustrative, but the true value is a real query.
That is why we look at the tail, the 95th and 99th percentile, not the average. PostgreSQL assumes columns are independent, and its published 95th-percentile error on JOB-light is 1,104.

## Slide 4
[1:40-2:40, about 60 seconds]
MSCN, from Kipf and colleagues in 2019, is the standard learned baseline. It reads a query as three sets: the tables, the joins and the predicates.
Each element goes through the same small neural network. Then each set is reduced to one vector by mean pooling, which is just an average. The three averages are concatenated, and a final network predicts the log of the cardinality. Tables also carry a 1,000-bit sample bitmap, which tells the model which sample rows pass that table's filters. It is a free selectivity signal.
It has about 658 thousand parameters and it works well on average.
The weakness is in the red box: every element is embedded on its own and then averaged. A predicate never sees the join that connects it to its table.

## Slide 5
[2:40-3:40, about 60 seconds]
Let me make that concrete with made-up numbers, just for illustration.
Take three predicates, each a two-number vector. Mean pooling gives each one a weight of one third, so the result is 0.47, 0.53, no matter which predicate is actually important for this query. With attention, the weights are learned and depend on the other elements, so the result could be 0.63, 0.37.
There is a second, subtler problem. The average of four similar join vectors looks the same as the average of two. Nothing in the pooled vector grows with the number of joins.
That matters because training queries have zero to two joins, and real queries have three or four.

## Slide 6
[3:40-4:40, about 60 seconds]
Our change is small and fits in one layer. We keep MSCN's per-element networks and its output head.
Step two: we add a learned type tag, so the model knows whether a token is a table, a predicate or a join.
Step three is the new part: all tokens of the query go into one sequence, and one Transformer layer lets every token attend to every other token. Now a predicate can look at its own join.
Then we split back into the three sets and use the same mean pooling and output head.
To be precise: the main model keeps mean pooling after the attention step. The literal learned-pooling version, called attn-pool, is one of our variants. We also tested attention among predicates only, depth, loss and the output ceiling.
Our three questions: does attention reduce the tail error, does it help most on 3 to 4 joins, and can an uncertainty estimate flag the worst predictions.

## Slide 7
[4:40-5:20, about 40 seconds]
We use the same data as the original MSCN paper: IMDb, six tables, 100,000 training queries with zero to two joins, plus three test sets. Synthetic is in-distribution. Scale has zero to four joins, so three and four joins are never seen in training. JOB-light has 70 realistic hand-written queries.
The right-hand box matters most. A bigger Transformer could win just by having more parameters, so we compare against an MSCN widened to the same size, about 1.19 million parameters. Both models use the same training recipe. And we ran 25 experiments with three seeds each, 75 runs in total, and report mean and standard deviation.

## Slide 8
[5:20-6:20, about 60 seconds]
Each row here is a decision backed by an experiment, not a default.
Attention across all three sets beat attention among predicates only: on four joins, 760 against 1,174.
We kept mean pooling after attention because learned pooling costs 67 percent more parameters and was worse on the synthetic set and on three and four joins of scale.
One layer is enough: two layers are on par and four layers overfit the zero-to-two-join data.
The matched-capacity baseline removes the "it just has more parameters" explanation.
The stable training recipe was needed: without it the Transformer's synthetic error is 10.35, with it 7.02. We gave the same recipe to MSCN so the comparison is fair.
And we stopped at 100 epochs, because 200 improved in-distribution accuracy but hurt JOB-light.

## Slide 9
[6:20-7:20, about 60 seconds]
This is the main result, against the capacity-matched MSCN, at the 95th percentile.
In distribution there is a small gain: 7.45 down to 7.02.
On queries with unseen join counts the gain is larger: 18 percent lower on three joins, and 28 percent lower on four joins, 1,056 down to 760.
Two honest points. First, the all-query scale number is unchanged, 192 against 193, so the improvement is concentrated in those three- and four-join queries. Second, on JOB-light attention is clearly worse, 349 against 100. I will come back to that.
The figure shows the curves only separate at three and four joins.

## Slide 10
[7:20-8:10, about 50 seconds]
The strongest attention results come when data is scarce. With only 25,000 training queries, the four-join error is three times lower, 437 against 1,297. Without sample bitmaps, it is 46 percent lower on four joins and 25 percent lower on the synthetic set.
Our reading is that without bitmaps the table token has no selectivity summary, and cross-set attention can rebuild part of it from the predicates on that table. We did not isolate that mechanism, so please treat it as an interpretation.
And the catch: on JOB-light the direction reverses in all three settings. For example, with no bitmaps attention is at 395 and MSCN at 99. The gains on scale do not transfer to the realistic workload.

## Slide 11
[8:10-9:10, about 60 seconds]
This is the failure we want to be upfront about. On JOB-light, all seven worst queries for our model are four-join queries, and every one is an under-prediction.
The worst, query 58, has 191,935 true rows and we predict between 25 and 100 depending on the seed, a mean q-error of 4,839.
The attention maps show the model locking onto one very selective predicate, 75 to 85 percent of the predicate attention, and ignoring the fan-out of the other joins. Training only had zero to two joins, where four or more selective predicates always meant a tiny result. And both models share a limit: the 47 scale queries above the training maximum of 460 million rows are under-predicted by everyone.
The caveat on the right matters: this explanation fits the maps and the fixes that shrink the tail, but we did not isolate it with a dedicated experiment, and JOB-light has only 70 queries.

## Slide 12
[9:10-9:40, about 30 seconds]
Our stretch goal was uncertainty, using MC-dropout: run the model 30 times with dropout on and measure the spread.
The number is the correlation between that spread and the real error. In distribution both models give a useful signal, attention more so. Abstaining on the 20 percent most uncertain synthetic queries cuts the attention model's 95th-percentile error from 7.01 to 3.87.
On the out-of-distribution scale set, MSCN is overconfident where it is wrong, minus 0.21, while attention stays positive. On JOB-light, neither has a usable signal, so we do not rely on it.

## Slide 13
[9:40-10:40, about 60 seconds]
q-error is only a proxy, so we tested whether better estimates give faster queries inside PostgreSQL. For each of the 70 JOB-light queries we listed every sub-join, 694 in total, got each model's estimate for each one, and gave them to PostgreSQL as row-count hints. We compare PostgreSQL's own estimates, MSCN, our attention model, and the true cardinalities as a reference.
The table shows total runtime relative to native PostgreSQL, over 69 queries; one query, q59 with 9.5 billion rows, timed out for every system, even with true cardinalities, so it is excluded.
Three points. First, on the 4-join queries every learned system is about 23 percent faster, better than the oracle's 18. Second, attention causes fewer harmful plan changes than MSCN: it is much slower than native on 3 to 4 queries, MSCN on 5 to 9. Third, attention is not measurably faster than MSCN: the totals are within noise.
Caveats: one seed, and the hints set join estimates only. When we inspected the slowdowns on q07 and q50, the estimates were accurate, and the oracle is also slower on q50, so those come from PostgreSQL's cost model, not from our estimates.

## Slide 14
[10:40-11:20, about 40 seconds]
To summarise. What worked: against a size-matched MSCN, attention lowers the 95th-percentile error by 18 and 28 percent on three- and four-join queries, gives up to three times lower error with 25,000 training queries, and keeps a useful uncertainty signal out of distribution.
What did not: it is worse on JOB-light, with severe four-join under-predictions, and every model under-predicts above the training maximum. The stable training recipe is essential.
Inside PostgreSQL, learned estimates make the 4-join queries about 23 percent faster, though attention is not measurably faster than MSCN.
Next steps: sum pooling or a join-count feature, training data with three and four joins labelled in PostgreSQL, attention restricted to foreign-key edges, and repeating the end-to-end test with several seeds and base-table hints.

## Slide 15
[No speaking time]
Leave this slide up only if asked about sources. The full report has the complete reference list, the detailed tables with standard deviations, and the reproduction commands.

## Slide 16
[Questions · prepared answers]
Q: Is the gain just from having more parameters? No. The baseline mscn-matched has 1.19 million parameters, the same as our model.
Q: Why is attention worse on JOB-light? Every worst query is a four-join under-prediction. Attention over-trusts one selective predicate, and training had at most two joins. This explanation is consistent with the attention maps and the fixes, but not isolated by a controlled experiment.
Q: How reliable are the numbers? Three seeds, mean and standard deviation. JOB-light has only 70 queries, 12 with four joins, so its numbers are noisy.
Q: Does it make queries faster? In PostgreSQL, learned estimates make the 4-join JOB-light queries about 23 percent faster. Attention is not measurably faster than MSCN; it makes fewer harmful plan changes (3 to 4 slower queries against 5 to 9). One seed, 69 queries, hints on joins only.
Q: Why were some plans slower with better estimates? On q07 and q50 the estimates were accurate, but PostgreSQL's cost model picked a slower hash or merge join. The oracle is also slower on q50.
Q: Why not replace mean pooling entirely? We did: attn-pool. It costs 67 percent more parameters and did not beat the main model on synthetic or scale, although it was better on JOB-light (223 against 349).
