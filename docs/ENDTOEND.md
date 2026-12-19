# End-to-End Test in PostgreSQL

Q-error is a proxy. This test injects our cardinality estimates into PostgreSQL and compares workload runtimes on the 70 JOB-light queries.

## Method

1. **Database.** PostgreSQL 16 + `pg_hint_plan` in a Podman container (`endtoend/pg/Dockerfile`), IMDb restored from the Join Order Benchmark PostgreSQL dump (Harvard Dataverse, DOI 10.7910/DVN/2QYZBT). Check: `python -m lca.endtoend.sanity_counts` reproduces all 70 true cardinalities of `workloads/job-light.csv` (0 mismatches).
2. **Sub-plans.** An optimizer needs every connected sub-join, not only the final result: 694 sub-plans for 70 queries (`lca.endtoend.subplans`). Their true cardinalities come from PostgreSQL (`lca.endtoend.truecards`).
3. **Estimates.** `lca.endtoend.predict` loads a checkpoint and estimates every sub-plan, reusing the per-table sample bitmaps in `workloads/job-light.bitmaps` (a bitmap depends only on its own table's predicates).
4. **Injection.** `lca.endtoend.run_pg` prepends `/*+ Rows(<tables> #<n>) */` hints and runs `EXPLAIN (ANALYZE)` three times per query and system (median reported), systems interleaved per query, JIT off, 120 s timeout.
5. **Summary.** `lca.endtoend.report` produces totals, bootstrap intervals, win/loss counts and plan changes (`endtoend/out/summary_job-light.json`).

Checkpoints are trained on Colab with `endtoend/colab_train.ipynb` (seed 1 of `mscn-stable`, `attn-stable`, `mscn-nobitmaps`, `attn-nobitmaps`, saved as `results/e2e-*`, git-ignored). The earlier 75 runs did not keep weights.

## Results (69 queries; q59 timed out for every system and is excluded)

| System | Total (s) | vs native | 95% interval | Faster | Slower | Plans changed |
|---|---:|---:|---|---:|---:|---:|
| PostgreSQL native | 495 | 1.000 | n/a | n/a | n/a | n/a |
| Oracle (true cardinalities) | 456 | 0.921 | 0.857-1.000 | 13 | 1 | 24 |
| `mscn-stable` | 478 | 0.966 | 0.856-1.124 | 14 | 9 | 36 |
| `attn-stable` | 447 | 0.903 | 0.837-0.985 | 12 | 4 | 29 |
| `mscn-nobitmaps` | 448 | 0.905 | 0.834-0.988 | 14 | 5 | 33 |
| `attn-nobitmaps` | 450 | 0.909 | 0.831-1.006 | 14 | 3 | 26 |

By join count, learned systems run the 4-join queries at 0.76-0.78 of native time (oracle 0.82) and are within a few percent of native on 1-3 joins. Attention minus MSCN in the total-time ratio: -0.063 (interval -0.17 to +0.003) for the stable pair, +0.003 (-0.04 to +0.06) for the no-bitmaps pair.

**Reading.** Learned estimates speed up the 4-join queries; attention causes fewer harmful plan changes than MSCN but is not measurably faster. Slowdowns on q07 and q50 are not estimation errors: the estimates were accurate, PostgreSQL's cost model chose a slower plan (the oracle is also slower on q50).

## Limitations

- `Rows()` hints need two or more tables, so single-table estimates stay PostgreSQL's own in every system.
- One seed, one workload, 69 queries; the totals are driven by a few queries.
- The checkpoints are retrained, so their JOB-light q-errors differ slightly from the reported seed 1.
- Models are trained on 0-2 joins and queried for up to 4-join sub-plans.

Raw measurements: `endtoend/out/runs_job-light.jsonl` (times and plans per query and system).
