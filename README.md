# Learned Cardinality Estimation with Attention

Course project (Neural Networks). We extend **MSCN** (Kipf et al., CIDR 2019) with **cross-element Transformer self-attention** across a query's tables, joins, and predicates before per-set pooling (plus ablations on depth, predicate-only attention, learned attention pooling, loss functions, removing the `sigmoid` output ceiling, and MC-dropout uncertainty).

- Experiment definitions & design: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
- Data and test workloads: [docs/WORKLOADS.md](docs/WORKLOADS.md)
- Full 75-run analysis & figures: [docs/ANALYSIS.md](docs/ANALYSIS.md)
- End-to-end test in PostgreSQL (estimates injected into the optimizer): [docs/ENDTOEND.md](docs/ENDTOEND.md)

## Setup

```bash
uv sync
```

`pyproject.toml` installs PyTorch with CUDA 12.6 on Windows (or standard CUDA PyPI wheel on Linux). GPU is used automatically when available.

## Usage

```bash
uv run python -m lca.run --list                                        # list experiments
uv run python -m lca.run attn-stable --seeds 1 2 3                     # run an experiment
uv run python -m lca.run attn-stable --seeds 1 --set queries=3000 epochs=2 --as _test  # quick smoke test
uv run python -m lca.summarize                                         # results/*.json -> SUMMARY.md & summary.csv
uv run python -m lca.analyze                                           # results/*.json + seed1.pt -> figures/
```

Finished `results/<experiment>/seed<N>.json` runs are skipped unless `--force` is passed.

## Code layout

```
lca/
  config.py             reads experiments/experiments.toml and shared paths
  data.py               query & bitmap loading, schema/encoding, and TensorDataset creation
  losses.py             qerror, logmse, and log-q-error CVaR tail loss
  evaluate.py           q-error statistics and MC-dropout uncertainty metrics
  run.py                train + evaluate one experiment, write results/<exp>/seed<N>.json
  summarize.py          aggregate result JSONs into results/SUMMARY.md and summary.csv
  analyze.py            generate figures/fig1..6.{png,pdf}
  models/
    __init__.py         model registry (mscn, attn)
    mscn.py             MSCN baseline
    attention.py        AttentionMSCN (self-attention + optional PMA pooling + attention extraction)
experiments/experiments.toml   all 25 experiment configs
data/                   100k IMDb training queries + sample bitmaps
workloads/              synthetic, scale, and job-light test workloads
results/                75 finished run JSONs (25 experiments × 3 seeds)
figures/                generated plots (PNG + PDF)
docs/                   experiment summary, workload notes, and analysis report
lca/endtoend/           end-to-end PostgreSQL pipeline (sub-plans, predictions, hints, timing, report)
endtoend/               PostgreSQL Dockerfile, Colab training notebook, measured outputs (endtoend/out)
deliverables/           project report (PDF), presentation (PPTX), and the scripts that build them (helpers/)
```

## Credit and license

The data, encoding logic (`lca/data.py`), and MSCN baseline come from [andreaskipf/learnedcardinalities](https://github.com/andreaskipf/learnedcardinalities) (MIT license, Copyright (c) 2019 Andreas Kipf). See [LICENSE](LICENSE).
