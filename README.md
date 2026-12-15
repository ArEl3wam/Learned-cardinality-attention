# Learned cardinality estimation with attention

Course project (Neural Networks). We take **MSCN** (Kipf et al., "Learned Cardinalities: Estimating Correlated Joins with Deep Learning", CIDR 2019) and add **cross-element self-attention across the tables, joins and predicates of a query** before per-set pooling (and also test replacing per-set mean pooling with learned attention pooling in `attn-pool`). The question: does letting the query's elements interact reduce the tail of the q-error compared with width-matched and parameter-matched MSCN baselines, especially on queries with more joins than seen in training?

Side ideas: a log-q-error CVaR tail-aware training loss + removing the `sigmoid` output ceiling (Phase S1), and optional MC-dropout uncertainty (Phase S2).

- Experiment plan and who runs what: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
- What the data and test workloads are: [docs/WORKLOADS.md](docs/WORKLOADS.md)
- Complete 75-run analysis, figures, attention heatmaps & error diagnosis: [docs/ANALYSIS.md](docs/ANALYSIS.md)

## Setup (Windows or Linux, uv, Python 3.12)

```bash
git clone https://github.com/ArEl3wam/Learned-cardinality-attention
cd learned-cardinality-attention
uv sync                      # creates .venv with torch + numpy
```

`pyproject.toml` pulls the CUDA 12.6 build of PyTorch on Windows (it also runs on CPU-only machines) and the normal PyPI build on Linux, which includes CUDA. Check that the GPU is visible:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Running experiments

Every experiment has a name in [experiments/experiments.toml](experiments/experiments.toml).

```bash
uv run python -m lca.run --list                              # all experiments, phase, owner
uv run python -m lca.run attn-stable --seeds 1 2 3 --cuda    # one experiment, 3 seeds
uv run python -m lca.sweep --owner A --phase 1 --cuda        # everything assigned to you in phase 1
uv run python -m lca.sweep --owner B --dry-run               # show what would run
uv run python -m lca.summarize                               # build results/SUMMARY.md from all JSON files
```

**On Colab:** open [notebooks/colab.ipynb](notebooks/colab.ipynb), set your letter and run it top to bottom. It clones the repo, checks the GPU, writes results to Google Drive so a disconnect loses nothing, and pushes them to your branch.

**Results somewhere else:** set the environment variable `LCA_RESULTS` to a folder and `run`, `sweep` and `summarize` all use it.

Quick smoke test (about 30 seconds, saved under `results/_test-*`, which git ignores):

```bash
uv run python -m lca.run attn-stable --seeds 1 --set queries=3000 epochs=2 --as _test-attn
```

Each run trains once and evaluates on the training set, the validation set and all three workloads, overall and per number of joins. It writes **one JSON file per experiment and seed**: `results/<experiment>/seed<N>.json`. The file has the config, git commit, device, training time, the loss curve, the q-error statistics, and per-query q-errors and predictions, so any later analysis can be done from the JSON files alone. Finished runs are skipped, so a sweep can be stopped and restarted.

## Team rules

1. **One experiment = one name in `experiments.toml`.** Never change the config of an experiment that already has results. Add a new entry instead.
2. **Fair comparisons:** an attention experiment and its MSCN partner share identical training and dropout (`attn-stable` vs `mscn-stable`), plus `mscn-matched` matches `attn-stable`'s parameter count (~1.19M).
3. **Only commit your own result files.** Work on your own branch (`runs/<your-letter>`), commit `results/<experiment>/seed*.json`, and open a pull request to `main` at least once a day. `SUMMARY.md` is generated locally and not committed, so there are no merge conflicts.
4. **Seeds 1, 2, 3** for every experiment. Report mean ± standard deviation.
5. Trying something new? `--set key=value --as trial-<name>` for a throwaway run (ignored by git). If it is worth keeping, add it to `experiments.toml` and run it properly.

## Code layout

```
lca/
  run.py          train + evaluate one experiment, write the JSON
  sweep.py        run many experiments filtered by owner/phase
notebooks/colab.ipynb   the same workflow on Colab, results kept on Google Drive
  summarize.py    all JSON files -> results/SUMMARY.md and summary.csv
  analyze.py      all JSON files + .pt checkpoints -> figures/*.{png,pdf} and docs/ANALYSIS.md
  config.py       reads experiments/experiments.toml
  models/mscn.py        the MSCN baseline (same architecture as the original SetConv)
  models/attention.py   our attention model
  losses.py       qerror (paper), logmse, tail
  evaluate.py     q-error statistics, MC-dropout uncertainty report
  data.py, util.py      data loading and encoding from the original repository (Python 3 fix applied)
data/             100,000 training queries with true cardinalities + sample bitmaps (from the original repository)
workloads/        synthetic, scale and job-light test queries (from the original repository)
experiments/      experiments.toml: every experiment, its phase, owner and question
results/          one folder per experiment, one JSON per seed
docs/             plan and data notes
```

To add a model: write a class in `lca/models/`, add it to `MODELS` in `lca/models/__init__.py`, and reference it with `model = "<name>"` in an experiment.

## Credit and license

The data, data loading code (`lca/data.py`, `lca/util.py`) and the MSCN architecture come from [andreaskipf/learnedcardinalities](https://github.com/andreaskipf/learnedcardinalities), MIT license, Copyright (c) 2019 Andreas Kipf. See [LICENSE](LICENSE). Everything else is our work for the course project.
