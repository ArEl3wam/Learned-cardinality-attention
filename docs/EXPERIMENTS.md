# Experiment plan

**Hypothesis.** Self-attention across a query's tables, joins and predicates lowers the tail q-error (95th/99th percentile) compared with MSCN's mean pooling, and the gain is largest on queries with **3 and 4 joins**, more than the 0 to 2 joins seen in training (the `scale` workload and JOB-light).

**Deadline:** final results by **Thursday 17 December 2026**. Every experiment runs with seeds 1, 2, 3.

## Who is who

| Letter | Person | Compute | Runs mainly |
|---|---|---|---|
| A | Ahmed | GPU | attention, core and design |
| B | teammate 1 | any CPU is enough | all MSCN runs (about 8 to 10 min each on 4 CPU cores) |
| C | teammate 2 | needs a GPU (for example free Colab T4) | attention variants and side ideas |

Attention takes about 60 min per run on a 4-core CPU, so A and C need a GPU. If C has no GPU, swap: C takes B's MSCN list and side-idea analysis, and A and B share the attention list. Change `owner` in `experiments/experiments.toml` to match.

## Experiments

Run `uv run python -m lca.run --list` for the live list. "stable" training = gradient clipping 1.0 + 5-epoch learning-rate warm-up + shuffled batches (the original code never shuffles).

| Phase | Experiment | Owner | Question |
|---|---|---|---|
| 1 Core | `mscn` | B | Baseline exactly as in the paper |
| 1 | `attn` | A | Attention with the paper's training |
| 1 | `mscn-stable` | B | MSCN with stable training |
| 1 | `attn-stable` | A | **Main result**: attention vs `mscn-stable`, identical training |
| 2 Budget | `mscn-stable-e200` | B | Does MSCN gain from 200 epochs? |
| 2 | `attn-stable-e200` | A | Was attention undertrained at 100 epochs? |
| 3 Design | `attn-L2`, `attn-L4` | A | 2 or 4 encoder layers |
| 3 | `attn-h1` | C | 1 head instead of 4 |
| 3 | `attn-drop0` | C | No dropout |
| 3 | `attn-predonly` | C | Attention only among predicates: is cross-set attention what helps? |
| 4 Ablation | `mscn-nobitmaps` / `attn-nobitmaps` | B / A | Without sample bitmaps |
| 4 | `mscn-q25k`, `mscn-q50k` / `attn-q25k`, `attn-q50k` | B / C | Less training data |
| S1 Tail loss | `mscn-tail` / `attn-tail` | B / C | Training on mean + worst 10% of q-errors: does the tail drop, at what cost to the median? |
| S1 | `mscn-logmse` / `attn-logmse` | B / C | Plain log-space MSE instead of q-error loss |
| S2 Uncertainty | `mscn-mc` / `attn-mc` | B / C | Does MC-dropout uncertainty predict large errors? Tail when abstaining on the 5/10/20% most uncertain queries |

Run counts with 3 seeds: **A** 7 attention experiments (21 runs, the 200-epoch one counts double), **B** 9 MSCN experiments (27 runs, about 4 to 5 hours of CPU), **C** 8 attention experiments (24 runs).

## Four-day schedule

| Day | A (GPU) | B (CPU) | C (GPU / Colab) |
|---|---|---|---|
| **Mon 14 Dec** | Setup, smoke test, time one attention run. `sweep --owner A --phase 1` | Setup, smoke test. `sweep --owner B --phase 1 2` | Setup (Colab notes below), smoke test. `sweep --owner C --phase 3` |
| **Tue 15 Dec** | Push phase 1. `sweep --owner A --phase 2 3` | `sweep --owner B --phase 4 S1` | `sweep --owner C --phase 4` |
| **Wed 16 Dec** | `sweep --owner A --phase 4`, then rerun anything missing | `sweep --owner B --phase S2`, start the analysis notebook from the JSON files | `sweep --owner C --phase S1 S2` |
| **Thu 17 Dec** | Freeze results at noon. `lca.summarize`, figures, write-up, presentation | Figures: q-error by join count, loss curves | Uncertainty and tail-loss analysis write-up |

**Checkpoint, end of Monday:** look at `attn-stable` vs `mscn-stable` (and `attn` vs `mscn`) with `lca.summarize`. If the original training turns out clearly better for attention too, switch the base of phases 3 and 4 by changing `extends = "stable"` in `[experiments.attn-base]` and `[experiments.mscn-base]`, but only before anyone has results for them.

## Figures and tables for the report

1. Main table: `mscn`, `mscn-stable`, `attn`, `attn-stable`, best attention design. Median / 95th / 99th / max on synthetic, scale, JOB-light, mean ± std over 3 seeds, next to the paper's numbers (docs/WORKLOADS.md).
2. **95th percentile by number of joins** on `scale` (0 to 4 joins), one line per model. This is the plot that tests the hypothesis.
3. Training loss curves (`loss` in each JSON), MSCN vs attention.
4. Design ablation table (phase 3) and data/bitmap ablations (phase 4).
5. Side ideas: tail-loss trade-off (median vs 95th), uncertainty Spearman and "keep x% most certain" table.
6. Model size and training time (`params`, `train_seconds`).

## Pull requests

Each person works on `runs/<letter>` and opens a PR to `main` daily with only `results/<experiment>/seed*.json` (and any new `experiments.toml` entry they own). Results never overlap, so these merge cleanly.

## Running on Colab (C)

The repository is private, so Colab needs a GitHub token with read access to it (GitHub, Settings, Developer settings, Fine-grained tokens). In a Colab cell with the T4 GPU runtime:

```python
import getpass, os
token = getpass.getpass("GitHub token: ")
!git clone https://{token}@github.com/ArEl3wam/learned-cardinality-attention
%cd learned-cardinality-attention
!pip install -q numpy        # Colab already has a CUDA build of torch
!python -m lca.sweep --owner C --phase 3 --cuda
```

Colab sessions end after a few hours. Finished runs are kept as JSON files, so copy `results/` to Google Drive (or commit and push) before the session ends, and rerun the same command later to continue.
