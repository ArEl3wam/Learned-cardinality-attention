# Experiment plan

**Hypothesis.** Self-attention across a query's tables, joins and predicates lowers the tail q-error (95th/99th percentile) compared with MSCN's mean pooling, and the gain is largest on queries with **3 and 4 joins**, more than the 0 to 2 joins seen in training (the `scale` workload and JOB-light).

**Deadline:** final results by **Thursday 17 December 2026**. Every experiment runs with seeds 1, 2, 3.

## Who is who

| Letter | Person | Compute | Runs |
|---|---|---|---|
| A | Ahmed | local GPU (Windows) | phase 1 core, phase 2 budget, `attn-L2` |
| B | teammate 1 | local GPU or Colab | phase 3 attention design |
| C | teammate 2 | local GPU or Colab | phase 4 ablations, both side ideas |

Everyone runs attention, so everyone needs a GPU: a local NVIDIA card or a free Colab T4. The split is balanced by **GPU time**: one attention run counts as about 1 unit, MSCN about 0.2, 200 epochs double, 4 layers about 2.5, MC dropout about 1.2. That gives roughly 18 to 21 units per person with 3 seeds. If one person is much faster or slower, move experiments by changing `owner` in `experiments/experiments.toml`.

**Local GPU** (Windows PowerShell or Linux): `uv sync`, check `torch.cuda.is_available()`, then `uv run python -m lca.sweep --owner <letter> --cuda`. Results go to `results/` in your clone.

**Colab:** open [notebooks/colab.ipynb](../notebooks/colab.ipynb) in Colab (File, Open notebook, GitHub tab, or upload it), set your letter in the first cell and run top to bottom. Results go to Google Drive (`MyDrive/lca-results`), so a disconnect loses at most the run in progress; rerun the cells and finished runs are skipped. The last cell pushes your results to branch `runs/<letter>`. Free Colab gives a few hours per session and a daily GPU quota, so start long sessions early and expect to reconnect.

## Experiments

Run `uv run python -m lca.run --list` for the live list. "stable" training = gradient clipping 1.0 + 5-epoch learning-rate warm-up + shuffled batches (the original code never shuffles).

| Phase | Experiment | Owner | Question |
|---|---|---|---|
| 1 Core | `mscn` | A | Baseline exactly as in the paper |
| 1 | `attn` | A | Attention with the paper's training |
| 1 | `mscn-stable` | A | MSCN with stable training |
| 1 | `attn-stable` | A | **Main result**: attention vs `mscn-stable`, identical training |
| 2 Budget | `mscn-stable-e200` | A | Does MSCN gain from 200 epochs? |
| 2 | `attn-stable-e200` | A | Was attention undertrained at 100 epochs? |
| 3 Design | `attn-L2` | A | 2 encoder layers |
| 3 | `attn-L4` | B | 4 encoder layers (ALECE uses 4) |
| 3 | `attn-h1` | B | 1 head instead of 4 |
| 3 | `attn-drop0` | B | No dropout |
| 3 | `attn-predonly` | B | Attention only among predicates: is cross-set attention what helps? |
| 4 Ablation | `mscn-nobitmaps` / `attn-nobitmaps` | C | Without sample bitmaps |
| 4 | `mscn-q25k`, `mscn-q50k` / `attn-q25k`, `attn-q50k` | C | Less training data |
| S1 Tail loss | `mscn-tail` / `attn-tail` | C | Training on mean + worst 10% of q-errors: does the tail drop, at what cost to the median? |
| S1 | `mscn-logmse` / `attn-logmse` | C | Plain log-space MSE instead of q-error loss |
| S2 Uncertainty | `mscn-mc` / `attn-mc` | C | Does MC-dropout uncertainty predict large errors? Tail when abstaining on the 5/10/20% most uncertain queries |

Run counts with 3 seeds: **A** 7 experiments (21 runs, `mscn` seed 1 already done), **B** 4 attention experiments (12 runs, heavier models), **C** 12 experiments (36 runs, half of them quick MSCN runs).

## Four-day schedule

| Day | A (local GPU) | B (GPU or Colab) | C (GPU or Colab) |
|---|---|---|---|
| **Mon 14 Dec** | Setup, smoke test, note the time of one attention run. `sweep --owner A --phase 1` | Setup, smoke test. `sweep --owner B` (start with `attn-L4`, the slowest) | Setup, smoke test. `sweep --owner C --phase 4` |
| **Tue 15 Dec** | Push phase 1. `sweep --owner A --phase 2 3` | Continue `sweep --owner B`, push daily | `sweep --owner C --phase S1` |
| **Wed 16 Dec** | Rerun anything missing; take over leftovers from B or C | Finish; start the q-error-by-joins figure from the JSON files | `sweep --owner C --phase S2`; uncertainty and tail-loss analysis |
| **Thu 17 Dec** | Freeze results at noon. `lca.summarize`, main tables, write-up, presentation | Figures: q-error by join count, loss curves | Side-idea write-up |

The sweep runs seed 1 of every experiment before any seed 2, so if time runs out you still have a complete first comparison.

**Checkpoint, end of Monday:** look at `attn-stable` vs `mscn-stable` (and `attn` vs `mscn`) with `lca.summarize`. If the original training turns out clearly better for attention too, switch the base of phases 3 and 4 by changing `extends = "stable"` in `[experiments.attn-base]` and `[experiments.mscn-base]`, but only before anyone has results for them.

## Figures and tables for the report

1. Main table: `mscn`, `mscn-stable`, `attn`, `attn-stable`, best attention design. Median / 95th / 99th / max on synthetic, scale, JOB-light, mean ± std over 3 seeds, next to the paper's numbers (docs/WORKLOADS.md).
2. **95th percentile by number of joins** on `scale` (0 to 4 joins), one line per model. This is the plot that tests the hypothesis.
3. Training loss curves (`loss` in each JSON), MSCN vs attention.
4. Design ablation table (phase 3) and data/bitmap ablations (phase 4).
5. Side ideas: tail-loss trade-off (median vs 95th), uncertainty Spearman and "keep x% most certain" table.
6. Model size and training time (`params`, `train_seconds`).

## Pull requests

Each person works on `runs/<letter>` and opens a PR to `main` daily with only `results/<experiment>/seed*.json` (and any new `experiments.toml` entry they own). Results never overlap, so these merge cleanly. Colab users push with the notebook's last cell. Teammates need to be added as collaborators on the GitHub repository first.
