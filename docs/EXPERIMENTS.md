# Experiment plan

**Hypothesis.** Adding cross-element **self-attention** across a query's tables, joins and predicates before per-set pooling lowers the tail q-error (95th/99th percentile) compared with MSCN (both width-matched and parameter-matched), and the gain is largest on queries with **3 and 4 joins**, more than the 0 to 2 joins seen in training (the `scale` workload and JOB-light).

**Deadline:** final results by **Thursday 17 December 2026**. Every experiment runs with seeds 1, 2, 3.

## Who is who

| Letter | Person | Compute | Runs |
|---|---|---|---|
| A | Ahmed | local GPU (Windows) | phase 1 core (incl. `mscn-matched`), phase 2 budget |
| B | teammate 1 | local GPU or Colab | phase 3 attention design (`L2`, `L4`, `predonly`, `pool`) |
| C | teammate 2 | local GPU or Colab | phase 4 ablations, phase S1 loss/ceiling (S2 MC-dropout as stretch) |

Everyone runs attention, so everyone needs a GPU: a local NVIDIA card or a free Colab T4. If one person is much faster or slower, move experiments by changing `owner` in `experiments/experiments.toml`.

**Local GPU** (Windows PowerShell or Linux): `uv sync`, check `torch.cuda.is_available()`, then `uv run python -m lca.sweep --owner <letter> --cuda`. Results go to `results/` in your clone.

**Colab:** open [notebooks/colab.ipynb](../notebooks/colab.ipynb) in Colab (File, Open notebook, GitHub tab, or upload it), set your letter in the first cell and run top to bottom. Results go to Google Drive (`MyDrive/lca-results`), so a disconnect loses at most the run in progress; rerun the cells and finished runs are skipped. The last cell pushes your results to branch `runs/<letter>`. Free Colab gives a few hours per session and a daily GPU quota, so start long sessions early and expect to reconnect.

## Experiments

Run `uv run python -m lca.run --list` for the live list.

**"stable" training** = gradient clipping 1.0 + 5-epoch linear warm-up + cosine LR decay (to 1% of base LR) + shuffled batches + best validation checkpoint restoration (by validation geometric-mean q-error). Both `mscn-base` and `attn-base` use `dropout = 0.1`, and `attn-base` uses Pre-LN (`norm_first = true`) and saves local `.pt` checkpoints (git-ignored) so attention maps can be plotted for the report.

| Phase | Experiment | Owner | Question |
|---|---|---|---|
| 1 Core | `mscn` | A | Paper baseline (658k params, original training, no dropout) |
| 1 | `attn` | A | Attention with the paper's original training |
| 1 | `mscn-stable` | A | MSCN (658k params) with stable training + `dropout=0.1` |
| 1 | `mscn-matched` | A | **Capacity control**: wider MSCN (`hid=368`, ~1.19M params) matching `attn-stable` params, dropout & training |
| 1 | `attn-stable` | A | **Main result**: attention (~1.19M params) vs `mscn-matched`, `mscn-stable`, and `mscn` |
| 2 Budget | `mscn-stable-e200` | A | Does MSCN gain from 200 epochs? |
| 2 | `attn-stable-e200` | A | Was attention undertrained at 100 epochs? |
| 3 Design | `attn-L2` | B | 2 Pre-LN encoder layers |
| 3 | `attn-L4` | B | 4 Pre-LN encoder layers (ALECE uses 4) |
| 3 | `attn-predonly` | B | Attention only among predicates: is cross-set attention what helps? |
| 3 | `attn-pool` | B | Learned per-set attention pooling (PMA) truly replacing masked mean pooling |
| 4 Ablation | `mscn-nobitmaps` / `attn-nobitmaps` | C | Without sample bitmaps |
| 4 | `mscn-q25k`, `mscn-q50k` / `attn-q25k`, `attn-q50k` | C | Less training data (validated on the same fixed 10k validation split) |
| S1 Loss | `mscn-tail` / `attn-tail` | C | Log-q-error CVaR tail loss: does it cut the 95th/99th percentile? |
| S1 | `mscn-logmse` / `attn-logmse` | C | Plain log-space MSE instead of q-error loss |
| S1 | `mscn-unbounded` / `attn-unbounded` | C | Remove `sigmoid` ceiling (`output_act="none"` + `logmse`) on 3–4 join queries exceeding train max |
| S2 Stretch | `mscn-mc` / `attn-mc` | C | Optional (if time permits): MC-dropout uncertainty with symmetric per-set + output dropout |

Priority order: finish **Phases 1–4 and S1** first; treat **S2** as stretch so we have time for thorough error analysis and attention-weight visualizations.

## Four-day schedule

| Day | A (local GPU) | B (GPU or Colab) | C (GPU or Colab) |
|---|---|---|---|
| **Mon 14 Dec** | Setup, smoke test, `sweep --owner A --phase 1` | Setup, smoke test, `sweep --owner B` (start with `attn-L4`) | Setup, smoke test, `sweep --owner C --phase 4` |
| **Tue 15 Dec** | Push phase 1. `sweep --owner A --phase 2` | Continue `sweep --owner B`, push daily | `sweep --owner C --phase S1` |
| **Wed 16 Dec** | Rerun anything missing; extract attention weights from saved `.pt` checkpoints | Finish; build q-error-by-joins and loss figures from JSON files | Finish S1; run S2 only if ahead of schedule; error analysis |
| **Thu 17 Dec** | Freeze results at noon. `lca.summarize`, main tables, write-up, presentation | Figures: q-error by join count, loss/val curves, attention maps | Ablation & loss/ceiling write-up |

The sweep runs seed 1 of every experiment before any seed 2, so if time runs out you still have a complete first comparison.

## Figures and tables for the report

1. **Main table:** `mscn` (paper), `mscn-stable`, `mscn-matched` (parameter-matched), `attn`, `attn-stable`, best Phase 3 design. Median / 95th / 99th / max on synthetic, scale, JOB-light (mean ± std over 3 seeds), next to Kipf et al.'s numbers (`docs/WORKLOADS.md`).
2. **95th percentile by number of joins** on `scale` (0 to 4 joins), one line per model — the core hypothesis test.
3. **Training & validation curves** (`loss`, `val_geo_qerror` in each JSON), MSCN vs attention.
4. **Attention design ablation** (Phase 3: depth `L1/L2/L4`, `predonly` vs `all`, `mean` vs `attn` pooling) and **data/bitmap ablations** (Phase 4).
5. **Qualitative interpretability:** attention weight heatmaps (via `AttentionMSCN.extract_attention()` on saved `.pt` checkpoints) on representative 3–4 join queries from `scale` / `job-light`.
6. **Loss & output ceiling analysis** (Phase S1: `qerror` vs `logmse` vs log-CVaR `tail`, plus impact of removing the `sigmoid` cap on queries above training max cardinality).
7. **Model size and training time** (`params`, `train_seconds`).

## Pull requests

Each person works on `runs/<letter>` and opens a PR to `main` daily with only `results/<experiment>/seed*.json` (and any new `experiments.toml` entry they own). `.pt` checkpoints are git-ignored. Results never overlap, so these merge cleanly.
