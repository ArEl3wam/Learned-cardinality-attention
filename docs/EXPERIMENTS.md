# Experiments

**Hypothesis:** Adding cross-element self-attention across a query's tables, joins, and predicates before per-set pooling reduces tail q-error (95th/99th percentile) compared with width-matched and parameter-matched MSCN baselines — especially on queries with **3–4 joins** (out of distribution vs. 0–2 joins in training).

Every experiment is defined in [experiments/experiments.toml](../experiments/experiments.toml) and run with seeds `1, 2, 3` (`uv run python -m lca.run --list`).

**"stable" training** (`mscn-base` / `attn-base`): `dropout = 0.1`, gradient clipping `1.0`, 5-epoch linear warm-up + cosine LR decay (to 1% of base LR), shuffled batches, and best validation checkpoint restoration (by validation geometric-mean q-error). `attn-base` uses a Pre-LN Transformer encoder and saves local `.pt` checkpoints for attention visualization.

| Phase | Experiment | Question |
|---|---|---|
| 1 Core | `mscn` | Paper baseline (658k params, original training, no dropout) |
| 1 | `attn` | Attention with the paper's original training |
| 1 | `mscn-stable` | MSCN (658k params) with stable training + `dropout=0.1` |
| 1 | `mscn-matched` | **Capacity control**: wider MSCN (`hid=368`, ~1.19M params) matching `attn-stable` |
| 1 | `attn-stable` | **Main model**: 1-layer Pre-LN attention (~1.19M params) |
| 2 Budget | `mscn-stable-e200` / `attn-stable-e200` | Effect of doubling training to 200 epochs |
| 3 Design | `attn-L2` / `attn-L4` | 2 vs. 4 Pre-LN encoder layers |
| 3 | `attn-predonly` | Attention only among predicates (tests whether cross-set interaction helps) |
| 3 | `attn-pool` | Learned per-set attention pooling (PMA) instead of masked mean pooling |
| 4 Ablation | `mscn-nobitmaps` / `attn-nobitmaps` | Zeroed sample bitmaps |
| 4 | `mscn-q25k`, `mscn-q50k` / `attn-q25k`, `attn-q50k` | Smaller training budgets (same fixed 10k validation split) |
| S1 Loss | `mscn-tail` / `attn-tail` | Log-q-error CVaR tail loss |
| S1 | `mscn-logmse` / `attn-logmse` | Plain log-space MSE |
| S1 | `mscn-unbounded` / `attn-unbounded` | Remove `sigmoid` ceiling (`output_act="none"` + `logmse`) |
| S2 Uncertainty | `mscn-mc` / `attn-mc` | MC-dropout uncertainty (30 passes) |
