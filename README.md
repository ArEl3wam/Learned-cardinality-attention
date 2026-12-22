# Learned Cardinality Estimation

Predict how many rows an SQL join query returns, before running it. The project compares three ideas:

1. **MSCN**, the original network (Kipf et al., CIDR 2019).
2. **Attention**: one Transformer layer between the encoders and the averages.
3. **Correction**: a simple statistical formula makes a first guess, and the network learns by how much to multiply it.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```
uv sync
```

On Windows this installs PyTorch with CUDA 12.6. Without a GPU the code runs on the CPU.
The commands below use `python` from this environment: `.\.venv\Scripts\python.exe` on Windows, `.venv/bin/python` on Linux.

## Train

```
python -m training.train --model mscn-matched-simple-residual --seed 1
```

Training writes `artifacts/<model>/<sample>/seed_<n>/model.pt` and `training_history.json`. The repository contains no trained models. To train the same model again, delete its folder first.

`--describe` prints the layers and the number of parameters without training.

## Evaluate

```
python -m evaluation.evaluate --model mscn-matched-simple-residual --seed 1
```

This loads the trained model, predicts every query of Synthetic, Scale and JOB-light, and prints the Q-error: mean, median, P90, P95, P99 and max. Use `--dataset job-light` for one dataset.

The original Scale file has 500 queries and JOB-light has 70. 181 and 10 of them also occur in the training file, so we removed them. Scale keeps 319 queries and JOB-light keeps 60.

## Predict

```
python -m inference.predict --model mscn-matched-simple-residual --seed 1 --dataset scale --row 24
```

This prints the predicted and the actual row count. Without `--row` it prints all queries of the dataset.

## Models

| Name in the report | `--model` | Parameters |
|---|---|---:|
| Original MSCN | `mscn` | 657,665 |
| Attention | `attn-stable` | 1,185,537 |
| Equal-sized MSCN | `mscn-matched` | 1,192,689 |
| Unbounded MSCN | `mscn-unbounded` | 657,665 |
| Unbounded Attention | `attn-unbounded` | 1,185,537 |
| Statistical formula | `simple_stat` (no training) | 0 |
| Attention + correction | `attn-simple-residual` | 1,194,977 |
| MSCN + correction | `mscn-simple-residual` | 667,105 |
| Equal-sized MSCN + correction | `mscn-matched-simple-residual` | 1,205,713 |

`mscn-stable` is the MSCN of 657,665 parameters trained with the same recipe as the other models. It is the counterpart of MSCN + correction.

### Table samples

The network sees which of 1,000 sampled rows per table match the query. There are two sets of samples:

- the original bitmap files of MSCN, stored next to each query file. The models that predict the row count use them.
- one fixed sample in `data/samples.npz`. The correction models always use it.

`--fixed-sample` trains or loads a direct model on the fixed sample. This gives a fair comparison between predicting the count and learning the correction:

```
python -m training.train --model mscn-matched --seed 1 --fixed-sample
python -m evaluation.evaluate --model mscn-matched --seed 1 --fixed-sample
```

## Code

| File | Content |
|---|---|
| `common/config.py` | The list of models and datasets |
| `common/data.py` | Reads the queries and builds the three input matrices and masks |
| `common/statistics.py` | The statistical formula and its five values |
| `models/mscn.py` | MSCN |
| `models/attention_mscn.py` | MSCN with the Transformer layer |
| `models/cardinality_correction_mscn.py` | The correction, with and without attention |
| `training/losses.py` | Training targets and loss functions |
| `training/train.py` | Training loop, saves the artifacts |
| `inference/predict.py` | Loads the artifacts and predicts |
| `evaluation/metrics.py` | Q-error and its summary |
| `evaluation/evaluate.py` | Predicts the three datasets and prints the Q-error |

## Sources

The queries, the original bitmaps and the MSCN design come from [learnedcardinalities](https://github.com/andreaskipf/learnedcardinalities) (MIT license, see `LICENSE`).
