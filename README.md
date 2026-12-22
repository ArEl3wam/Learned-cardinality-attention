## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```
uv sync
```

## Train

```
python -m training.train --model mscn-matched-simple-residual --seed 1
```
`--describe` prints the layers and the number of parameters without training.

## Evaluate

```
python -m evaluation.evaluate --model mscn-matched-simple-residual --seed 1
```

This loads the trained model, predicts every query of Synthetic, Scale and JOB-light, and prints the Q-error: mean, median, P90, P95, P99 and max. Use `--dataset job-light` for one dataset.

## Predict

```
python -m inference.predict --model mscn-matched-simple-residual --seed 1 --dataset scale --row 24
```

This prints the predicted and the actual row count. Without `--row` it prints all queries of the dataset.