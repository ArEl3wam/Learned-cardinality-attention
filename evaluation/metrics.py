"""Q-error and the six numbers we report."""
import numpy as np

from common.data import Cards


def qerror(predicted: Cards, actual: Cards) -> Cards:
    predicted = np.maximum(predicted, 1)
    return np.maximum(predicted / actual, actual / predicted)


def summarize(errors: Cards) -> dict[str, float]:
    median, p90, p95, p99 = np.percentile(errors, [50, 90, 95, 99])
    return {"mean": errors.mean(), "median": median, "p90": p90, "p95": p95, "p99": p99, "max": errors.max()}
