import numpy as np

from common.data import Cardinalities


def qerror(predicted: Cardinalities, actual: Cardinalities) -> Cardinalities:
    predicted = np.maximum(predicted, 1)
    return np.maximum(predicted / actual, actual / predicted)


def summarize(errors: Cardinalities) -> dict[str, float]:
    median, p90, p95, p99 = np.percentile(errors, [50, 90, 95, 99])
    return {"mean": errors.mean(), "median": median, "p90": p90, "p95": p95, "p99": p99, "max": errors.max()}
