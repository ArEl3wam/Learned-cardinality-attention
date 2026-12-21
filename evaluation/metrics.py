"""Q-errors and inclusive percentiles shared by evaluation and reporting."""
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import geometric_mean, median, quantiles


@dataclass(frozen=True)
class EvaluationMetrics:
    n: int
    median: float
    geo_mean: float
    p95: float
    p99: float
    maximum: float


def qerror(predicted: float, actual: int) -> float:
    """For true zeros return the shifted score, always reported separately."""
    p = max(1.0, predicted)
    return max(p / actual, actual / p) if actual else p


def metrics(values: Sequence[float]) -> EvaluationMetrics:
    if len(values) == 1:
        x = values[0]
        return EvaluationMetrics(1, x, x, x, x, x)
    p = quantiles(values, n=100, method="inclusive")
    return EvaluationMetrics(len(values), median(values), geometric_mean(values), p[94], p[98], max(values))
