"""Metrics: q-error statistics and the MC-dropout uncertainty report."""
import numpy as np


def qerrors(pred_norm, true_card, min_val, max_val):
    """q-error per query. Predictions are rounded like the original train.py (at least 1 row)."""
    pred_log = np.asarray(pred_norm, dtype=np.float64) * (max_val - min_val) + min_val
    pred = np.exp(np.clip(pred_log, -50.0, 50.0))
    pred = np.maximum(np.round(pred), 1.0)
    true = np.asarray(true_card, dtype=np.float64)
    return np.maximum(pred / true, true / pred)


def geo_mean(q):
    """Geometric mean of q-error = exp(mean(log(q))), smooth and robust for model selection."""
    q = np.asarray(q, dtype=np.float64)
    return float(np.exp(np.mean(np.log(np.maximum(q, 1.0)))))


def stats(q):
    q = np.asarray(q, dtype=np.float64)
    if len(q) == 0:
        return {"n": 0}
    return {"n": int(len(q)), "median": float(np.median(q)), "p90": float(np.percentile(q, 90)),
            "p95": float(np.percentile(q, 95)), "p99": float(np.percentile(q, 99)),
            "max": float(np.max(q)), "mean": float(np.mean(q))}


def _average_ranks(x):
    """Assign 0-based average ranks so tied values receive identical ranks."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def spearman(a, b):
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    if np.std(ra) == 0.0 or np.std(rb) == 0.0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def mc_dropout_report(runs, true_card, min_val, max_val):
    """runs: [n_samples, n_queries] normalized predictions made with dropout switched on.

    Uncertainty of a query = standard deviation of its log-cardinality predictions.
    Reports whether uncertainty tracks error (Spearman correlation) and what the q-error
    tail looks like if the model abstains on its most uncertain queries.
    """
    log_runs = runs * (max_val - min_val) + min_val
    std = log_runs.std(0)
    mean_pred = runs.mean(0)
    q = qerrors(mean_pred, true_card, min_val, max_val)
    order = np.argsort(std)  # most certain first
    keep = {}
    for frac in (1.0, 0.95, 0.9, 0.8):
        k = max(1, int(round(len(q) * frac)))
        keep[str(frac)] = stats(q[order[:k]])
    return {
        "samples": int(runs.shape[0]),
        "std_log": [round(float(x), 5) for x in std],
        "qerror_of_mean": stats(q),
        "spearman_std_vs_log_qerror": spearman(std, np.log(q)),
        "keep_most_certain": keep,
    }
