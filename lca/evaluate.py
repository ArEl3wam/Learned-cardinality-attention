"""q-error metrics and MC-dropout uncertainty evaluation."""
import numpy as np


def qerrors(pred_norm, true_card, min_val, max_val):
    pred_log = np.asarray(pred_norm, dtype=np.float64) * (max_val - min_val) + min_val
    pred = np.maximum(np.round(np.exp(np.clip(pred_log, -50.0, 50.0))), 1.0)
    true = np.asarray(true_card, dtype=np.float64)
    return np.maximum(pred / true, true / pred)


def geo_mean(q):
    return float(np.exp(np.log(q).mean()))


def stats(q):
    q = np.asarray(q, dtype=np.float64)
    p50, p90, p95, p99 = np.percentile(q, [50, 90, 95, 99])
    return {
        "n": int(len(q)), "median": float(p50), "p90": float(p90),
        "p95": float(p95), "p99": float(p99), "max": float(q.max()), "mean": float(q.mean()),
    }


def _spearman(a, b):
    def ranks(x):
        _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - 0.5 * (counts + 1))[inv]
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def mc_dropout_report(runs, true_card, min_val, max_val):
    std = runs.std(0) * (max_val - min_val)
    q = qerrors(runs.mean(0), true_card, min_val, max_val)
    order = np.argsort(std)
    keep = {str(f): stats(q[order[:round(len(q) * f)]]) for f in (1.0, 0.95, 0.9, 0.8)}
    return {
        "samples": int(runs.shape[0]),
        "std_log": [round(float(x), 5) for x in std],
        "qerror_of_mean": stats(q),
        "spearman_std_vs_log_qerror": _spearman(std, np.log(q)),
        "keep_most_certain": keep,
    }
