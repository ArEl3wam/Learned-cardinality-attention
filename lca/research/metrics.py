"""Statistical evaluation metrics, grouping, and paired bootstrap comparisons."""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

from lca.research import TRAIN_MAX_CARDINALITY

# Actual cardinality buckets for stratified reporting.
CARDINALITY_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1..99", 1, 100),
    ("100..9,999", 100, 10_000),
    ("10k..999k", 10_000, 1_000_000),
    ("1M..99M", 1_000_000, 100_000_000),
    ("100M+", 100_000_000, None),
)


def compute_qerror(pred: float, actual: int) -> tuple[float | None, float]:
    """Return (standard_qerror, shifted_qerror).

    Zero-cardinality convention:
    - Standard q-error is undefined for actual == 0 (returned as None).
    - Shifted q-error uses max(pred, 1) / max(actual, 1) = max(pred, 1).
    """
    p = max(float(pred), 1.0)
    if actual <= 0:
        return None, p
    a = float(actual)
    q = max(p / a, a / p)
    return q, q


def signed_log_error(pred: float, actual: int) -> float:
    """Signed log estimation error: log(max(pred, 1)) - log(max(actual, 1)).

    Negative values indicate underestimation; positive values indicate overestimation.
    """
    p = max(float(pred), 1.0)
    a = max(float(actual), 1.0)
    return math.log(p) - math.log(a)


def error_direction(pred: float, actual: int) -> str:
    """Classify prediction relative to actual cardinality as under / over / exact."""
    p_rounded = max(round(float(pred)), 1)
    if actual <= 0:
        return "over" if p_rounded > 0 else "exact"
    if p_rounded < actual:
        return "under"
    if p_rounded > actual:
        return "over"
    return "exact"


def cardinality_bucket(actual: int) -> str:
    if actual <= 0:
        return "0"
    for label, lo, hi in CARDINALITY_BUCKETS:
        if actual >= lo and (hi is None or actual < hi):
            return label
    return "100M+"


def predicate_bucket(num_predicates: int) -> str:
    return "4+" if num_predicates >= 4 else str(num_predicates)


def qerror_metrics(
    qerrors: Sequence[float],
    signed_log_errors: Sequence[float] | None = None,
    directions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive Q-error and directionality statistics."""
    if len(qerrors) == 0:
        return {
            "n": 0,
            "median": None,
            "mean": None,
            "geo_mean": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "under_rate": None,
            "over_rate": None,
            "exact_rate": None,
            "mean_signed_log_err": None,
            "rmse_log": None,
        }
    arr = np.asarray(qerrors, dtype=np.float64)
    p50, p90, p95, p99 = np.percentile(arr, [50, 90, 95, 99])
    gmean = float(np.exp(np.mean(np.log(np.maximum(arr, 1.0)))))
    out: dict[str, Any] = {
        "n": int(len(arr)),
        "median": round(float(p50), 4),
        "mean": round(float(arr.mean()), 4),
        "geo_mean": round(gmean, 4),
        "p90": round(float(p90), 4),
        "p95": round(float(p95), 4),
        "p99": round(float(p99), 4),
        "max": round(float(arr.max()), 4),
    }
    if signed_log_errors is not None and len(signed_log_errors) == len(arr):
        sle = np.asarray(signed_log_errors, dtype=np.float64)
        out["mean_signed_log_err"] = round(float(sle.mean()), 5)
        out["rmse_log"] = round(float(np.sqrt(np.mean(sle ** 2))), 5)
    else:
        out["mean_signed_log_err"] = None
        out["rmse_log"] = None

    if directions is not None and len(directions) == len(arr):
        n = len(directions)
        out["under_rate"] = round(sum(d == "under" for d in directions) / n, 4)
        out["over_rate"] = round(sum(d == "over" for d in directions) / n, 4)
        out["exact_rate"] = round(sum(d == "exact" for d in directions) / n, 4)
    else:
        out["under_rate"] = None
        out["over_rate"] = None
        out["exact_rate"] = None
    return out


def timing_metrics(values: Sequence[float]) -> dict[str, Any]:
    if len(values) == 0:
        return {"n": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "p99_ms": None}
    arr = np.asarray(values, dtype=np.float64)
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 4),
        "median_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
    }


def paired_bootstrap_comparison(
    q_model: Sequence[float],
    q_baseline: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    tie_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compute paired win rates and paired bootstrap confidence intervals (model vs baseline).

    For each metric m (median, geo_mean, p90, p95, p99, mean):
      - `diff = m(model) - m(baseline)`  (negative => model is better)
      - `ratio = m(model) / m(baseline)` (< 1.0 => model is better)
    """
    a = np.asarray(q_model, dtype=np.float64)
    b = np.asarray(q_baseline, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired comparison requires equal-length arrays, got {a.shape} vs {b.shape}.")
    n = len(a)
    if n == 0:
        return {"n": 0}

    wins = int(np.sum(a + tie_tol < b))
    losses = int(np.sum(b + tie_tol < a))
    ties = n - wins - losses

    def _compute_vec(x: np.ndarray) -> dict[str, float]:
        p50, p90, p95, p99 = np.percentile(x, [50, 90, 95, 99])
        return {
            "median": float(p50),
            "geo_mean": float(np.exp(np.mean(np.log(np.maximum(x, 1.0))))),
            "p90": float(p90),
            "p95": float(p95),
            "p99": float(p99),
            "mean": float(np.mean(x)),
        }

    point_a = _compute_vec(a)
    point_b = _compute_vec(b)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    sa = a[idx]
    sb = b[idx]

    boot_metrics_a = {
        "median": np.percentile(sa, 50, axis=1),
        "geo_mean": np.exp(np.mean(np.log(np.maximum(sa, 1.0)), axis=1)),
        "p90": np.percentile(sa, 90, axis=1),
        "p95": np.percentile(sa, 95, axis=1),
        "p99": np.percentile(sa, 99, axis=1),
        "mean": np.mean(sa, axis=1),
    }
    boot_metrics_b = {
        "median": np.percentile(sb, 50, axis=1),
        "geo_mean": np.exp(np.mean(np.log(np.maximum(sb, 1.0)), axis=1)),
        "p90": np.percentile(sb, 90, axis=1),
        "p95": np.percentile(sb, 95, axis=1),
        "p99": np.percentile(sb, 99, axis=1),
        "mean": np.mean(sb, axis=1),
    }

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    metrics_out: dict[str, dict[str, float]] = {}
    for m in ("median", "geo_mean", "p90", "p95", "p99", "mean"):
        diffs = boot_metrics_a[m] - boot_metrics_b[m]
        ratios = boot_metrics_a[m] / np.maximum(boot_metrics_b[m], 1e-12)
        d_lo, d_hi = np.percentile(diffs, [lo_q, hi_q])
        r_lo, r_hi = np.percentile(ratios, [lo_q, hi_q])
        # Two-sided bootstrap p-value for H0: m(model) == m(baseline)
        p_better = float(np.mean(diffs < 0))
        p_worse = float(np.mean(diffs > 0))
        p_two_sided = min(1.0, 2.0 * min(p_better, p_worse))
        metrics_out[m] = {
            "model": round(point_a[m], 4),
            "baseline": round(point_b[m], 4),
            "diff": round(point_a[m] - point_b[m], 4),
            "diff_ci_low": round(float(d_lo), 4),
            "diff_ci_high": round(float(d_hi), 4),
            "ratio": round(point_a[m] / max(point_b[m], 1e-12), 4),
            "ratio_ci_low": round(float(r_lo), 4),
            "ratio_ci_high": round(float(r_hi), 4),
            "p_value_two_sided": round(p_two_sided, 5),
        }

    # Also paired mean log-qerror improvement (log(q_model) - log(q_baseline)).
    log_diff = np.log(np.maximum(a, 1.0)) - np.log(np.maximum(b, 1.0))
    boot_log_diff = np.mean(log_diff[idx], axis=1)
    ld_lo, ld_hi = np.percentile(boot_log_diff, [lo_q, hi_q])

    return {
        "n": n,
        "n_bootstrap": n_bootstrap,
        "alpha": alpha,
        "win_rate": round(wins / n, 4),
        "loss_rate": round(losses / n, 4),
        "tie_rate": round(ties / n, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_log_qerror_diff": round(float(log_diff.mean()), 5),
        "mean_log_qerror_diff_ci": [round(float(ld_lo), 5), round(float(ld_hi), 5)],
        "metrics": metrics_out,
    }


def summarize_per_query_records(
    records: Sequence[dict[str, Any]],
    estimators: Sequence[str],
    *,
    train_max_card: int = TRAIN_MAX_CARDINALITY,
) -> dict[str, Any]:
    """Aggregate per-query evaluation records into overall and stratified tables."""
    pos = [r for r in records if int(r["actual"]) >= 1]
    zeros = [r for r in records if int(r["actual"]) == 0]

    def agg(subset: Sequence[dict[str, Any]], *, shifted: bool = False) -> dict[str, dict[str, Any]]:
        q_key = "shifted_qerrors" if shifted else "qerrors"
        out: dict[str, dict[str, Any]] = {}
        for est in estimators:
            qs = []
            sles = []
            dirs = []
            for r in subset:
                q_val = r[q_key].get(est)
                if q_val is not None:
                    qs.append(float(q_val))
                    if est in r.get("signed_log_errors", {}):
                        sles.append(float(r["signed_log_errors"][est]))
                    if est in r.get("error_directions", {}):
                        dirs.append(str(r["error_directions"][est]))
            out[est] = qerror_metrics(qs, sles if len(sles) == len(qs) else None, dirs if len(dirs) == len(qs) else None)
        return out

    join_vals = sorted({int(r["num_joins"]) for r in pos})
    by_joins = {str(j): agg([r for r in pos if int(r["num_joins"]) == j]) for j in join_vals}

    pred_vals = sorted(
        {predicate_bucket(int(r["num_predicates"])) for r in pos},
        key=lambda s: 99 if s == "4+" else int(s),
    )
    by_predicates = {p: agg([r for r in pos if predicate_bucket(int(r["num_predicates"])) == p]) for p in pred_vals}

    by_actual_range = {
        label: agg([r for r in pos if cardinality_bucket(int(r["actual"])) == label])
        for label, _, _ in CARDINALITY_BUCKETS
    }

    by_bitmap = {
        "empty_bitmap": agg([r for r in pos if bool(r["any_empty_bitmap"])]),
        "non_empty_bitmap": agg([r for r in pos if not bool(r["any_empty_bitmap"])]),
    }

    by_train_range = {
        "within_train_max": agg([r for r in pos if int(r["actual"]) <= train_max_card]),
        "beyond_train_max": agg([r for r in pos if int(r["actual"]) > train_max_card]),
    }

    zero_report = {
        "n": len(zeros),
        "convention": "Standard q-error is undefined for actual=0; reported separately via shifted q-error = max(pred, 1) / max(actual, 1) = max(pred, 1).",
        "shifted_qerror": agg(zeros, shifted=True) if zeros else None,
    }

    return {
        "total_queries": len(records),
        "positive_queries": len(pos),
        "zero_cardinality_queries": len(zeros),
        "overall": agg(pos),
        "by_joins": by_joins,
        "by_predicates": by_predicates,
        "by_actual_range": by_actual_range,
        "by_bitmap": by_bitmap,
        "by_train_range": by_train_range,
        "zero_cardinality": zero_report,
    }


def aggregate_seed_dicts(seed_dicts: Sequence[dict[str, Any]], keys: Iterable[str] = ("median", "mean", "geo_mean", "p90", "p95", "p99", "max", "under_rate", "over_rate")) -> dict[str, dict[str, float | None]]:
    """Compute mean and sample/population std across multiple training seeds."""
    out: dict[str, dict[str, float | None]] = {}
    for k in keys:
        vals = [float(d[k]) for d in seed_dicts if d.get(k) is not None]
        if not vals:
            out[k] = {"mean": None, "std": None, "n_seeds": 0}
        else:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std(ddof=0)), 4),
                "min": round(float(arr.min()), 4),
                "max": round(float(arr.max()), 4),
                "n_seeds": int(len(vals)),
            }
    return out
