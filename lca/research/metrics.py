"""Statistical evaluation metrics, grouping, and paired statistical comparisons.

Statistical conventions (updated in Branch 10):
- Unit of observation: the individual query (never flattening multiple training seeds
  into pseudo-independent observations).
- Multi-seed paired comparisons keep all seeds of each query together as a single
  paired cluster during query resampling (bootstrap) and query-level sign-flipping
  (paired permutation test).
- Primary confidence intervals and significance tests target the EXACT same seed-averaged
  headline statistic (`seed_mean_of_metrics`: mean across seeds of per-seed median,
  geo_mean, p90, p95, p99, mean) reported in summary tables; per-query seed-aggregated
  metrics (`per_query_seed_geomean`) are reported separately when multi-seed arrays
  are supplied.
- Two-sided significance p-values use paired query-level sign-flip permutation tests
  with Phipson-Smyth (2010) finite-resampling correction `(1 + k) / (R + 1)` and
  explicit tie handling, guaranteeing p = 1.0 for identical arrays, p >= 1/(R+1),
  and exact invariance under swapping model order.
- Multiple-comparison correction helpers implement Holm-Bonferroni (FWER) and
  Benjamini-Hochberg (FDR) adjustments.
"""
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

PAIRED_METRICS: tuple[str, ...] = ("median", "geo_mean", "p90", "p95", "p99", "mean")
DEFAULT_BOOTSTRAP_RESAMPLES: int = 10_000
DEFAULT_PERMUTATIONS: int = 10_000
DEFAULT_STAT_SEED: int = 42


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
    For actual == 0, `actual` is shifted to 1.0 so SLE equals log(shifted_qerror).
    """
    p = max(float(pred), 1.0)
    a = max(float(actual), 1.0)
    return math.log(p) - math.log(a)


def error_direction(pred: float, actual: int) -> str:
    """Classify prediction relative to actual cardinality as under / over / exact.

    Because all cardinality estimators clamp predictions to >= 1, actual == 0 queries
    are always classified as 'over'.
    """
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


def _to_2d_seed_matrix(arr: Sequence[float] | Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 1:
        return x[None, :]
    if x.ndim == 2:
        return x
    raise ValueError(f"Expected 1D (n_queries,) or 2D (n_seeds, n_queries) array, got shape {x.shape}.")


def _batch_seed_mean_metrics(x: np.ndarray, log_x: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Compute seed-averaged metrics for a batch of shape (batch, n_seeds, n_queries)."""
    # x has shape (B, S, N)
    p50, p90, p95, p99 = np.percentile(x, [50, 90, 95, 99], axis=2)  # each (B, S)
    lx = log_x if log_x is not None else np.log(np.maximum(x, 1.0))
    geo = np.exp(np.mean(lx, axis=2))                                # (B, S)
    mn = np.mean(x, axis=2)                                          # (B, S)
    return {
        "median": np.mean(p50, axis=1),
        "geo_mean": np.mean(geo, axis=1),
        "p90": np.mean(p90, axis=1),
        "p95": np.mean(p95, axis=1),
        "p99": np.mean(p99, axis=1),
        "mean": np.mean(mn, axis=1),
    }


def _point_seed_mean_metrics(x: np.ndarray) -> dict[str, float]:
    """Compute exact seed-averaged headline metrics for shape (n_seeds, n_queries)."""
    res = _batch_seed_mean_metrics(x[None, :, :])
    return {m: float(res[m][0]) for m in PAIRED_METRICS}


def _paired_bootstrap_and_permutation_core(
    a2d: np.ndarray,
    b2d: np.ndarray,
    *,
    n_bootstrap: int,
    n_permutations: int,
    seed: int,
    alpha: float,
    tie_tol: float,
    chunk_size: int = 500,
) -> dict[str, Any]:
    """Core paired query-cluster bootstrap CIs + sign-flip permutation test on (S, N) matrices."""
    sa_n, n = a2d.shape
    sb_n, nb = b2d.shape
    if n != nb:
        raise ValueError(f"Paired comparison requires equal query counts, got {n} vs {nb}.")

    # Align seed dimension for query-level swapping (deterministic 1-seed models replicated cleanly).
    if sa_n == sb_n:
        a_aligned, b_aligned = a2d, b2d
    elif sa_n == 1:
        a_aligned, b_aligned = np.repeat(a2d, sb_n, axis=0), b2d
    elif sb_n == 1:
        a_aligned, b_aligned = a2d, np.repeat(b2d, sa_n, axis=0)
    else:
        raise ValueError(
            f"Incompatible multi-seed counts ({sa_n} vs {sb_n}); both must match or one must be deterministic (1)."
        )

    log_a_aligned = np.log(np.maximum(a_aligned, 1.0))  # (S, N)
    log_b_aligned = np.log(np.maximum(b_aligned, 1.0))  # (S, N)

    # Per-query seed geometric-mean Q-errors (used for query-level win/loss/tie and log-Q-error effect size).
    log_a_q = np.mean(log_a_aligned, axis=0)  # (N,)
    log_b_q = np.mean(log_b_aligned, axis=0)  # (N,)
    qa_per_query = np.exp(log_a_q)
    qb_per_query = np.exp(log_b_q)

    wins = int(np.sum(qa_per_query + tie_tol < qb_per_query))
    losses = int(np.sum(qb_per_query + tie_tol < qa_per_query))
    ties = int(n - wins - losses)
    non_ties = wins + losses
    non_tie_win_rate = round(wins / non_ties, 4) if non_ties > 0 else None

    log_diff = log_a_q - log_b_q  # negative => model A better
    mean_log_diff = float(np.mean(log_diff))
    if n >= 2:
        sd_log_diff = float(np.std(log_diff, ddof=1))
        cohens_dz = (mean_log_diff / sd_log_diff) if sd_log_diff > 1e-15 else 0.0
    else:
        sd_log_diff = 0.0
        cohens_dz = 0.0

    point_a = _point_seed_mean_metrics(a_aligned)
    point_b = _point_seed_mean_metrics(b_aligned)
    obs_diff = {m: point_a[m] - point_b[m] for m in PAIRED_METRICS}
    obs_log_ratio = {
        m: math.log(max(point_a[m], 1e-12)) - math.log(max(point_b[m], 1e-12))
        for m in PAIRED_METRICS
    }

    # --- 1. Paired query-cluster bootstrap for confidence intervals ---
    rng_boot = np.random.default_rng(seed)
    boot_diffs = {m: np.empty(n_bootstrap, dtype=np.float64) for m in PAIRED_METRICS}
    boot_log_ratios = {m: np.empty(n_bootstrap, dtype=np.float64) for m in PAIRED_METRICS}
    boot_log_diff = np.empty(n_bootstrap, dtype=np.float64)

    done = 0
    while done < n_bootstrap:
        bs = min(chunk_size, n_bootstrap - done)
        idx = rng_boot.integers(0, n, size=(bs, n))  # (bs, N)
        # Gather paired query clusters across all seeds: (bs, S, N)
        sa_batch = a_aligned[:, idx].transpose(1, 0, 2)
        sb_batch = b_aligned[:, idx].transpose(1, 0, 2)
        la_batch = log_a_aligned[:, idx].transpose(1, 0, 2)
        lb_batch = log_b_aligned[:, idx].transpose(1, 0, 2)
        ma = _batch_seed_mean_metrics(sa_batch, la_batch)
        mb = _batch_seed_mean_metrics(sb_batch, lb_batch)
        for m in PAIRED_METRICS:
            boot_diffs[m][done:done + bs] = ma[m] - mb[m]
            boot_log_ratios[m][done:done + bs] = (
                np.log(np.maximum(ma[m], 1e-12)) - np.log(np.maximum(mb[m], 1e-12))
            )
        boot_log_diff[done:done + bs] = np.mean(log_diff[idx], axis=1)
        done += bs

    # --- 2. Paired query-level sign-flip permutation test ---
    # Derive an independent deterministic seed from `seed` for the permutation RNG.
    rng_perm = np.random.default_rng(np.random.SeedSequence([int(seed), 104729]))
    exceed_counts_metric = {m: 0 for m in PAIRED_METRICS}
    exceed_count_log_diff = 0
    log_diff_tol = 1e-12 * max(1.0, abs(mean_log_diff))
    metric_tols = {m: 1e-12 * max(1.0, abs(obs_log_ratio[m])) for m in PAIRED_METRICS}

    # Check exact query-level identity fast-path (guarantees exact p = 1.0 even faster)
    all_identical = bool(np.all(np.abs(a_aligned - b_aligned) <= 1e-15))
    if all_identical:
        for m in PAIRED_METRICS:
            exceed_counts_metric[m] = n_permutations
        exceed_count_log_diff = n_permutations
    else:
        done = 0
        while done < n_permutations:
            bs = min(chunk_size, n_permutations - done)
            # Independent Rademacher query swaps: True => swap (A, B) for query i across all seeds
            flips = rng_perm.integers(0, 2, size=(bs, n), dtype=np.int8)  # (bs, N)
            signs = 1.0 - 2.0 * flips.astype(np.float64)                  # +1 or -1
            perm_ld = (signs @ log_diff) / float(n)
            exceed_count_log_diff += int(np.sum(np.abs(perm_ld) >= abs(mean_log_diff) - log_diff_tol))

            swap_mask = flips[:, None, :].astype(np.bool_)                # (bs, 1, N)
            xa = np.where(swap_mask, b_aligned[None, :, :], a_aligned[None, :, :])
            xb = np.where(swap_mask, a_aligned[None, :, :], b_aligned[None, :, :])
            lxa = np.where(swap_mask, log_b_aligned[None, :, :], log_a_aligned[None, :, :])
            lxb = np.where(swap_mask, log_a_aligned[None, :, :], log_b_aligned[None, :, :])
            pma = _batch_seed_mean_metrics(xa, lxa)
            pmb = _batch_seed_mean_metrics(xb, lxb)
            for m in PAIRED_METRICS:
                perm_lr = np.log(np.maximum(pma[m], 1e-12)) - np.log(np.maximum(pmb[m], 1e-12))
                exceed_counts_metric[m] += int(np.sum(np.abs(perm_lr) >= abs(obs_log_ratio[m]) - metric_tols[m]))
            done += bs

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    p_floor = 1.0 / float(n_permutations + 1)

    metrics_out: dict[str, dict[str, Any]] = {}
    for m in PAIRED_METRICS:
        d_lo, d_hi = np.percentile(boot_diffs[m], [lo_q, hi_q])
        lr_lo, lr_hi = np.percentile(boot_log_ratios[m], [lo_q, hi_q])
        r_lo, r_hi = float(math.exp(lr_lo)), float(math.exp(lr_hi))
        p_perm = float(exceed_counts_metric[m] + 1) / float(n_permutations + 1)
        ci_excl_null = bool(d_hi < -1e-15 or d_lo > 1e-15)
        metrics_out[m] = {
            "model": round(point_a[m], 4),
            "baseline": round(point_b[m], 4),
            "diff": round(obs_diff[m], 4),
            "diff_ci_low": round(float(d_lo), 4),
            "diff_ci_high": round(float(d_hi), 4),
            "ratio": round(math.exp(obs_log_ratio[m]), 4),
            "ratio_ci_low": round(r_lo, 4),
            "ratio_ci_high": round(r_hi, 4),
            "log_ratio": round(obs_log_ratio[m], 5),
            "p_value_two_sided": round(p_perm, 6),
            "p_value_perm": round(p_perm, 6),
            "bootstrap_ci_excludes_null": ci_excl_null,
        }

    ld_lo, ld_hi = np.percentile(boot_log_diff, [lo_q, hi_q])
    p_log_diff = float(exceed_count_log_diff + 1) / float(n_permutations + 1)

    return {
        "n": int(n),
        "n_queries": int(n),
        "unit_of_observation": "query",
        "n_seeds_model": int(sa_n),
        "n_seeds_baseline": int(sb_n),
        "n_bootstrap": int(n_bootstrap),
        "n_permutations": int(n_permutations),
        "seed": int(seed),
        "alpha": float(alpha),
        "p_value_method": "paired_sign_flip_permutation",
        "p_value_floor": round(p_floor, 6),
        "win_rate": round(wins / n, 4),
        "loss_rate": round(losses / n, 4),
        "tie_rate": round(ties / n, 4),
        "non_tie_win_rate": non_tie_win_rate,
        "net_win_advantage": round((wins - losses) / n, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_log_qerror_diff": round(mean_log_diff, 5),
        "mean_log_qerror_diff_ci": [round(float(ld_lo), 5), round(float(ld_hi), 5)],
        "mean_log_qerror_diff_p_value": round(p_log_diff, 6),
        "cohens_dz_log_qerror": round(cohens_dz, 4),
        "metrics": metrics_out,
    }


def paired_bootstrap_comparison(
    q_model: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    q_baseline: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_STAT_SEED,
    alpha: float = 0.05,
    tie_tol: float = 1e-9,
    include_per_query_geomean: bool = True,
) -> dict[str, Any]:
    """Compute paired query-clustered bootstrap CIs and paired sign-flip permutation tests.

    Accepts either:
      - 1D arrays `(n_queries,)` for single-seed or deterministic comparisons, OR
      - 2D arrays `(n_seeds, n_queries)` for multi-seed comparisons where each query
        is treated as ONE independent unit of observation (keeping all seeds of query i
        paired together in every bootstrap resample and permutation swap).

    Primary metrics (`result["metrics"]`) target the exact headline quantity
    `seed_mean_of_metrics` (mean across seeds of per-seed median/geo_mean/p90/p95/p99/mean).
    When multi-seed inputs are given and `include_per_query_geomean=True`, metrics computed
    on per-query seed-geometric-mean Q-errors are also reported separately under
    `result["per_query_seed_geomean"]` so both statistical quantities remain explicit.
    """
    a2d = _to_2d_seed_matrix(q_model)
    b2d = _to_2d_seed_matrix(q_baseline)
    if a2d.shape[1] != b2d.shape[1]:
        raise ValueError(
            f"Paired comparison requires equal query counts, got {a2d.shape} vs {b2d.shape}."
        )
    n = a2d.shape[1]
    if n == 0:
        return {"n": 0, "n_queries": 0, "unit_of_observation": "query"}

    res = _paired_bootstrap_and_permutation_core(
        a2d,
        b2d,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        seed=seed,
        alpha=alpha,
        tie_tol=tie_tol,
    )
    res["target_statistic"] = "seed_mean_of_metrics"

    # When multi-seed arrays are provided, also compute the per-query seed-geomean summary
    # explicitly and separately so headline seed-averaged metrics are never confused with
    # ensemble/seed-collapsed query error percentiles.
    if include_per_query_geomean and (a2d.shape[0] > 1 or b2d.shape[0] > 1):
        qa_pq = np.exp(np.mean(np.log(np.maximum(a2d, 1.0)), axis=0))[None, :]
        qb_pq = np.exp(np.mean(np.log(np.maximum(b2d, 1.0)), axis=0))[None, :]
        pq_res = _paired_bootstrap_and_permutation_core(
            qa_pq,
            qb_pq,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=seed,
            alpha=alpha,
            tie_tol=tie_tol,
        )
        res["per_query_seed_geomean"] = {
            "target_statistic": "per_query_seed_geomean",
            "metrics": pq_res["metrics"],
        }

    return res


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error rate (FWER) adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def benjamini_hochberg_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply Benjamini-Hochberg step-up false discovery rate (FDR) adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank]
        val = min(1.0, p * m / float(rank + 1))
        running_min = min(running_min, val)
        adjusted[orig_idx] = round(running_min, 6)
    return adjusted


def annotate_family_multiple_comparisons(
    comparisons: dict[str, dict[str, Any]],
    *,
    metrics: Sequence[str] = ("geo_mean", "p95", "median"),
) -> dict[str, dict[str, Any]]:
    """Attach Holm-Bonferroni and Benjamini-Hochberg adjusted p-values across a family of comparisons."""
    keys = list(comparisons.keys())
    if not keys:
        return comparisons

    # Adjust mean_log_qerror_diff p-values across the family
    ld_ps = [comparisons[k]["mean_log_qerror_diff_p_value"] for k in keys]
    ld_holm = holm_bonferroni_adjust(ld_ps)
    ld_bh = benjamini_hochberg_adjust(ld_ps)
    for k, ph, pb in zip(keys, ld_holm, ld_bh):
        comparisons[k]["mean_log_qerror_diff_p_holm"] = ph
        comparisons[k]["mean_log_qerror_diff_p_bh"] = pb
        comparisons[k]["family_size"] = len(keys)

    for m in metrics:
        raw_ps = [comparisons[k]["metrics"][m]["p_value_two_sided"] for k in keys]
        holm_ps = holm_bonferroni_adjust(raw_ps)
        bh_ps = benjamini_hochberg_adjust(raw_ps)
        for k, ph, pb in zip(keys, holm_ps, bh_ps):
            comparisons[k]["metrics"][m]["p_value_holm"] = ph
            comparisons[k]["metrics"][m]["p_value_bh"] = pb
    return comparisons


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


def aggregate_seed_dicts(
    seed_dicts: Sequence[dict[str, Any]],
    keys: Iterable[str] = ("median", "mean", "geo_mean", "p90", "p95", "p99", "max", "under_rate", "over_rate"),
    *,
    ddof: int = 1,
) -> dict[str, dict[str, float | int | None]]:
    """Compute mean and unbiased sample std (`ddof=1` when n_seeds > 1) across training seeds.

    Also preserves `std_ddof0` (population std) for transparent comparison with prior
    Branch 01-09 reports.
    """
    out: dict[str, dict[str, float | int | None]] = {}
    for k in keys:
        vals = [float(d[k]) for d in seed_dicts if d.get(k) is not None]
        if not vals:
            out[k] = {"mean": None, "std": None, "std_ddof0": None, "n_seeds": 0}
        else:
            arr = np.asarray(vals, dtype=np.float64)
            eff_ddof = ddof if len(vals) > ddof else 0
            out[k] = {
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std(ddof=eff_ddof)), 4),
                "std_ddof0": round(float(arr.std(ddof=0)), 4),
                "min": round(float(arr.min()), 4),
                "max": round(float(arr.max()), 4),
                "n_seeds": int(len(vals)),
            }
    return out
