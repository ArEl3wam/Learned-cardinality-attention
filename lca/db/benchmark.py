"""Comparative benchmark: PostgreSQL vs MSCN vs AttentionMSCN (Phase 7).

Evaluates all three estimators across:
1. synthetic (5,000 queries)
2. scale     (500 queries)
3. job-light (70 queries)
4. unseen    (newly generated unseen SQL queries with real PG ground truth)

Produces JSON + CSV results in db_artifacts/results/ and comparison plots in
db_artifacts/figures/. Never overwrites original repo results/ or figures/.

Usage:
    uv run python -m lca.db.benchmark --device cpu
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lca.config import ROOT, WORKLOADS
from lca.data import _read_csv
from lca.db import (
    DEFAULT_FIGURES_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SAMPLES_DIR,
    IMDB_TABLES,
    PGConfig,
    TABLE_TO_ALIAS,
    add_pg_args,
    connect_pg,
    pg_config_from_args,
)
from lca.db.parser import parse_sql
from lca.db.predict import (
    DEFAULT_ATTN_CKPT,
    DEFAULT_MSCN_CKPT,
    CardinalityPredictor,
    compute_qerror,
    estimate_pg_cardinality,
    execute_ground_truth,
)

ESTIMATORS = ("postgres", "mscn", "attn")
ESTIMATOR_LABELS = {
    "postgres": "PostgreSQL",
    "mscn": "MSCN",
    "attn": "AttentionMSCN",
}
ESTIMATOR_COLORS = {
    "postgres": "#2c7fb8",
    "mscn": "#6c757d",
    "attn": "#e67e22",
}


def qerror_summary(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median": None, "mean": None, "p90": None, "p95": None, "p99": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    p50, p90, p95, p99 = np.percentile(arr, [50, 90, 95, 99])
    return {
        "n": int(len(arr)),
        "median": round(float(p50), 4),
        "mean": round(float(arr.mean()), 4),
        "p90": round(float(p90), 4),
        "p95": round(float(p95), 4),
        "p99": round(float(p99), 4),
        "max": round(float(arr.max()), 4),
    }


def timing_summary(values: list[float]) -> dict:
    if not values:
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


def _canonical_signature(tables: list[str], joins: list[str], preds: list[list[str]]) -> tuple:
    j_norm = tuple(sorted(j for j in joins if j))
    p_norm = tuple(sorted(tuple(p) for p in preds if len(p) == 3))
    return (tuple(sorted(tables)), j_norm, p_norm)


def _load_existing_signatures() -> set[tuple]:
    sigs: set[tuple] = set()
    for prefix in (ROOT / "data" / "train", *(ROOT / "workloads" / w for w in WORKLOADS)):
        t, j, p, _ = _read_csv(prefix)
        for qt, qj, qp in zip(t, j, p):
            sigs.add(_canonical_signature(qt, qj, qp))
    return sigs


def _load_col_ranges() -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    with open(ROOT / "data" / "column_min_max_vals.csv") as f:
        for row in csv.DictReader(f):
            out[row["name"]] = (int(float(row["min"])), int(float(row["max"])))
    return out


def generate_unseen_workload(
    pg_conn,
    *,
    seed: int = 2026,
    per_join_count: int = 30,
    zero_card_target: int = 12,
    timeout_ms: int = 30_000,
    out_dir: Path = DEFAULT_RESULTS_DIR,
) -> list[dict]:
    """Generate a deterministic set of unseen SQL queries spanning 0-4 joins & edge cases.

    Guarantees none of the generated queries appear in data/train.csv or existing workloads.
    Executes every query against PostgreSQL to obtain exact ground-truth cardinality.
    """
    existing_sigs = _load_existing_signatures()
    rng = random.Random(seed)
    other_tables = [t for t in IMDB_TABLES if t != "title"]

    # Realistic value pools sampled from IMDb ranges to produce diverse selectivities.
    year_vals = list(range(1915, 2018))
    kind_vals = [1, 2, 3, 4, 6, 7]
    company_type_vals = [1, 2]
    role_vals = list(range(1, 12))
    mi_info_vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 18, 98, 105]
    mi_idx_info_vals = [99, 100, 101, 112, 113]

    # Sample real high-cardinality IDs from PostgreSQL so equality predicates match real data
    # while still being completely unseen combinations.
    with pg_conn.cursor() as cur:
        cur.execute("SELECT company_id FROM movie_companies WHERE id % 5000 = 17 LIMIT 200;")
        company_ids = [int(r[0]) for r in cur.fetchall()]
        cur.execute("SELECT keyword_id FROM movie_keyword WHERE id % 8000 = 23 LIMIT 200;")
        keyword_ids = [int(r[0]) for r in cur.fetchall()]
        cur.execute("SELECT person_id FROM cast_info WHERE id % 50000 = 31 LIMIT 200;")
        person_ids = [int(r[0]) for r in cur.fetchall()]

    def build_preds_for_tables(chosen_tables: list[str], n_preds: int, explicit_style: bool) -> list[str]:
        """Create realistic numerical predicates (including range pairs on production_year)."""
        preds: list[str] = []
        # Optionally build a 2-predicate range on title.production_year.
        if "title" in chosen_tables and n_preds >= 2 and rng.random() < 0.45:
            y1 = rng.randint(1950, 2008)
            y2 = y1 + rng.randint(2, 12)
            alias = "m" if explicit_style else "t"
            preds.append(f"{alias}.production_year > {y1}")
            preds.append(f"{alias}.production_year < {y2}")

        while len(preds) < n_preds:
            tbl = rng.choice(chosen_tables)
            alias = {"title": "m", "movie_companies": "c"}.get(tbl, TABLE_TO_ALIAS[tbl]) if explicit_style else TABLE_TO_ALIAS[tbl]
            if tbl == "title":
                if rng.random() < 0.65:
                    op = rng.choice((">", "<", "="))
                    preds.append(f"{alias}.production_year {op} {rng.choice(year_vals)}")
                else:
                    op = rng.choice(("=", "<", ">"))
                    val = rng.choice(kind_vals)
                    if op == "<" and val == 1:
                        val = 4
                    if op == ">" and val == 7:
                        val = 3
                    preds.append(f"{alias}.kind_id {op} {val}")
            elif tbl == "movie_companies":
                if rng.random() < 0.5:
                    preds.append(f"{alias}.company_type_id = {rng.choice(company_type_vals)}")
                else:
                    op = rng.choice(("=", "<", ">"))
                    preds.append(f"{alias}.company_id {op} {rng.choice(company_ids)}")
            elif tbl == "cast_info":
                if rng.random() < 0.55:
                    op = rng.choice(("=", "<", ">"))
                    val = rng.choice(role_vals)
                    if op == "<" and val == 1:
                        val = 5
                    if op == ">" and val == 11:
                        val = 4
                    preds.append(f"{alias}.role_id {op} {val}")
                else:
                    op = rng.choice(("=", "<", ">"))
                    preds.append(f"{alias}.person_id {op} {rng.choice(person_ids)}")
            elif tbl == "movie_info":
                op = rng.choice(("=", "<", ">"))
                preds.append(f"{alias}.info_type_id {op} {rng.choice(mi_info_vals)}")
            elif tbl == "movie_info_idx":
                op = rng.choice(("=", "<", ">"))
                val = rng.choice(mi_idx_info_vals)
                if op == "<" and val == 99:
                    val = 101
                if op == ">" and val == 113:
                    val = 100
                preds.append(f"{alias}.info_type_id {op} {val}")
            elif tbl == "movie_keyword":
                op = rng.choice(("=", "<", ">"))
                preds.append(f"{alias}.keyword_id {op} {rng.choice(keyword_ids)}")
        return preds

    def build_sql(chosen_tables: list[str], preds: list[str], explicit_join: bool) -> str:
        if explicit_join and len(chosen_tables) > 1:
            # Ensure title is first for clean explicit INNER JOIN syntax, and exercise custom aliases!
            ordered = ["title"] + [t for t in chosen_tables if t != "title"]
            alias_for = lambda t: {"title": "m", "movie_companies": "c"}.get(t, TABLE_TO_ALIAS[t])
            from_parts = [f"title {alias_for('title')}"]
            for ot in ordered[1:]:
                a = alias_for(ot)
                # Mix join operand direction to also test join normalization live.
                if rng.random() < 0.5:
                    from_parts.append(f"INNER JOIN {ot} {a} ON {a}.movie_id = {alias_for('title')}.id")
                else:
                    from_parts.append(f"INNER JOIN {ot} {a} ON {alias_for('title')}.id = {a}.movie_id")
            sql = "SELECT COUNT(*) FROM " + " ".join(from_parts)
            if preds:
                sql += " WHERE " + " AND ".join(preds)
            return sql + ";"
        else:
            from_parts = [f"{t} {TABLE_TO_ALIAS[t]}" for t in chosen_tables]
            join_preds = (
                [
                    f"t.id = {TABLE_TO_ALIAS[t]}.movie_id"
                    for t in chosen_tables
                    if t != "title"
                ]
                if len(chosen_tables) > 1
                else []
            )
            all_where = join_preds + preds
            sql = "SELECT COUNT(*) FROM " + ", ".join(from_parts)
            if all_where:
                sql += " WHERE " + " AND ".join(all_where)
            return sql + ";"

    generated: list[dict] = []
    seen_new: set[tuple] = set()

    def try_accept(sql: str, *, require_positive: bool | None = None, tag: str = "random") -> bool:
        pq = parse_sql(sql)
        sig = _canonical_signature(list(pq.tables), pq.joins_for_encoding(), pq.predicates_for_encoding())
        if sig in existing_sigs or sig in seen_new:
            return False
        # Avoid ultra-heavy 4-join queries with huge estimated cardinality that might time out.
        pg_est, _, _ = estimate_pg_cardinality(pg_conn, pq)
        if pg_est > 150_000_000:
            return False
        try:
            with pg_conn.cursor() as cur:
                cur.execute(f"SET statement_timeout = {int(timeout_ms)}")
            actual, gt_ms = execute_ground_truth(pg_conn, pq)
        except Exception:
            pg_conn.rollback()
            return False
        if require_positive is True and actual == 0:
            return False
        if require_positive is False and actual != 0:
            return False
        seen_new.add(sig)
        generated.append(
            {
                "sql": sql,
                "actual": actual,
                "ground_truth_exec_ms": round(gt_ms, 3),
                "num_joins": pq.num_joins,
                "num_predicates": pq.num_predicates,
                "tag": tag,
            }
        )
        return True

    # 1. Stratified positive-cardinality queries across 0..4 joins.
    for n_joins in range(5):
        accepted = 0
        attempts = 0
        while accepted < per_join_count and attempts < per_join_count * 25:
            attempts += 1
            if n_joins == 0:
                chosen = [rng.choice(IMDB_TABLES)]
            else:
                chosen = ["title"] + rng.sample(other_tables, n_joins)
            # For 3-4 joins, enforce at least 2 predicates so queries run fast and test realistic filtering.
            min_p = 0 if n_joins <= 1 else (1 if n_joins == 2 else 2)
            max_p = min(5, max(2, n_joins + 2))
            n_preds = rng.randint(min_p, max_p)
            explicit_style = (n_joins >= 1) and (rng.random() < 0.45)
            preds = build_preds_for_tables(chosen, n_preds, explicit_style)
            sql = build_sql(chosen, preds, explicit_style)
            if try_accept(sql, require_positive=True, tag=f"unseen_{n_joins}j"):
                accepted += 1
        print(f"  Generated {accepted}/{per_join_count} unseen positive queries with {n_joins} join(s)", flush=True)

    # 2. Dedicated zero-cardinality unseen queries (to test & report zero-card behavior separately).
    zero_candidates = [
        "SELECT COUNT(*) FROM title t WHERE t.production_year > 2025;",
        "SELECT COUNT(*) FROM title t WHERE t.production_year < 1875;",
        "SELECT COUNT(*) FROM title t WHERE t.production_year > 2010 AND t.production_year < 2000;",
        "SELECT COUNT(*) FROM title t WHERE t.kind_id = 5;",
        "SELECT COUNT(*) FROM movie_info_idx mi_idx WHERE mi_idx.info_type_id = 105;",
        "SELECT COUNT(*) FROM title t INNER JOIN movie_companies mc ON t.id = mc.movie_id WHERE t.production_year > 2022 AND mc.company_type_id = 2;",
        "SELECT COUNT(*) FROM title t INNER JOIN movie_info_idx mi_idx ON t.id = mi_idx.movie_id WHERE t.production_year < 1885 AND mi_idx.info_type_id = 112;",
        "SELECT COUNT(*) FROM title t INNER JOIN movie_keyword mk ON t.id = mk.movie_id WHERE t.production_year = 1880 AND mk.keyword_id = 8200;",
        "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id JOIN movie_info_idx mi_idx ON t.id = mi_idx.movie_id WHERE t.kind_id = 7 AND mi_idx.info_type_id = 112 AND t.production_year < 1920;",
        "SELECT COUNT(*) FROM title t JOIN cast_info ci ON t.id = ci.movie_id WHERE t.production_year < 1885 AND ci.role_id = 11;",
        "SELECT COUNT(*) FROM title t JOIN movie_info mi ON t.id = mi.movie_id WHERE t.production_year > 2020 AND mi.info_type_id = 16;",
        "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id JOIN movie_keyword mk ON t.id = mk.movie_id WHERE t.production_year > 2015 AND mc.company_type_id = 2 AND mk.keyword_id = 117;",
        "SELECT COUNT(*) FROM title t JOIN cast_info ci ON t.id = ci.movie_id JOIN movie_info_idx mi_idx ON t.id = mi_idx.movie_id WHERE t.production_year = 1890 AND mi_idx.info_type_id = 113 AND ci.role_id = 9;",
        "SELECT COUNT(*) FROM movie_companies mc WHERE mc.company_type_id > 2;",
        "SELECT COUNT(*) FROM cast_info ci WHERE ci.role_id > 11;",
    ]
    z_accepted = 0
    for sql in zero_candidates:
        if z_accepted >= zero_card_target:
            break
        if try_accept(sql, require_positive=False, tag="zero_card"):
            z_accepted += 1
    print(f"  Generated {z_accepted} unseen zero-cardinality queries", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "unseen_queries.sql").write_text("\n".join(q["sql"] for q in generated) + "\n", encoding="utf-8")
    (out_dir / "unseen_ground_truth.json").write_text(json.dumps(generated, indent=2), encoding="utf-8")
    return generated


def evaluate_workload(
    name: str,
    queries: list[dict],
    predictor: CardinalityPredictor,
    pg_conn,
    *,
    gt_timing_sample: int = 0,
    gt_timeout_ms: int = 30_000,
) -> dict:
    """Evaluate PostgreSQL, MSCN, and AttentionMSCN on one workload with full warm timings."""
    per_query = []
    timings = {
        "parse": [],
        "bitmaps": [],
        "encode": [],
        "mscn_infer": [],
        "attn_infer": [],
        "mscn_total": [],
        "attn_total": [],
        "pg_explain_wall": [],
        "pg_planning_reported": [],
        "ground_truth_exec": [],
    }

    # Optional ground-truth execution timing sample for pre-labeled workloads.
    gt_indices: set[int] = set()
    gt_timeouts = 0
    if gt_timing_sample > 0:
        if gt_timing_sample >= len(queries):
            gt_indices = set(range(len(queries)))
        else:
            rng = random.Random(123)
            # Sample queries with reasonable cardinality to avoid multi-minute 464B-row scans.
            candidates = [i for i, q in enumerate(queries) if q.get("actual", 0) <= 50_000_000]
            gt_indices = set(rng.sample(candidates, min(gt_timing_sample, len(candidates))))

    t_start = time.time()
    for idx, q in enumerate(queries):
        sql = q["sql"]
        actual = int(q["actual"])
        res = predictor.predict_one(sql, pg_conn=pg_conn, execute=False, inspect=False)

        gt_ms = q.get("ground_truth_exec_ms")
        if gt_ms is None and idx in gt_indices:
            try:
                with pg_conn.cursor() as cur:
                    cur.execute(f"SET statement_timeout = {int(gt_timeout_ms)}")
                pq = parse_sql(sql)
                _, gt_ms = execute_ground_truth(pg_conn, pq)
            except Exception:
                pg_conn.rollback()
                gt_ms = None
                gt_timeouts += 1

        qerrs = {}
        shifted_qerrs = {}
        for est_name in ESTIMATORS:
            est_val = res.estimates[est_name]
            assert est_val is not None
            qe, sqe = compute_qerror(est_val, actual)
            qerrs[est_name] = qe
            shifted_qerrs[est_name] = sqe

        any_zero_sample = any(cnt == 0 for cnt in res.sample_matches.values())
        per_query.append(
            {
                "index": idx,
                "sql": sql,
                "num_joins": len(res.joins),
                "num_predicates": len(res.predicates),
                "any_zero_sample_match": any_zero_sample,
                "sample_matches": res.sample_matches,
                "actual": actual,
                "estimates": {k: round(float(res.estimates[k]), 2) for k in ESTIMATORS},
                "qerrors": {k: (round(float(v), 4) if v is not None else None) for k, v in qerrs.items()},
                "shifted_qerrors": {k: round(float(v), 4) for k, v in shifted_qerrs.items()},
            }
        )

        for key in ("parse", "bitmaps", "encode", "mscn_infer", "attn_infer",
                    "mscn_total", "attn_total", "pg_explain_wall", "pg_planning_reported"):
            v = res.timings_ms[key]
            if v is not None:
                timings[key].append(v)
        if gt_ms is not None:
            timings["ground_truth_exec"].append(float(gt_ms))

    # Split positive-cardinality and zero-cardinality queries cleanly.
    pos = [r for r in per_query if r["actual"] >= 1]
    zeros = [r for r in per_query if r["actual"] == 0]

    def agg_for(records: list[dict], use_shifted: bool = False) -> dict[str, dict]:
        key = "shifted_qerrors" if use_shifted else "qerrors"
        return {
            est: qerror_summary([r[key][est] for r in records if r[key][est] is not None])
            for est in ESTIMATORS
        }

    # Group by joins (0, 1, 2, 3, 4)
    join_counts = sorted({r["num_joins"] for r in pos})
    by_joins = {str(k): agg_for([r for r in pos if r["num_joins"] == k]) for k in join_counts}

    # Group by predicates (0, 1, 2, 3, 4+)
    def pred_bucket(n: int) -> str:
        return "4+" if n >= 4 else str(n)

    pred_buckets = sorted({pred_bucket(r["num_predicates"]) for r in pos}, key=lambda s: 99 if s == "4+" else int(s))
    by_predicates = {b: agg_for([r for r in pos if pred_bucket(r["num_predicates"]) == b]) for b in pred_buckets}

    # Group by sample-match condition (no sampled rows qualify on >=1 table vs all tables match >=1 row)
    by_zero_sample = {
        "zero_sample_match": agg_for([r for r in pos if r["any_zero_sample_match"]]),
        "nonzero_sample_match": agg_for([r for r in pos if not r["any_zero_sample_match"]]),
    }

    # Dedicated zero-cardinality report
    zero_report = {
        "n": len(zeros),
        "convention": "Standard q-error is undefined for actual=0; reported separately using shifted q-error = max(pred, 1) / max(actual, 1) = max(pred, 1).",
        "shifted_qerror": agg_for(zeros, use_shifted=True) if zeros else None,
        "predictions": (
            {
                est: qerror_summary([r["estimates"][est] for r in zeros])
                for est in ESTIMATORS
            }
            if zeros
            else None
        ),
    }

    summary = {
        "workload": name,
        "total_queries": len(per_query),
        "positive_queries": len(pos),
        "zero_cardinality_queries": len(zeros),
        "eval_wall_seconds": round(time.time() - t_start, 2),
        "overall": agg_for(pos),
        "by_joins": by_joins,
        "by_predicates": by_predicates,
        "by_sample_match": by_zero_sample,
        "zero_cardinality": zero_report,
        "gt_timing_attempted": len(gt_indices) if gt_indices else sum(1 for q in queries if q.get("ground_truth_exec_ms") is not None),
        "gt_timing_timeouts": gt_timeouts,
        "gt_timeout_ms": gt_timeout_ms,
        "timings": {k: timing_summary(v) for k, v in timings.items()},
    }

    print(f"\n=== Benchmark Summary: {name} (n={len(pos)} positive, {len(zeros)} zero-card) ===", flush=True)
    print(f"{'Estimator':15s} {'Median':>8s} {'P90':>9s} {'P95':>10s} {'P99':>10s} {'Max':>12s} {'Mean':>10s}", flush=True)
    for est in ESTIMATORS:
        o = summary["overall"][est]
        if o["n"] == 0:
            continue
        print(
            f"{ESTIMATOR_LABELS[est]:15s} {o['median']:8.2f} {o['p90']:9.2f} "
            f"{o['p95']:10.2f} {o['p99']:10.2f} {o['max']:12.1f} {o['mean']:10.2f}",
            flush=True,
        )
    return summary


def write_csv_and_markdown(report: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_rows = [
        ["workload", "group_type", "group_value", "estimator", "n", "median", "mean", "p90", "p95", "p99", "max"]
    ]
    for w_name, w in report["workloads"].items():
        for est in ESTIMATORS:
            o = w["overall"][est]
            csv_rows.append([w_name, "overall", "all", est, o["n"], o["median"], o["mean"], o["p90"], o["p95"], o["p99"], o["max"]])
        for j, d in w["by_joins"].items():
            for est in ESTIMATORS:
                o = d[est]
                csv_rows.append([w_name, "by_joins", j, est, o["n"], o["median"], o["mean"], o["p90"], o["p95"], o["p99"], o["max"]])
        for p, d in w["by_predicates"].items():
            for est in ESTIMATORS:
                o = d[est]
                csv_rows.append([w_name, "by_predicates", p, est, o["n"], o["median"], o["mean"], o["p90"], o["p95"], o["p99"], o["max"]])
        for sm, d in w["by_sample_match"].items():
            for est in ESTIMATORS:
                o = d[est]
                csv_rows.append([w_name, "by_sample_match", sm, est, o["n"], o["median"], o["mean"], o["p90"], o["p95"], o["p99"], o["max"]])

    with open(out_dir / "benchmark_summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)

    # Latency CSV
    lat_rows = [["workload", "stage", "n", "mean_ms", "median_ms", "p95_ms", "p99_ms"]]
    for w_name, w in report["workloads"].items():
        for stage, t in w["timings"].items():
            lat_rows.append([w_name, stage, t["n"], t["mean_ms"], t["median_ms"], t["p95_ms"], t["p99_ms"]])
    with open(out_dir / "benchmark_latency.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(lat_rows)

    # Human-readable Markdown summary
    md = [
        "# PostgreSQL vs MSCN vs AttentionMSCN Benchmark Summary",
        "",
        f"- **Device**: `{report['device']}`",
        f"- **Model + Sample Cold-Start Load Time**: `{report['model_load_time_ms']:.1f} ms`",
        f"- **Sample Fingerprint**: `{report['sample_fingerprint']}`",
        "",
        "## Overall Q-Error (positive-cardinality queries, true >= 1)",
        "",
        "| Workload | Estimator | n | Median | Mean | P90 | P95 | P99 | Max |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for w_name, w in report["workloads"].items():
        for est in ESTIMATORS:
            o = w["overall"][est]
            if o["n"] == 0:
                continue
            md.append(
                f"| {w_name} | {ESTIMATOR_LABELS[est]} | {o['n']} | {o['median']:.2f} | {o['mean']:.2f} | "
                f"{o['p90']:.2f} | {o['p95']:.2f} | {o['p99']:.2f} | {o['max']:,.1f} |"
            )

    md += [
        "",
        "## Q-Error Grouped by Number of Joins (P95 / Median)",
        "",
        "| Workload | Joins | n | PG Median / P95 | MSCN Median / P95 | Attn Median / P95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    def _mp(o):
        return "—" if o["n"] == 0 else f"{o['median']:.2f} / {o['p95']:.2f}"
    for w_name, w in report["workloads"].items():
        for j in sorted(w["by_joins"], key=int):
            d = w["by_joins"][j]
            md.append(
                f"| {w_name} | {j} | {d['postgres']['n']} | {_mp(d['postgres'])} | {_mp(d['mscn'])} | {_mp(d['attn'])} |"
            )

    md += [
        "",
        "## Q-Error Grouped by Number of Predicates (P95 / Median)",
        "",
        "| Workload | Predicates | n | PG Median / P95 | MSCN Median / P95 | Attn Median / P95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for w_name, w in report["workloads"].items():
        for p in sorted(w["by_predicates"], key=lambda s: 99 if s == "4+" else int(s)):
            d = w["by_predicates"][p]
            md.append(
                f"| {w_name} | {p} | {d['postgres']['n']} | {_mp(d['postgres'])} | {_mp(d['mscn'])} | {_mp(d['attn'])} |"
            )

    md += [
        "",
        "## Performance When No Sampled Rows Qualify (Zero-Sample-Match vs Non-Zero)",
        "",
        "| Workload | Bucket | n | PG Median / P95 | MSCN Median / P95 | Attn Median / P95 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for w_name, w in report["workloads"].items():
        for bucket in ("zero_sample_match", "nonzero_sample_match"):
            d = w["by_sample_match"][bucket]
            if d["postgres"]["n"] == 0:
                continue
            md.append(
                f"| {w_name} | {bucket} | {d['postgres']['n']} | {_mp(d['postgres'])} | {_mp(d['mscn'])} | {_mp(d['attn'])} |"
            )

    zero_ws = [(w_name, w["zero_cardinality"]) for w_name, w in report["workloads"].items() if w["zero_cardinality"]["n"] > 0]
    if zero_ws:
        md += [
            "",
            "## Zero-Cardinality Queries (reported separately; shifted q-error = max(pred, 1) / 1)",
            "",
            "| Workload | Estimator | n | Median Shifted Q-err | Mean Shifted Q-err | P95 Shifted Q-err | Max Shifted Q-err |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for w_name, z in zero_ws:
            for est in ESTIMATORS:
                o = z["shifted_qerror"][est]
                md.append(
                    f"| {w_name} | {ESTIMATOR_LABELS[est]} | {o['n']} | {o['median']:.2f} | "
                    f"{o['mean']:.2f} | {o['p95']:.2f} | {o['max']:,.1f} |"
                )

    md += [
        "",
        "## Warm Per-Query Latency Breakdown (median ms)",
        "",
        "| Workload | Parse | Bitmaps | Encode | MSCN NN | Attn NN | MSCN Total | Attn Total | PG EXPLAIN | PG Plan (reported) | Actual Exec |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _m(t, k):
        v = t[k]["median_ms"]
        return "—" if v is None else f"{v:.3f}"
    for w_name, w in report["workloads"].items():
        t = w["timings"]
        md.append(
            f"| {w_name} | {_m(t, 'parse')} | {_m(t, 'bitmaps')} | {_m(t, 'encode')} | "
            f"{_m(t, 'mscn_infer')} | {_m(t, 'attn_infer')} | {_m(t, 'mscn_total')} | "
            f"{_m(t, 'attn_total')} | {_m(t, 'pg_explain_wall')} | {_m(t, 'pg_planning_reported')} | "
            f"{_m(t, 'ground_truth_exec')} |"
        )

    (out_dir / "BENCHMARK_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def generate_plots(report: dict, fig_dir: Path = DEFAULT_FIGURES_DIR) -> list[Path]:
    """Generate clean comparison plots (PNG + PDF) for accuracy and latency."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "--", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def _save(fig, stem: str) -> None:
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = fig_dir / f"{stem}.{ext}"
            fig.savefig(p)
            saved.append(p)
        plt.close(fig)

    workloads = list(report["workloads"].keys())

    # Figure 1: Overall Median, P95, and P99 Q-error across all 4 workloads
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, metric, title in zip(
        axes,
        ("median", "p95", "p99"),
        ("(a) Median Q-error", "(b) 95th Percentile Q-error", "(c) 99th Percentile Q-error"),
    ):
        x = np.arange(len(workloads))
        width = 0.26
        for i, est in enumerate(ESTIMATORS):
            vals = [report["workloads"][w]["overall"][est][metric] for w in workloads]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=ESTIMATOR_LABELS[est], color=ESTIMATOR_COLORS[est])
            for bar, v in zip(bars, vals):
                if v is not None:
                    lbl = f"{v:.1f}" if v < 100 else f"{v:,.0f}"
                    ax.text(bar.get_x() + bar.get_width() / 2, v * 1.08, lbl, ha="center", va="bottom", fontsize=7.5)
        ax.set_yscale("log")
        top_val = max(
            v for est in ESTIMATORS for w in workloads
            if (v := report["workloads"][w]["overall"][est][metric]) is not None
        )
        ax.set_ylim(bottom=1.0 if metric == "median" else None, top=top_val * (1.8 if metric == "median" else 2.8))
        ax.set_xticks(x, workloads)
        ax.set(ylabel="Q-error (log scale)", title=title)
        if metric == "median":
            ax.legend(loc="upper left", framealpha=0.92)
    _save(fig, "fig_db1_qerror_overview")

    # Figure 2: P95 Q-error by number of joins on scale & unseen
    join_workloads = [w for w in ("scale", "unseen") if w in report["workloads"]]
    if join_workloads:
        fig, axes = plt.subplots(1, len(join_workloads), figsize=(6.2 * len(join_workloads), 4.2))
        if len(join_workloads) == 1:
            axes = [axes]
        for ax, w in zip(axes, join_workloads):
            bj = report["workloads"][w]["by_joins"]
            ks = sorted(bj.keys(), key=int)
            xs = [int(k) for k in ks]
            for est, marker, ls in (("postgres", "o", "--"), ("mscn", "s", "-."), ("attn", "^", "-")):
                ys = [bj[k][est]["p95"] for k in ks]
                ax.plot(xs, ys, marker=marker, linestyle=ls, linewidth=2.0, markersize=6,
                        color=ESTIMATOR_COLORS[est], label=ESTIMATOR_LABELS[est])
            if max(xs) >= 3:
                ax.axvline(2.5, color="#444", linestyle=":", linewidth=1.2)
            ax.set_yscale("log")
            xlabels = [f"{k}\n(n={bj[k]['postgres']['n']})" for k in ks]
            ax.set_xticks(xs, xlabels)
            ax.set(xlabel="Number of joins", ylabel="95th percentile Q-error (log scale)",
                   title=f"{w}: P95 Q-error by join count")
            ax.legend(loc="upper left", framealpha=0.92)
        _save(fig, "fig_db2_qerror_by_joins")

    # Figure 3: Q-error by predicates (synthetic) & zero-sample-match analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    w_pred = "synthetic" if "synthetic" in report["workloads"] else workloads[0]
    bp = report["workloads"][w_pred]["by_predicates"]
    pkeys = sorted(bp.keys(), key=lambda s: 99 if s == "4+" else int(s))
    x = np.arange(len(pkeys))
    width = 0.26
    for i, est in enumerate(ESTIMATORS):
        ys = [bp[k][est]["p95"] for k in pkeys]
        ax1.bar(x + (i - 1) * width, ys, width, label=ESTIMATOR_LABELS[est], color=ESTIMATOR_COLORS[est])
    ax1.set_yscale("log")
    ax1.set_xticks(x, [f"{k}\n(n={bp[k]['postgres']['n']})" for k in pkeys])
    ax1.set(xlabel="Number of predicates", ylabel="95th percentile Q-error (log scale)",
            title=f"(a) {w_pred}: P95 Q-error by predicate count")
    ax1.legend(loc="upper left", framealpha=0.92)

    # Panel (b): zero-sample-match vs non-zero-sample-match P95 across workloads
    z_ws = [w for w in workloads if report["workloads"][w]["by_sample_match"]["zero_sample_match"]["postgres"]["n"] > 0]
    if z_ws:
        x2 = np.arange(len(z_ws))
        for i, est in enumerate(ESTIMATORS):
            ys = [report["workloads"][w]["by_sample_match"]["zero_sample_match"][est]["p95"] for w in z_ws]
            bars = ax2.bar(x2 + (i - 1) * width, ys, width, label=ESTIMATOR_LABELS[est], color=ESTIMATOR_COLORS[est])
            for bar, v in zip(bars, ys):
                if v is not None:
                    lbl = f"{v:.1f}" if v < 100 else f"{v:,.0f}"
                    ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.08, lbl, ha="center", va="bottom", fontsize=7.5)
        ax2.set_yscale("log")
        z_top = max(
            v for est in ESTIMATORS for w in z_ws
            if (v := report["workloads"][w]["by_sample_match"]["zero_sample_match"][est]["p95"]) is not None
        )
        ax2.set_ylim(top=z_top * 2.8)
        ax2.set_xticks(x2, [
            f"{w}\n(n={report['workloads'][w]['by_sample_match']['zero_sample_match']['postgres']['n']})"
            for w in z_ws
        ])
        ax2.set(xlabel="Workload", ylabel="95th percentile Q-error (log scale)",
                title="(b) P95 Q-error when >=1 table has 0 sample matches")
        ax2.legend(loc="upper left", framealpha=0.92)
    _save(fig, "fig_db3_predicates_and_zero_samples")

    # Figure 4: Warm latency breakdown (stacked stages + PG EXPLAIN vs actual execution)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    w_lat = "job-light" if "job-light" in report["workloads"] else workloads[0]
    t = report["workloads"][w_lat]["timings"]
    parse_v = t["parse"]["median_ms"] or 0.0
    bm_v = t["bitmaps"]["median_ms"] or 0.0
    enc_v = t["encode"]["median_ms"] or 0.0
    mscn_nn = t["mscn_infer"]["median_ms"] or 0.0
    attn_nn = t["attn_infer"]["median_ms"] or 0.0
    pg_wall = t["pg_explain_wall"]["median_ms"] or 0.0

    labels_l = ["MSCN\n(total)", "AttentionMSCN\n(total)", "PostgreSQL\n(EXPLAIN)"]
    x_l = np.arange(len(labels_l))
    ax1.bar(x_l[:2], [parse_v, parse_v], 0.5, label="SQL Parse", color="#4c72b0")
    ax1.bar(x_l[:2], [bm_v, bm_v], 0.5, bottom=[parse_v, parse_v], label="Bitmap Gen", color="#55a868")
    ax1.bar(x_l[:2], [enc_v, enc_v], 0.5, bottom=[parse_v + bm_v] * 2, label="Feature Encode", color="#c44e52")
    ax1.bar(x_l[:2], [mscn_nn, attn_nn], 0.5, bottom=[parse_v + bm_v + enc_v] * 2, label="NN Inference", color="#dd8452")
    ax1.bar(x_l[2], pg_wall, 0.5, label="PG EXPLAIN (wall)", color=ESTIMATOR_COLORS["postgres"])
    ax1.set_xticks(x_l, labels_l)
    ax1.set(ylabel="Median latency per query (ms)", title=f"(a) Warm estimation latency breakdown ({w_lat})")
    ax1.legend(loc="upper right", framealpha=0.92)

    # Panel (b): Estimation latency vs actual query execution time (log scale) across workloads with GT timings
    gt_ws = [w for w in workloads if report["workloads"][w]["timings"]["ground_truth_exec"]["n"] > 0]
    if gt_ws:
        x_g = np.arange(len(gt_ws))
        w_bar = 0.2
        series = [
            ("MSCN total", "mscn_total", ESTIMATOR_COLORS["mscn"]),
            ("Attn total", "attn_total", ESTIMATOR_COLORS["attn"]),
            ("PG EXPLAIN", "pg_explain_wall", ESTIMATOR_COLORS["postgres"]),
            ("Actual COUNT(*)", "ground_truth_exec", "#2ca02c"),
        ]
        for i, (lbl, key, col) in enumerate(series):
            ys = [report["workloads"][w]["timings"][key]["median_ms"] for w in gt_ws]
            ax2.bar(x_g + (i - 1.5) * w_bar, ys, w_bar, label=lbl, color=col)
        ax2.set_yscale("log")
        gt_top = max(
            v for _, key, _ in series for w in gt_ws
            if (v := report["workloads"][w]["timings"][key]["median_ms"]) is not None
        )
        ax2.set_ylim(top=gt_top * 6.0)
        ax2.set_xticks(x_g, gt_ws)
        ax2.set(ylabel="Median latency (ms, log scale)", title="(b) Estimation vs actual execution latency")
        ax2.legend(loc="upper left", ncol=2, framealpha=0.92)
    _save(fig, "fig_db4_latency_breakdown")

    return saved


def run_benchmark(
    cfg: PGConfig,
    *,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    mscn_ckpt: Path = DEFAULT_MSCN_CKPT,
    attn_ckpt: Path = DEFAULT_ATTN_CKPT,
    device: str = "cpu",
    out_dir: Path = DEFAULT_RESULTS_DIR,
    fig_dir: Path = DEFAULT_FIGURES_DIR,
    unseen_per_join: int = 30,
    unseen_seed: int = 2026,
    gt_sample_size: int = 50,
    timeout_ms: int = 30_000,
) -> dict:
    predictor = CardinalityPredictor(
        samples_dir=samples_dir,
        mscn_ckpt=mscn_ckpt,
        attn_ckpt=attn_ckpt,
        device=device,
    )
    predictor.warmup(n_iters=5)
    print(
        f"Loaded models + samples on {predictor.device} in {predictor.load_time_ms:.1f} ms "
        f"(fingerprint={predictor.sample_store.fingerprint[:16]}...)",
        flush=True,
    )

    workloads_out: dict[str, dict] = {}
    with connect_pg(cfg, readonly=True, timeout_ms=timeout_ms) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            pg_version = cur.fetchone()[0]

        for w in WORKLOADS:
            sqls = [
                line.strip()
                for line in (ROOT / "workloads" / f"{w}.sql").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            _, _, _, labels = _read_csv(ROOT / "workloads" / w)
            assert len(sqls) == len(labels)
            q_list = [{"sql": s, "actual": int(y)} for s, y in zip(sqls, labels)]
            gt_n = len(q_list) if w == "job-light" else gt_sample_size
            workloads_out[w] = evaluate_workload(
                w, q_list, predictor, conn, gt_timing_sample=gt_n, gt_timeout_ms=timeout_ms
            )

        print("\n=== Generating and evaluating unseen SQL workload ===", flush=True)
        unseen_queries = generate_unseen_workload(
            conn,
            seed=unseen_seed,
            per_join_count=unseen_per_join,
            timeout_ms=timeout_ms,
            out_dir=out_dir,
        )
        workloads_out["unseen"] = evaluate_workload(
            "unseen", unseen_queries, predictor, conn, gt_timing_sample=0
        )

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pg_version": pg_version,
        "device": str(predictor.device),
        "model_load_time_ms": round(predictor.load_time_ms, 3),
        "sample_seed": predictor.sample_store.seed,
        "sample_fingerprint": predictor.sample_store.fingerprint,
        "mscn_ckpt": str(mscn_ckpt),
        "attn_ckpt": str(attn_ckpt),
        "workloads": workloads_out,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv_and_markdown(report, out_dir)
    plots = generate_plots(report, fig_dir)
    print(f"\nSaved benchmark report to {json_path} and {len(plots) // 2} plots to {fig_dir}.", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES_DIR)
    ap.add_argument("--mscn-ckpt", type=Path, default=DEFAULT_MSCN_CKPT)
    ap.add_argument("--attn-ckpt", type=Path, default=DEFAULT_ATTN_CKPT)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--unseen-per-join", type=int, default=30)
    ap.add_argument("--unseen-seed", type=int, default=2026)
    ap.add_argument("--gt-sample", type=int, default=50, help="Sample size for PG COUNT(*) timing on synthetic/scale.")
    ap.add_argument("--timeout-ms", type=int, default=15_000)
    add_pg_args(ap)
    args = ap.parse_args(argv)

    cfg = pg_config_from_args(args)
    run_benchmark(
        cfg,
        samples_dir=args.samples,
        mscn_ckpt=args.mscn_ckpt,
        attn_ckpt=args.attn_ckpt,
        device=args.device,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
        unseen_per_join=args.unseen_per_join,
        unseen_seed=args.unseen_seed,
        gt_sample_size=args.gt_sample,
        timeout_ms=args.timeout_ms,
    )


if __name__ == "__main__":
    main()
