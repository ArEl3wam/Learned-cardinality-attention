"""Exact ground-truth execution and independent evaluation workload generation.

Removes estimator-dependent selection bias (no PostgreSQL row-estimate cutoff),
uses `_grouped_star_count_sql` for exact cardinalities on expensive star joins,
records every rejected candidate query and its rejection reason, separates
execution timeouts from SQL/implementation errors, and freezes independent
dev and test workloads with cryptographic SHA-256 manifests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psycopg

from lca.config import ROOT, WORKLOADS
from lca.data import _read_csv
from lca.db import (
    DEFAULT_SAMPLES_DIR,
    IMDB_TABLES,
    PGConfig,
    TABLE_TO_ALIAS,
    add_pg_args,
    connect_pg,
    pg_config_from_args,
)
from lca.db.bitmaps import generate_bitmaps_for_parsed, write_bitmaps
from lca.db.parser import ParsedQuery, UnsupportedSQLError, parse_sql
from lca.db.samples import SampleStore
from lca.db.setup import _grouped_star_count_sql
from lca.research import (
    MANIFESTS_DIR,
    RESEARCH_WORKLOADS_DIR,
    TRAIN_MAX_CARDINALITY,
)
from lca.research.canonicalize import (
    CanonicalQuery,
    audit_overlap_for_records,
    canonicalize_parsed,
    canonicalize_query,
    canonicalize_sql,
    load_all_existing_signatures,
    load_train_val_signatures,
)


@dataclass
class GroundTruthOutcome:
    """Result of executing an exact cardinality query against PostgreSQL."""

    actual: int | None
    method: str                 # direct_count_star | exact_grouped_star_count | timeout | sql_error | implementation_error
    timed_out: bool
    exec_ms: float | None
    direct_timed_out: bool = False
    error_type: str | None = None
    error_message: str | None = None


class GroupedStarCountCache:
    """Exact star-join ground-truth evaluator backed by PostgreSQL per-table GROUP BY movie_id.

    Because `title.id` is a PRIMARY KEY, for any star join `title t JOIN R1 ... JOIN Rk`:
        COUNT(*) = SUM_{m in title_filtered} PROD_{i=1..k} count(R_i filtered where movie_id = m)

    Caching per-table `(table, canonical_local_preds) -> movie_id count array` (fetched directly
    from PostgreSQL) avoids re-scanning unfiltered 36M-row `cast_info` / 15M-row `movie_info`
    tables across hundreds of candidate 3- and 4-join queries while producing the exact same
    arbitrary-precision integer cardinality as `_grouped_star_count_sql`.
    """

    def __init__(self, pg_conn, *, max_title_id: int | None = None) -> None:
        if max_title_id is None:
            with pg_conn.cursor() as cur:
                cur.execute("SELECT MAX(id) FROM title;")
                max_title_id = int(cur.fetchone()[0])
        self.max_title_id = max_title_id
        self._title_masks: dict[tuple[str, ...], np.ndarray] = {}
        self._child_counts: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}

    def _get_title_mask(self, pg_conn, local_preds: tuple[str, ...]) -> np.ndarray:
        if local_preds not in self._title_masks:
            mask = np.zeros(self.max_title_id + 1, dtype=np.bool_)
            where = f" WHERE {' AND '.join(local_preds)}" if local_preds else ""
            with pg_conn.cursor() as cur:
                cur.execute(f"SELECT id FROM title{where};")
                rows = cur.fetchall()
            if rows:
                ids = np.fromiter((int(r[0]) for r in rows), dtype=np.int64, count=len(rows))
                mask[ids] = True
            # Cache unfiltered or reusable single-predicate masks (keep memory bounded).
            if len(local_preds) <= 1 and len(self._title_masks) < 64:
                self._title_masks[local_preds] = mask
            return mask
        return self._title_masks[local_preds]

    def _get_child_counts(self, pg_conn, base_table: str, local_preds: tuple[str, ...]) -> np.ndarray:
        key = (base_table, local_preds)
        if key not in self._child_counts:
            counts = np.zeros(self.max_title_id + 1, dtype=np.int64)
            clauses = ["movie_id IS NOT NULL", *local_preds]
            where = f" WHERE {' AND '.join(clauses)}"
            with pg_conn.cursor() as cur:
                cur.execute(f"SELECT movie_id, COUNT(*) FROM {base_table}{where} GROUP BY movie_id;")
                rows = cur.fetchall()
            if rows:
                arr = np.asarray(rows, dtype=np.int64)
                valid = (arr[:, 0] >= 0) & (arr[:, 0] <= self.max_title_id)
                if np.any(valid):
                    counts[arr[valid, 0]] = arr[valid, 1]
            # Cache unfiltered tables and frequent single-predicate tables (bounded to ~32 arrays = ~640 MB).
            if len(local_preds) == 0 or (len(local_preds) == 1 and len(self._child_counts) < 32):
                self._child_counts[key] = counts
            return counts
        return self._child_counts[key]

    def execute(self, pg_conn, parsed: ParsedQuery) -> int | None:
        if parsed.num_joins == 0 or "title t" not in parsed.tables:
            return None
        by_alias: dict[str, list[str]] = {}
        for p in parsed.predicates:
            by_alias.setdefault(p.alias, []).append(f"{p.col_name} {p.op} {p.raw_value}")
        for alias in by_alias:
            by_alias[alias].sort()

        t_preds = tuple(by_alias.get("t", ()))
        t_mask = self._get_title_mask(pg_conn, t_preds)
        active_ids = np.flatnonzero(t_mask)
        if len(active_ids) == 0:
            return 0

        # Accumulate product in float64? NO — exact integer arithmetic via Python big ints when
        # max possible product could exceed int64, or int64 when safely bounded!
        child_vecs = []
        for tbl_str in parsed.tables:
            base_table, alias = tbl_str.split(" ", 1)
            if alias == "t":
                continue
            c_preds = tuple(by_alias.get(alias, ()))
            c_full = self._get_child_counts(pg_conn, base_table, c_preds)
            c_sub = c_full[active_ids]
            nonzero = c_sub > 0
            if not np.any(nonzero):
                return 0
            active_ids = active_ids[nonzero]
            child_vecs = [v[nonzero] for v in child_vecs]
            child_vecs.append(c_sub[nonzero])

        if not child_vecs:
            return int(len(active_ids))

        # Check safe int64 upper bound before multiplying; fall back to object big-int if needed.
        max_prod = 1
        for v in child_vecs:
            max_prod *= int(v.max())
        if max_prod * len(active_ids) < (1 << 62):
            prod = child_vecs[0].astype(np.int64, copy=True)
            for v in child_vecs[1:]:
                prod *= v
            return int(prod.sum())
        prod_obj = child_vecs[0].astype(object)
        for v in child_vecs[1:]:
            prod_obj = prod_obj * v.astype(object)
        return int(prod_obj.sum())


def execute_exact_cardinality(
    pg_conn,
    parsed: ParsedQuery,
    *,
    direct_timeout_ms: int = 5_000,
    grouped_timeout_ms: int = 60_000,
    grouped_cache: GroupedStarCountCache | None = None,
) -> GroundTruthOutcome:
    """Obtain exact cardinality without estimator-dependent filtering.

    1. Executes `parsed.count_sql` under `direct_timeout_ms`.
    2. If PostgreSQL raises `QueryCanceled` (ordinary execution timeout) and the query
       is a star join rooted at `title`, falls back to `_grouped_star_count_sql` under
       `grouped_timeout_ms`, which computes the exact same integer cardinality via
       per-table `GROUP BY movie_id` counts.
    3. Separates ordinary timeouts (`method='timeout'`), PostgreSQL SQL errors
       (`method='sql_error'`), and Python/implementation errors (`method='implementation_error'`).
    """
    try:
        with pg_conn.cursor() as cur:
            cur.execute(f"SET statement_timeout = {int(direct_timeout_ms)}")
            t0 = time.perf_counter()
            cur.execute(parsed.count_sql)
            actual = int(cur.fetchone()[0])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return GroundTruthOutcome(
            actual=actual,
            method="direct_count_star",
            timed_out=False,
            exec_ms=round(elapsed_ms, 3),
            direct_timed_out=False,
        )
    except psycopg.errors.QueryCanceled:
        pg_conn.rollback()
    except psycopg.Error as exc:
        pg_conn.rollback()
        return GroundTruthOutcome(
            actual=None,
            method="sql_error",
            timed_out=False,
            exec_ms=None,
            direct_timed_out=False,
            error_type=type(exc).__name__,
            error_message=str(exc).strip()[:300],
        )
    except Exception as exc:
        try:
            pg_conn.rollback()
        except Exception:
            pass
        return GroundTruthOutcome(
            actual=None,
            method="implementation_error",
            timed_out=False,
            exec_ms=None,
            direct_timed_out=False,
            error_type=type(exc).__name__,
            error_message=str(exc).strip()[:300],
        )

    # Direct COUNT(*) timed out -> attempt algebraically exact grouped star count.
    if grouped_cache is not None and parsed.num_joins >= 1 and "title t" in parsed.tables:
        try:
            with pg_conn.cursor() as cur:
                cur.execute(f"SET statement_timeout = {int(grouped_timeout_ms)}")
            t0 = time.perf_counter()
            actual_cached = grouped_cache.execute(pg_conn, parsed)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if actual_cached is not None:
                return GroundTruthOutcome(
                    actual=int(actual_cached),
                    method="exact_grouped_star_count",
                    timed_out=False,
                    exec_ms=round(elapsed_ms, 3),
                    direct_timed_out=True,
                )
        except psycopg.errors.QueryCanceled:
            pg_conn.rollback()
            return GroundTruthOutcome(
                actual=None,
                method="timeout",
                timed_out=True,
                exec_ms=None,
                direct_timed_out=True,
                error_type="QueryCanceled",
                error_message=f"Both direct ({direct_timeout_ms} ms) and cached grouped ({grouped_timeout_ms} ms) timed out.",
            )
        except psycopg.Error as exc:
            pg_conn.rollback()
            return GroundTruthOutcome(
                actual=None,
                method="sql_error",
                timed_out=False,
                exec_ms=None,
                direct_timed_out=True,
                error_type=type(exc).__name__,
                error_message=str(exc).strip()[:300],
            )
        except Exception as exc:
            try:
                pg_conn.rollback()
            except Exception:
                pass
            return GroundTruthOutcome(
                actual=None,
                method="implementation_error",
                timed_out=False,
                exec_ms=None,
                direct_timed_out=True,
                error_type=type(exc).__name__,
                error_message=str(exc).strip()[:300],
            )

    try:
        grouped_sql = _grouped_star_count_sql(parsed.raw_sql)
    except Exception as exc:
        return GroundTruthOutcome(
            actual=None,
            method="implementation_error",
            timed_out=False,
            exec_ms=None,
            direct_timed_out=True,
            error_type=type(exc).__name__,
            error_message=f"grouped_star_rewrite_failed: {exc}"[:300],
        )

    if grouped_sql is None:
        return GroundTruthOutcome(
            actual=None,
            method="timeout",
            timed_out=True,
            exec_ms=None,
            direct_timed_out=True,
            error_type="QueryCanceled",
            error_message=f"Direct COUNT(*) exceeded {direct_timeout_ms} ms (not a star join).",
        )

    try:
        with pg_conn.cursor() as cur:
            cur.execute(f"SET statement_timeout = {int(grouped_timeout_ms)}")
            t0 = time.perf_counter()
            cur.execute(grouped_sql)
            actual = int(cur.fetchone()[0])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return GroundTruthOutcome(
            actual=actual,
            method="exact_grouped_star_count",
            timed_out=False,
            exec_ms=round(elapsed_ms, 3),
            direct_timed_out=True,
        )
    except psycopg.errors.QueryCanceled:
        pg_conn.rollback()
        return GroundTruthOutcome(
            actual=None,
            method="timeout",
            timed_out=True,
            exec_ms=None,
            direct_timed_out=True,
            error_type="QueryCanceled",
            error_message=f"Both direct ({direct_timeout_ms} ms) and grouped ({grouped_timeout_ms} ms) timed out.",
        )
    except psycopg.Error as exc:
        pg_conn.rollback()
        return GroundTruthOutcome(
            actual=None,
            method="sql_error",
            timed_out=False,
            exec_ms=None,
            direct_timed_out=True,
            error_type=type(exc).__name__,
            error_message=str(exc).strip()[:300],
        )
    except Exception as exc:
        try:
            pg_conn.rollback()
        except Exception:
            pass
        return GroundTruthOutcome(
            actual=None,
            method="implementation_error",
            timed_out=False,
            exec_ms=None,
            direct_timed_out=True,
            error_type=type(exc).__name__,
            error_message=str(exc).strip()[:300],
        )


def compute_workload_fingerprint(queries: list[dict[str, Any]]) -> str:
    """Cryptographic SHA-256 fingerprint over query_id, raw_sql, canonical_sql, and actual cardinality."""
    h = hashlib.sha256()
    h.update(f"lca-workload-v1:{len(queries)}:".encode("utf-8"))
    for q in queries:
        line = f"{q['query_id']}|{q['raw_sql']}|{q['canonical_sql']}|{int(q['actual'])}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def _sample_value_pools(pg_conn) -> dict[str, list[int]]:
    """Fetch deterministic value pools from IMDb covering frequent, moderate, and rare values."""
    with pg_conn.cursor() as cur:
        # High-cardinality columns: mix of frequent (top/mod-sampled) and rare values
        cur.execute(
            "SELECT company_id FROM ("
            "  SELECT company_id, COUNT(*) AS cnt FROM movie_companies GROUP BY company_id"
            ") s WHERE cnt >= 50 ORDER BY company_id LIMIT 400;"
        )
        mc_freq = [int(r[0]) for r in cur.fetchall()]
        cur.execute(
            "SELECT DISTINCT company_id FROM movie_companies WHERE id % 4999 = 17 ORDER BY company_id LIMIT 600;"
        )
        mc_rare = [int(r[0]) for r in cur.fetchall()]

        cur.execute(
            "SELECT keyword_id FROM ("
            "  SELECT keyword_id, COUNT(*) AS cnt FROM movie_keyword GROUP BY keyword_id"
            ") s WHERE cnt >= 100 ORDER BY keyword_id LIMIT 400;"
        )
        mk_freq = [int(r[0]) for r in cur.fetchall()]
        cur.execute(
            "SELECT DISTINCT keyword_id FROM movie_keyword WHERE id % 7993 = 23 ORDER BY keyword_id LIMIT 600;"
        )
        mk_rare = [int(r[0]) for r in cur.fetchall()]

        cur.execute(
            "SELECT person_id FROM ("
            "  SELECT person_id, COUNT(*) AS cnt FROM cast_info GROUP BY person_id"
            ") s WHERE cnt >= 80 ORDER BY person_id LIMIT 400;"
        )
        ci_freq = [int(r[0]) for r in cur.fetchall()]
        cur.execute(
            "SELECT DISTINCT person_id FROM cast_info WHERE id % 49999 = 31 ORDER BY person_id LIMIT 600;"
        )
        ci_rare = [int(r[0]) for r in cur.fetchall()]

        cur.execute("SELECT DISTINCT info_type_id FROM movie_info ORDER BY info_type_id;")
        mi_vals = [int(r[0]) for r in cur.fetchall()]

        cur.execute("SELECT DISTINCT info_type_id FROM movie_info_idx ORDER BY info_type_id;")
        mi_idx_vals = [int(r[0]) for r in cur.fetchall()]

    return {
        "production_year": list(range(1895, 2018)),
        "kind_id": [1, 2, 3, 4, 6, 7],
        "company_type_id": [1, 2],
        "company_id_freq": mc_freq,
        "company_id_rare": mc_rare,
        "role_id": list(range(1, 12)),
        "person_id_freq": ci_freq,
        "person_id_rare": ci_rare,
        "mi_info_type_id": mi_vals,
        "mi_idx_info_type_id": mi_idx_vals,
        "keyword_id_freq": mk_freq,
        "keyword_id_rare": mk_rare,
    }


def _build_non_redundant_predicates(
    chosen_tables: list[str],
    n_preds: int,
    profile: str,
    rng: random.Random,
    pools: dict[str, list[int]],
    alias_for,
) -> list[str]:
    """Generate clean, non-redundant predicates with diverse selectivities and operators.

    Each column receives either:
    - a single equality (`=`) or single inequality (`<` / `>`), OR
    - a bounded non-singleton open interval (`> lo AND < hi` with `hi - lo >= 3`).
    """
    # Enumerate candidate (table, col) pairs.
    col_specs: list[tuple[str, str]] = []
    for t in chosen_tables:
        if t == "title":
            col_specs.extend([("title", "production_year"), ("title", "kind_id")])
        elif t == "movie_companies":
            col_specs.extend([("movie_companies", "company_type_id"), ("movie_companies", "company_id")])
        elif t == "cast_info":
            col_specs.extend([("cast_info", "role_id"), ("cast_info", "person_id")])
        elif t == "movie_info":
            col_specs.append(("movie_info", "info_type_id"))
        elif t == "movie_info_idx":
            col_specs.append(("movie_info_idx", "info_type_id"))
        elif t == "movie_keyword":
            col_specs.append(("movie_keyword", "keyword_id"))

    if n_preds <= 0 or not col_specs:
        return []

    rng.shuffle(col_specs)
    # Prioritize columns matching the selectivity profile.
    if profile == "selective":
        high_card = {"company_id", "keyword_id", "person_id", "info_type_id", "production_year"}
        col_specs.sort(key=lambda tc: (0 if tc[1] in high_card else 1, rng.random()))
    elif profile == "broad":
        broad_cols = {"production_year", "kind_id", "role_id", "company_type_id", "info_type_id"}
        col_specs.sort(key=lambda tc: (0 if tc[1] in broad_cols else 1, rng.random()))

    preds: list[str] = []
    used_cols: set[tuple[str, str]] = set()

    def _emit_range_or_single(tbl: str, col: str, allow_pair: bool) -> list[str]:
        a = alias_for(tbl)
        if col == "production_year":
            if allow_pair and rng.random() < (0.35 if profile == "broad" else 0.55):
                if profile == "broad":
                    y1 = rng.randint(1920, 1995)
                    y2 = min(2018, y1 + rng.randint(15, 60))
                elif profile == "selective":
                    y1 = rng.randint(1905, 2012)
                    y2 = min(2018, y1 + rng.randint(3, 8))
                else:
                    y1 = rng.randint(1940, 2006)
                    y2 = min(2018, y1 + rng.randint(5, 25))
                if y2 - y1 >= 3:
                    return [f"{a}.production_year > {y1}", f"{a}.production_year < {y2}"]
            if profile == "broad":
                op = rng.choice((">", "<"))
                val = rng.randint(1920, 2005) if op == ">" else rng.randint(1975, 2017)
            elif profile == "selective":
                op = rng.choice(("=", "=", ">", "<"))
                val = rng.randint(1910, 2015) if op == "=" else (rng.randint(2005, 2016) if op == ">" else rng.randint(1900, 1955))
            else:
                op = rng.choice((">", "<", "="))
                val = rng.choice(pools["production_year"])
            return [f"{a}.production_year {op} {val}"]

        if col == "kind_id":
            if profile == "broad":
                op = rng.choice((">", "<"))
                val = rng.choice([1, 2, 3]) if op == ">" else rng.choice([4, 6, 7])
            else:
                op = rng.choice(("=", "=", "<", ">"))
                val = rng.choice(pools["kind_id"])
                if op == "<" and val <= 1:
                    val = rng.choice([3, 4, 6, 7])
                if op == ">" and val >= 7:
                    val = rng.choice([1, 2, 3, 4])
            return [f"{a}.kind_id {op} {val}"]

        if col == "company_type_id":
            return [f"{a}.company_type_id = {rng.choice(pools['company_type_id'])}"]

        if col == "company_id":
            if profile == "selective":
                op = rng.choice(("=", "=", "=", "<", ">"))
                pool = pools["company_id_rare"] if (op == "=" and rng.random() < 0.65) else pools["company_id_freq"]
                val = rng.choice(pool)
            elif profile == "broad":
                op = rng.choice((">", "<"))
                val = rng.randint(50, 25_000) if op == ">" else rng.randint(80_000, 230_000)
            else:
                if allow_pair and rng.random() < 0.25:
                    v1 = rng.randint(1, 150_000)
                    v2 = min(234_996, v1 + rng.randint(5_000, 80_000))
                    return [f"{a}.company_id > {v1}", f"{a}.company_id < {v2}"]
                op = rng.choice(("=", "<", ">"))
                val = rng.choice(pools["company_id_freq"] if op == "=" else pools["company_id_rare"])
            return [f"{a}.company_id {op} {val}"]

        if col == "role_id":
            if allow_pair and rng.random() < 0.25:
                v1 = rng.randint(1, 7)
                v2 = rng.randint(v1 + 3, 11)
                return [f"{a}.role_id > {v1}", f"{a}.role_id < {v2}"]
            if profile == "broad":
                op = rng.choice((">", "<"))
                val = rng.choice([1, 2, 3]) if op == ">" else rng.choice([6, 8, 10])
            else:
                op = rng.choice(("=", "=", "<", ">"))
                val = rng.choice(pools["role_id"])
                if op == "<" and val <= 1:
                    val = rng.randint(3, 10)
                if op == ">" and val >= 11:
                    val = rng.randint(1, 8)
            return [f"{a}.role_id {op} {val}"]

        if col == "person_id":
            if profile == "selective":
                op = rng.choice(("=", "=", "=", "<", ">"))
                pool = pools["person_id_rare"] if (op == "=" and rng.random() < 0.65) else pools["person_id_freq"]
                val = rng.choice(pool)
            elif profile == "broad":
                op = rng.choice((">", "<"))
                val = rng.randint(10_000, 800_000) if op == ">" else rng.randint(1_500_000, 4_000_000)
            else:
                if allow_pair and rng.random() < 0.25:
                    v1 = rng.randint(10_000, 2_500_000)
                    v2 = min(4_061_925, v1 + rng.randint(200_000, 1_500_000))
                    return [f"{a}.person_id > {v1}", f"{a}.person_id < {v2}"]
                op = rng.choice(("=", "<", ">"))
                val = rng.choice(pools["person_id_freq"] if op == "=" else pools["person_id_rare"])
            return [f"{a}.person_id {op} {val}"]

        if col == "info_type_id" and tbl == "movie_info":
            if allow_pair and rng.random() < 0.25:
                v1 = rng.randint(1, 60)
                v2 = rng.randint(v1 + 5, 109)
                return [f"{a}.info_type_id > {v1}", f"{a}.info_type_id < {v2}"]
            if profile == "broad":
                op = rng.choice((">", "<"))
                val = rng.choice([2, 3, 5, 8, 10]) if op == ">" else rng.choice([20, 50, 80, 105])
            else:
                op = rng.choice(("=", "=", "<", ">"))
                val = rng.choice(pools["mi_info_type_id"])
                if op == "<" and val <= 1:
                    val = rng.choice([5, 10, 16, 50])
                if op == ">" and val >= 110:
                    val = rng.choice([3, 8, 16, 40])
            return [f"{a}.info_type_id {op} {val}"]

        if col == "info_type_id" and tbl == "movie_info_idx":
            if profile == "broad":
                op = rng.choice((">", "<"))
                val = 99 if op == ">" else 113
            else:
                op = rng.choice(("=", "=", "<", ">"))
                val = rng.choice(pools["mi_idx_info_type_id"])
                if op == "<" and val <= 99:
                    val = rng.choice([101, 112, 113])
                if op == ">" and val >= 113:
                    val = rng.choice([99, 100, 101])
            return [f"{a}.info_type_id {op} {val}"]

        if col == "keyword_id":
            if profile == "selective":
                op = rng.choice(("=", "=", "=", "<", ">"))
                pool = pools["keyword_id_rare"] if (op == "=" and rng.random() < 0.65) else pools["keyword_id_freq"]
                val = rng.choice(pool)
            elif profile == "broad":
                op = rng.choice((">", "<"))
                val = rng.randint(50, 20_000) if op == ">" else rng.randint(50_000, 130_000)
            else:
                if allow_pair and rng.random() < 0.25:
                    v1 = rng.randint(10, 80_000)
                    v2 = min(134_169, v1 + rng.randint(5_000, 50_000))
                    return [f"{a}.keyword_id > {v1}", f"{a}.keyword_id < {v2}"]
                op = rng.choice(("=", "<", ">"))
                val = rng.choice(pools["keyword_id_freq"] if op == "=" else pools["keyword_id_rare"])
            return [f"{a}.keyword_id {op} {val}"]

        return []

    for tbl, col in col_specs:
        if len(preds) >= n_preds:
            break
        if (tbl, col) in used_cols:
            continue
        remaining = n_preds - len(preds)
        emitted = _emit_range_or_single(tbl, col, allow_pair=(remaining >= 2))
        if emitted and len(preds) + len(emitted) <= n_preds:
            preds.extend(emitted)
            used_cols.add((tbl, col))
    return preds


def _format_candidate_sql(
    chosen_tables: list[str],
    preds: list[str],
    explicit_join: bool,
    rng: random.Random,
    alias_for,
) -> str:
    if explicit_join and len(chosen_tables) > 1:
        ordered = ["title"] + [t for t in chosen_tables if t != "title"]
        from_parts = [f"title {alias_for('title')}"]
        for ot in ordered[1:]:
            a = alias_for(ot)
            if rng.random() < 0.5:
                from_parts.append(f"INNER JOIN {ot} {a} ON {a}.movie_id = {alias_for('title')}.id")
            else:
                from_parts.append(f"INNER JOIN {ot} {a} ON {alias_for('title')}.id = {a}.movie_id")
        sql = "SELECT COUNT(*) FROM " + " ".join(from_parts)
        if preds:
            sql += " WHERE " + " AND ".join(preds)
        return sql + ";"

    from_parts = [f"{t} {alias_for(t)}" for t in chosen_tables]
    join_preds = (
        [f"{alias_for('title')}.id = {alias_for(t)}.movie_id" for t in chosen_tables if t != "title"]
        if len(chosen_tables) > 1
        else []
    )
    all_where = join_preds + preds
    sql = "SELECT COUNT(*) FROM " + ", ".join(from_parts)
    if all_where:
        sql += " WHERE " + " AND ".join(all_where)
    return sql + ";"


def _generate_one_positive_split(
    split_name: str,
    pg_conn,
    store: SampleStore,
    pools: dict[str, list[int]],
    forbidden_sigs: set[tuple],
    *,
    per_join_count: int,
    seed: int,
    direct_timeout_ms: int = 800,
    grouped_timeout_ms: int = 60_000,
    grouped_cache: GroupedStarCountCache | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate stratified positive queries (per_join_count for each of 0..4 joins)."""
    rng = random.Random(seed)
    other_tables = [t for t in IMDB_TABLES if t != "title"]
    accepted_rows: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    seen_local: set[tuple] = set()

    for n_joins in range(5):
        accepted_j = 0
        empty_bm_count = 0
        large_card_count = 0
        attempts = 0
        max_attempts = per_join_count * 40
        target_empty_min = max(3, int(per_join_count * 0.20))
        target_large_min = max(2, int(per_join_count * 0.15)) if n_joins >= 3 else 0

        t_join = time.time()
        while accepted_j < per_join_count and attempts < max_attempts:
            attempts += 1
            if n_joins == 0:
                chosen = [rng.choice(IMDB_TABLES)]
            else:
                chosen = ["title"] + rng.sample(other_tables, n_joins)

            # Choose selectivity profile to ensure rich diversity across empty/non-empty bitmaps
            # and large cardinalities (including > 460.5M on 3-4 joins).
            frac_done = accepted_j / max(per_join_count, 1)
            if n_joins >= 3 and large_card_count < target_large_min and (attempts % 4 == 0 or frac_done > 0.7):
                profile = "broad"
                n_preds = rng.choice([0, 1, 1, 2])
            elif empty_bm_count < target_empty_min and (attempts % 3 == 0 or frac_done > 0.75):
                profile = "selective"
                n_preds = rng.randint(1 if n_joins == 0 else 2, min(5, n_joins + 3))
            else:
                profile = rng.choices(["broad", "mixed", "selective"], weights=[0.22, 0.48, 0.30])[0]
                if profile == "broad":
                    n_preds = rng.randint(0 if n_joins >= 2 else 1, min(3, n_joins + 1))
                elif profile == "selective":
                    n_preds = rng.randint(1 if n_joins == 0 else 2, min(5, n_joins + 3))
                else:
                    n_preds = rng.randint(1, min(5, n_joins + 2))

            explicit_style = (n_joins >= 1) and (rng.random() < 0.45)
            custom_aliases = {"title": "m", "movie_companies": "c"} if (explicit_style and rng.random() < 0.5) else {}
            alias_for = lambda t, ca=custom_aliases: ca.get(t, TABLE_TO_ALIAS[t])

            preds = _build_non_redundant_predicates(chosen, n_preds, profile, rng, pools, alias_for)
            sql = _format_candidate_sql(chosen, preds, explicit_style, rng, alias_for)

            try:
                pq = parse_sql(sql)
            except UnsupportedSQLError as exc:
                rejections.append({"split": split_name, "sql": sql, "reason": "unsupported_sql", "detail": str(exc)})
                continue

            cq: CanonicalQuery = canonicalize_parsed(pq)
            if cq.is_contradictory:
                rejections.append({"split": split_name, "sql": sql, "canonical_hash": cq.query_hash, "reason": "contradictory"})
                continue
            if cq.has_redundant_predicates:
                rejections.append({"split": split_name, "sql": sql, "canonical_hash": cq.query_hash, "reason": "redundant_predicates"})
                continue
            if cq.signature in forbidden_sigs:
                rejections.append({"split": split_name, "sql": sql, "canonical_hash": cq.query_hash, "reason": "overlap_existing_dataset"})
                continue
            if cq.signature in seen_local:
                rejections.append({"split": split_name, "sql": sql, "canonical_hash": cq.query_hash, "reason": "duplicate_in_split"})
                continue

            # Pre-check sample bitmap (uses only materialized samples, never actual cardinality)
            bm = generate_bitmaps_for_parsed(pq, store)
            sample_matches = {tbl: int(bm[i].sum()) for i, tbl in enumerate(pq.tables)}
            any_empty = any(cnt == 0 for cnt in sample_matches.values())

            # Execute exact cardinality (NO PG estimator cutoff!)
            outcome = execute_exact_cardinality(
                pg_conn,
                pq,
                direct_timeout_ms=direct_timeout_ms,
                grouped_timeout_ms=grouped_timeout_ms,
                grouped_cache=grouped_cache,
            )
            if outcome.actual is None:
                rejections.append(
                    {
                        "split": split_name,
                        "sql": sql,
                        "canonical_hash": cq.query_hash,
                        "reason": outcome.method,  # timeout | sql_error | implementation_error
                        "error_type": outcome.error_type,
                        "detail": outcome.error_message,
                    }
                )
                continue
            if outcome.actual == 0:
                rejections.append(
                    {
                        "split": split_name,
                        "sql": sql,
                        "canonical_hash": cq.query_hash,
                        "reason": "zero_cardinality_in_positive_split",
                        "ground_truth_method": outcome.method,
                    }
                )
                continue

            seen_local.add(cq.signature)
            forbidden_sigs.add(cq.signature)
            accepted_j += 1
            if any_empty:
                empty_bm_count += 1
            if outcome.actual > TRAIN_MAX_CARDINALITY:
                large_card_count += 1

            qid = f"{split_name}_{n_joins}j_{accepted_j:03d}"
            accepted_rows.append(
                {
                    "query_id": qid,
                    "workload": split_name,
                    "raw_sql": sql,
                    "canonical_sql": cq.canonical_sql,
                    "canonical_hash": cq.query_hash,
                    "tables": list(pq.tables),
                    "joins": list(pq.joins),
                    "predicates": [p.as_triplet() for p in pq.predicates],
                    "actual": int(outcome.actual),
                    "ground_truth_method": outcome.method,
                    "ground_truth_exec_ms": outcome.exec_ms,
                    "direct_timed_out": outcome.direct_timed_out,
                    "num_joins": pq.num_joins,
                    "num_tables": len(pq.tables),
                    "num_predicates": pq.num_predicates,
                    "sample_matches_seed42": sample_matches,
                    "any_empty_bitmap_seed42": any_empty,
                    "profile": profile,
                }
            )

        print(
            f"  [{split_name}] joins={n_joins}: {accepted_j}/{per_join_count} accepted "
            f"(empty_bm={empty_bm_count}, >train_max={large_card_count}, attempts={attempts}, {time.time() - t_join:.1f}s)",
            flush=True,
        )
        if accepted_j < per_join_count:
            raise RuntimeError(
                f"Only generated {accepted_j}/{per_join_count} positive queries for {split_name} joins={n_joins}."
            )

    return accepted_rows, rejections


def _generate_one_zero_split(
    split_name: str,
    pg_conn,
    store: SampleStore,
    pools: dict[str, list[int]],
    forbidden_sigs: set[tuple],
    *,
    target_count: int,
    seed: int,
    direct_timeout_ms: int = 800,
    grouped_timeout_ms: int = 30_000,
    grouped_cache: GroupedStarCountCache | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate a separate zero-cardinality workload (actual == 0) across 0..4 joins."""
    rng = random.Random(seed)
    other_tables = [t for t in IMDB_TABLES if t != "title"]
    accepted_rows: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    seen_local: set[tuple] = set()

    # Mix of out-of-domain filters and empty multi-table correlated joins.
    out_of_domain_preds = [
        ("title", "t.production_year > 2022"),
        ("title", "t.production_year > 2030"),
        ("title", "t.production_year < 1875"),
        ("title", "t.production_year < 1860"),
        ("title", "t.kind_id = 5"),
        ("title", "t.kind_id > 7"),
        ("movie_companies", "mc.company_type_id > 2"),
        ("movie_companies", "mc.company_type_id < 1"),
        ("movie_companies", "mc.company_id > 250000"),
        ("cast_info", "ci.role_id > 11"),
        ("cast_info", "ci.role_id < 1"),
        ("cast_info", "ci.person_id > 4100000"),
        ("movie_info", "mi.info_type_id > 115"),
        ("movie_info_idx", "mi_idx.info_type_id = 105"),
        ("movie_info_idx", "mi_idx.info_type_id < 99"),
        ("movie_info_idx", "mi_idx.info_type_id > 113"),
        ("movie_keyword", "mk.keyword_id > 140000"),
    ]

    attempts = 0
    max_attempts = target_count * 60
    per_join_target = max(1, target_count // 5)
    join_counts = {j: 0 for j in range(5)}

    while len(accepted_rows) < target_count and attempts < max_attempts:
        attempts += 1
        # Balance join counts 0..4
        underfilled = [j for j in range(5) if join_counts[j] < per_join_target]
        n_joins = rng.choice(underfilled) if underfilled else rng.randint(0, 4)

        mode = "correlated_empty_join" if (n_joins >= 1 and rng.random() < 0.68) else "out_of_domain"
        if n_joins == 0:
            tbl, base_pred = rng.choice(out_of_domain_preds)
            chosen = [tbl]
            extra: list[str] = []
            # Add a valid secondary predicate on a different column to generate varied 0-join empty queries
            if tbl == "title" and "production_year" in base_pred and rng.random() < 0.7:
                extra.append(f"t.kind_id = {rng.choice(pools['kind_id'])}")
            elif tbl == "title" and "kind_id" in base_pred and rng.random() < 0.7:
                extra.append(f"t.production_year > {rng.randint(1950, 2010)}")
            elif tbl == "movie_companies" and "company_type_id" in base_pred and rng.random() < 0.7:
                extra.append(f"mc.company_id < {rng.randint(5000, 150000)}")
            elif tbl == "cast_info" and "role_id" in base_pred and rng.random() < 0.7:
                extra.append(f"ci.person_id < {rng.randint(10000, 2000000)}")
            elif tbl == "movie_companies" and "company_id" in base_pred and rng.random() < 0.7:
                extra.append(f"mc.company_type_id = {rng.choice([1, 2])}")
            preds = [base_pred] + extra
            alias_for = lambda t: TABLE_TO_ALIAS[t]
            sql = _format_candidate_sql(chosen, preds, False, rng, alias_for)
        else:
            chosen = ["title"] + rng.sample(other_tables, n_joins)
            alias_for = lambda t: TABLE_TO_ALIAS[t]
            if mode == "out_of_domain":
                eligible = [(tbl, p) for tbl, p in out_of_domain_preds if tbl in chosen]
                tbl, p0 = rng.choice(eligible)
                other_tbls = [t for t in chosen if t != tbl]
                extra = _build_non_redundant_predicates(other_tbls, rng.randint(1, min(3, len(other_tbls))), "mixed", rng, pools, alias_for)
                preds = [p0] + extra
            else:
                # Correlated empty join: combine rare equality values across participating tables
                preds = []
                # Pick a narrow year or early year on title + rare high-card equality on child tables
                if rng.random() < 0.6:
                    preds.append(f"t.production_year = {rng.randint(1895, 1945)}")
                else:
                    y1 = rng.randint(1895, 1935)
                    preds.append(f"t.production_year > {y1}")
                    preds.append(f"t.production_year < {y1 + rng.randint(3, 8)}")
                for ot in chosen[1:]:
                    if ot == "movie_companies":
                        preds.append(f"mc.company_id = {rng.choice(pools['company_id_rare'])}")
                    elif ot == "movie_keyword":
                        preds.append(f"mk.keyword_id = {rng.choice(pools['keyword_id_rare'])}")
                    elif ot == "cast_info":
                        preds.append(f"ci.person_id = {rng.choice(pools['person_id_rare'])}")
                    elif ot == "movie_info":
                        preds.append(f"mi.info_type_id = {rng.choice(pools['mi_info_type_id'])}")
                    elif ot == "movie_info_idx":
                        preds.append(f"mi_idx.info_type_id = {rng.choice(pools['mi_idx_info_type_id'])}")
                # Keep 2..5 predicates so queries are realistic
                if len(preds) > 5:
                    preds = preds[:5]
            sql = _format_candidate_sql(chosen, preds, rng.random() < 0.45, rng, alias_for)

        try:
            pq = parse_sql(sql)
        except UnsupportedSQLError as exc:
            rejections.append({"split": split_name, "sql": sql, "reason": "unsupported_sql", "detail": str(exc)})
            continue

        cq = canonicalize_parsed(pq)
        if cq.is_contradictory:
            rejections.append({"split": split_name, "sql": sql, "canonical_hash": cq.query_hash, "reason": "contradictory"})
            continue
        if cq.has_redundant_predicates:
            rejections.append({"split": split_name, "sql": sql, "canonical_hash": cq.query_hash, "reason": "redundant_predicates"})
            continue
        if cq.signature in forbidden_sigs or cq.signature in seen_local:
            rejections.append({"split": split_name, "sql": sql, "canonical_hash": cq.query_hash, "reason": "duplicate_or_overlap"})
            continue

        bm = generate_bitmaps_for_parsed(pq, store)
        sample_matches = {tbl: int(bm[i].sum()) for i, tbl in enumerate(pq.tables)}
        any_empty = any(cnt == 0 for cnt in sample_matches.values())

        outcome = execute_exact_cardinality(
            pg_conn,
            pq,
            direct_timeout_ms=direct_timeout_ms,
            grouped_timeout_ms=grouped_timeout_ms,
            grouped_cache=grouped_cache,
        )
        if outcome.actual is None:
            rejections.append(
                {
                    "split": split_name,
                    "sql": sql,
                    "canonical_hash": cq.query_hash,
                    "reason": outcome.method,
                    "error_type": outcome.error_type,
                    "detail": outcome.error_message,
                }
            )
            continue
        if outcome.actual != 0:
            rejections.append(
                {
                    "split": split_name,
                    "sql": sql,
                    "canonical_hash": cq.query_hash,
                    "reason": "positive_cardinality_in_zero_split",
                    "actual": int(outcome.actual),
                }
            )
            continue

        seen_local.add(cq.signature)
        forbidden_sigs.add(cq.signature)
        join_counts[pq.num_joins] += 1
        qid = f"{split_name}_{len(accepted_rows) + 1:03d}"
        accepted_rows.append(
            {
                "query_id": qid,
                "workload": split_name,
                "raw_sql": sql,
                "canonical_sql": cq.canonical_sql,
                "canonical_hash": cq.query_hash,
                "tables": list(pq.tables),
                "joins": list(pq.joins),
                "predicates": [p.as_triplet() for p in pq.predicates],
                "actual": 0,
                "ground_truth_method": outcome.method,
                "ground_truth_exec_ms": outcome.exec_ms,
                "direct_timed_out": outcome.direct_timed_out,
                "num_joins": pq.num_joins,
                "num_tables": len(pq.tables),
                "num_predicates": pq.num_predicates,
                "sample_matches_seed42": sample_matches,
                "any_empty_bitmap_seed42": any_empty,
                "profile": mode,
            }
        )

    print(
        f"  [{split_name}] {len(accepted_rows)}/{target_count} zero-card accepted "
        f"(by_joins={join_counts}, attempts={attempts})",
        flush=True,
    )
    if len(accepted_rows) < target_count:
        raise RuntimeError(f"Only generated {len(accepted_rows)}/{target_count} zero-cardinality queries for {split_name}.")
    return accepted_rows, rejections


def _save_workload_files(
    name: str,
    rows: list[dict[str, Any]],
    rejections: list[dict[str, Any]],
    store: SampleStore,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. JSON metadata + ground truth
    (out_dir / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    # 2. Raw SQL lines
    (out_dir / f"{name}.sql").write_text("\n".join(r["raw_sql"] for r in rows) + "\n", encoding="utf-8")
    # 3. Kipf '#' CSV format (tables#joins#predicates#card)
    with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="#")
        for r in rows:
            t_str = ",".join(r["tables"])
            j_str = ",".join(r["joins"]) if r["joins"] else ""
            p_flat = [item for trip in r["predicates"] for item in trip]
            p_str = ",".join(p_flat) if p_flat else ""
            writer.writerow([t_str, j_str, p_str, str(r["actual"])])
    # 4. Precomputed seed42 bitmaps
    bms = [generate_bitmaps_for_parsed(parse_sql(r["raw_sql"]), store) for r in rows]
    write_bitmaps(out_dir / f"{name}.bitmaps", bms)
    # 5. Rejection log JSONL
    with open(out_dir / f"{name}_rejections.jsonl", "w", encoding="utf-8") as f:
        for rej in rejections:
            f.write(json.dumps(rej) + "\n")

    # Summary statistics for the manifest
    rej_counts: dict[str, int] = {}
    for rej in rejections:
        reason = rej["reason"]
        rej_counts[reason] = rej_counts.get(reason, 0) + 1

    by_joins: dict[str, int] = {}
    gt_methods: dict[str, int] = {}
    eq_queries = 0
    range_queries = 0
    empty_bm = 0
    gt_train_max = 0
    actuals = [int(r["actual"]) for r in rows]

    for r in rows:
        jk = str(r["num_joins"])
        by_joins[jk] = by_joins.get(jk, 0) + 1
        m = r["ground_truth_method"]
        gt_methods[m] = gt_methods.get(m, 0) + 1
        ops = {p[1] for p in r["predicates"]}
        if "=" in ops:
            eq_queries += 1
        if "<" in ops or ">" in ops:
            range_queries += 1
        if r["any_empty_bitmap_seed42"]:
            empty_bm += 1
        if int(r["actual"]) > TRAIN_MAX_CARDINALITY:
            gt_train_max += 1

    return {
        "name": name,
        "count": len(rows),
        "fingerprint": compute_workload_fingerprint(rows),
        "by_joins": dict(sorted(by_joins.items(), key=lambda kv: int(kv[0]))),
        "ground_truth_methods": gt_methods,
        "queries_with_equality": eq_queries,
        "queries_with_range": range_queries,
        "queries_with_empty_bitmap_seed42": empty_bm,
        "queries_with_non_empty_bitmap_seed42": len(rows) - empty_bm,
        "queries_exceeding_train_max": gt_train_max,
        "min_actual": min(actuals) if actuals else None,
        "max_actual": max(actuals) if actuals else None,
        "rejections_total": len(rejections),
        "rejections_by_reason": dict(sorted(rej_counts.items())),
    }


def generate_independent_workloads(
    cfg: PGConfig,
    *,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    out_dir: Path = RESEARCH_WORKLOADS_DIR,
    manifest_path: Path = MANIFESTS_DIR / "workloads_manifest.json",
    dev_per_join: int = 50,
    dev_zero_count: int = 25,
    test_per_join: int = 200,
    test_zero_count: int = 50,
    dev_seed: int = 202601,
    test_seed: int = 202602,
    force: bool = False,
) -> dict[str, Any]:
    """Generate and freeze independent dev and test evaluation workloads."""
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Verify on-disk files match frozen manifest before refusing regeneration.
        if all((out_dir / f"{w}.json").exists() for w in existing.get("workloads", {})):
            verify_frozen_workloads(workloads_dir=out_dir, manifest_path=manifest_path)
            print(f"Frozen workloads already exist and verified against {manifest_path}.", flush=True)
            return existing

    store = SampleStore.load(samples_dir)
    forbidden_sigs = load_all_existing_signatures(include_old_unseen=True)
    initial_forbidden_count = len(forbidden_sigs)
    print(f"Loaded {initial_forbidden_count:,} existing canonical signatures to exclude.", flush=True)

    with connect_pg(cfg, readonly=True, timeout_ms=60_000) as conn:
        pools = _sample_value_pools(conn)
        grouped_cache = GroupedStarCountCache(conn)
        print("Sampled IMDb value pools and initialized exact grouped star-count cache.", flush=True)

        print(f"\nGenerating independent_dev ({dev_per_join} x 5 joins = {dev_per_join * 5} positive, seed={dev_seed})...", flush=True)
        dev_pos, dev_pos_rej = _generate_one_positive_split(
            "independent_dev", conn, store, pools, forbidden_sigs,
            per_join_count=dev_per_join, seed=dev_seed, grouped_cache=grouped_cache,
        )
        print(f"Generating independent_dev_zero ({dev_zero_count} zero-card, seed={dev_seed + 100})...", flush=True)
        dev_zero, dev_zero_rej = _generate_one_zero_split(
            "independent_dev_zero", conn, store, pools, forbidden_sigs,
            target_count=dev_zero_count, seed=dev_seed + 100, grouped_cache=grouped_cache,
        )

        print(f"\nGenerating independent_test ({test_per_join} x 5 joins = {test_per_join * 5} positive, seed={test_seed})...", flush=True)
        test_pos, test_pos_rej = _generate_one_positive_split(
            "independent_test", conn, store, pools, forbidden_sigs,
            per_join_count=test_per_join, seed=test_seed, grouped_cache=grouped_cache,
        )
        print(f"Generating independent_test_zero ({test_zero_count} zero-card, seed={test_seed + 100})...", flush=True)
        test_zero, test_zero_rej = _generate_one_zero_split(
            "independent_test_zero", conn, store, pools, forbidden_sigs,
            target_count=test_zero_count, seed=test_seed + 100, grouped_cache=grouped_cache,
        )

    # Final strict disjointness & non-overlap verification across ALL datasets!
    train_sigs, val_sigs = load_train_val_signatures()
    all_existing_before = load_all_existing_signatures(include_old_unseen=True)
    splits = {
        "independent_dev": (dev_pos, dev_pos_rej),
        "independent_dev_zero": (dev_zero, dev_zero_rej),
        "independent_test": (test_pos, test_pos_rej),
        "independent_test_zero": (test_zero, test_zero_rej),
    }

    seen_across_new: set[tuple] = set()
    summaries: dict[str, dict[str, Any]] = {}
    for name, (rows, rejs) in splits.items():
        cqs = [canonicalize_sql(r["raw_sql"]) for r in rows]
        audit = audit_overlap_for_records(name, cqs, train_sigs, val_sigs)
        assert audit["overlap_train_or_val"] == 0, f"{name} overlapped train/val!"
        assert audit["internal_semantic_duplicates"] == 0, f"{name} has internal duplicates!"
        assert audit["redundant_predicate_queries"] == 0, f"{name} has redundant predicates!"
        assert audit["contradictory_queries"] == 0, f"{name} has contradictory predicates!"
        for cq in cqs:
            assert cq.signature not in all_existing_before, f"{name} overlapped existing workload!"
            assert cq.signature not in seen_across_new, f"{name} overlapped another new split!"
            seen_across_new.add(cq.signature)
        summaries[name] = _save_workload_files(name, rows, rejs, store, out_dir)

    manifest = {
        "format_version": 1,
        "frozen": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sample_seed": store.seed,
        "sample_fingerprint": store.fingerprint,
        "seeds": {
            "independent_dev": dev_seed,
            "independent_dev_zero": dev_seed + 100,
            "independent_test": test_seed,
            "independent_test_zero": test_seed + 100,
        },
        "excluded_existing_signatures": initial_forbidden_count,
        "disjointness_verified": True,
        "workloads": summaries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved frozen independent workload manifest to {manifest_path}", flush=True)
    return manifest


def verify_frozen_workloads(
    *,
    workloads_dir: Path = RESEARCH_WORKLOADS_DIR,
    manifest_path: Path = MANIFESTS_DIR / "workloads_manifest.json",
) -> dict[str, Any]:
    """Verify every frozen independent workload on disk against its tracked SHA-256 manifest."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen workload manifest not found at {manifest_path}.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, meta in manifest["workloads"].items():
        path = workloads_dir / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Frozen workload file missing: {path}")
        rows = json.loads(path.read_text(encoding="utf-8"))
        fp = compute_workload_fingerprint(rows)
        if fp != meta["fingerprint"]:
            raise RuntimeError(
                f"Frozen workload '{name}' fingerprint mismatch! "
                f"Manifest={meta['fingerprint']}, Disk={fp}."
            )
        if len(rows) != meta["count"]:
            raise RuntimeError(f"Frozen workload '{name}' count mismatch: {len(rows)} vs {meta['count']}.")
    return manifest


def load_workload_queries(
    name: str,
    *,
    workloads_dir: Path = RESEARCH_WORKLOADS_DIR,
    manifest_path: Path = MANIFESTS_DIR / "workloads_manifest.json",
) -> list[dict[str, Any]]:
    """Load any standard or generated independent workload in unified record format."""
    if name in WORKLOADS:
        sql_lines = [
            line.strip()
            for line in (ROOT / "workloads" / f"{name}.sql").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tables, joins, preds, labels = _read_csv(ROOT / "workloads" / name)
        assert len(sql_lines) == len(labels)
        out = []
        for i, (sql, qt, qj, qp, y) in enumerate(zip(sql_lines, tables, joins, preds, labels)):
            cq = canonicalize_query(qt, qj, qp)
            out.append(
                {
                    "query_id": f"{name}_{i + 1:04d}",
                    "workload": name,
                    "raw_sql": sql,
                    "canonical_sql": cq.canonical_sql,
                    "canonical_hash": cq.query_hash,
                    "tables": list(qt),
                    "joins": [j for j in qj if j],
                    "predicates": [p for p in qp if len(p) == 3],
                    "actual": int(y),
                    "ground_truth_method": "benchmark_csv",
                    "ground_truth_exec_ms": None,
                    "direct_timed_out": False,
                    "num_joins": 0 if qj == [""] else len(qj),
                    "num_tables": len(qt),
                    "num_predicates": 0 if qp == [[""]] else len(qp),
                }
            )
        return out

    if name == "legacy_unseen":
        rows = json.loads((ROOT / "db_artifacts" / "results" / "unseen_ground_truth.json").read_text(encoding="utf-8"))
        out = []
        for i, r in enumerate(rows):
            pq = parse_sql(r["sql"])
            cq = canonicalize_parsed(pq)
            out.append(
                {
                    "query_id": f"legacy_unseen_{i + 1:04d}",
                    "workload": "legacy_unseen",
                    "raw_sql": r["sql"],
                    "canonical_sql": cq.canonical_sql,
                    "canonical_hash": cq.query_hash,
                    "tables": list(pq.tables),
                    "joins": list(pq.joins),
                    "predicates": [p.as_triplet() for p in pq.predicates],
                    "actual": int(r["actual"]),
                    "ground_truth_method": "direct_count_star",
                    "ground_truth_exec_ms": r.get("ground_truth_exec_ms"),
                    "direct_timed_out": False,
                    "num_joins": pq.num_joins,
                    "num_tables": len(pq.tables),
                    "num_predicates": pq.num_predicates,
                }
            )
        return out

    # Generated frozen independent workload
    path = workloads_dir / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Unknown workload '{name}' (expected file {path}).")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if name in manifest.get("workloads", {}):
            expected_fp = manifest["workloads"][name]["fingerprint"]
            actual_fp = compute_workload_fingerprint(rows)
            if actual_fp != expected_fp:
                raise RuntimeError(f"Frozen workload '{name}' failed fingerprint check!")
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_pg_args(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate and freeze independent dev & test workloads.")
    p_gen.add_argument("--dev-per-join", type=int, default=50)
    p_gen.add_argument("--dev-zero", type=int, default=25)
    p_gen.add_argument("--test-per-join", type=int, default=200)
    p_gen.add_argument("--test-zero", type=int, default=50)
    p_gen.add_argument("--dev-seed", type=int, default=202601)
    p_gen.add_argument("--test-seed", type=int, default=202602)
    p_gen.add_argument("--force", action="store_true")

    sub.add_parser("verify", help="Verify frozen independent workloads against manifest.")

    args = ap.parse_args(argv)
    if args.cmd == "generate":
        cfg = pg_config_from_args(args)
        generate_independent_workloads(
            cfg,
            dev_per_join=args.dev_per_join,
            dev_zero_count=args.dev_zero,
            test_per_join=args.test_per_join,
            test_zero_count=args.test_zero,
            dev_seed=args.dev_seed,
            test_seed=args.test_seed,
            force=args.force,
        )
    elif args.cmd == "verify":
        manifest = verify_frozen_workloads()
        print("Verified all frozen workloads:")
        for w, meta in manifest["workloads"].items():
            print(f"  {w:24s}: n={meta['count']:4d}  fp={meta['fingerprint'][:16]}...")


if __name__ == "__main__":
    main()
