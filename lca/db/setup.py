"""Reproducible IMDb / PostgreSQL setup and validation (Phase 1).

Primary workflow (Docker Compose):
    docker compose up -d
    uv run python -m lca.db.setup all

Subcommands:
    download    Download imdb.tgz and extract the 6 required CSV files.
    schema      Create the 6 IMDb tables and read-only role (imdb_ro).
    import      Bulk-load the 6 CSV files via PostgreSQL COPY.
    indexes     Create primary keys and B-tree join/predicate indexes.
    analyze     Run ANALYZE on all 6 tables.
    verify      Compare table/column stats with data/column_min_max_vals.csv
                and validate JOB-light (+ a sample of train) cardinalities.
    all         Run download -> schema -> import -> indexes -> analyze -> verify.
    local-pg    Optional portable PostgreSQL 16 helper for Windows hosts without Docker.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import psycopg
from psycopg import sql as pg_sql

from lca.config import ROOT
from lca.data import _read_csv
from lca.db import (
    ALIAS_TO_TABLE,
    DB_LOCAL_DIR,
    DEFAULT_VALIDATION_DIR,
    IMDB_TABLES,
    PGConfig,
    PREDICATE_COLUMNS,
    TABLE_DDL,
    add_pg_args,
    connect_pg,
    pg_config_from_args,
)

IMDB_URL = "https://bonsai.cedardb.com/job/imdb.tgz"
DEFAULT_IMDB_DIR = DB_LOCAL_DIR / "imdb"
DEFAULT_LOCAL_PG_DIR = DB_LOCAL_DIR / "pgsql"

# Official EnterpriseDB portable PostgreSQL 16 Windows x64 zip (used only if Docker is absent).
EDB_PG16_URLS = (
    "https://get.enterprisedb.com/postgresql/postgresql-16.8-1-windows-x64-binaries.zip",
    "https://get.enterprisedb.com/postgresql/postgresql-16.6-1-windows-x64-binaries.zip",
    "https://get.enterprisedb.com/postgresql/postgresql-16.4-1-windows-x64-binaries.zip",
)

INDEX_STATEMENTS: tuple[str, ...] = (
    # Primary keys
    "ALTER TABLE title ADD PRIMARY KEY (id);",
    "ALTER TABLE movie_companies ADD PRIMARY KEY (id);",
    "ALTER TABLE cast_info ADD PRIMARY KEY (id);",
    "ALTER TABLE movie_info ADD PRIMARY KEY (id);",
    "ALTER TABLE movie_info_idx ADD PRIMARY KEY (id);",
    "ALTER TABLE movie_keyword ADD PRIMARY KEY (id);",
    # Join key indexes
    "CREATE INDEX idx_mc_movie_id ON movie_companies (movie_id);",
    "CREATE INDEX idx_ci_movie_id ON cast_info (movie_id);",
    "CREATE INDEX idx_mi_movie_id ON movie_info (movie_id);",
    "CREATE INDEX idx_mi_idx_movie_id ON movie_info_idx (movie_id);",
    "CREATE INDEX idx_mk_movie_id ON movie_keyword (movie_id);",
    # Predicate column indexes
    "CREATE INDEX idx_t_kind_id ON title (kind_id);",
    "CREATE INDEX idx_t_production_year ON title (production_year);",
    "CREATE INDEX idx_mc_company_id ON movie_companies (company_id);",
    "CREATE INDEX idx_mc_company_type_id ON movie_companies (company_type_id);",
    "CREATE INDEX idx_ci_person_id ON cast_info (person_id);",
    "CREATE INDEX idx_ci_role_id ON cast_info (role_id);",
    "CREATE INDEX idx_mi_info_type_id ON movie_info (info_type_id);",
    "CREATE INDEX idx_mi_idx_info_type_id ON movie_info_idx (info_type_id);",
    "CREATE INDEX idx_mk_keyword_id ON movie_keyword (keyword_id);",
)


def _download_file(url: str, dest: Path, label: str = "") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "lca-imdb-setup/1.0"})
    t0 = time.time()
    print(f"Downloading {label or url} -> {dest}", flush=True)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            done = 0
            last_print = 0.0
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last_print >= 5.0:
                    mb = done / (1024 * 1024)
                    if total_bytes:
                        pct = 100.0 * done / total_bytes
                        print(f"  {mb:7.1f} / {total_bytes / (1024 * 1024):.1f} MiB ({pct:5.1f}%)", flush=True)
                    else:
                        print(f"  {mb:7.1f} MiB downloaded", flush=True)
                    last_print = now
    except urllib.error.URLError as exc:
        # On Windows, Python's bundled OpenSSL store may miss some OS-trusted roots
        # (e.g., Let's Encrypt / academic CAs); fall back to system curl which uses SChannel.
        curl_bin = shutil.which("curl.exe") or shutil.which("curl")
        if curl_bin and "CERTIFICATE_VERIFY_FAILED" in str(exc):
            print("  Python SSL store missing CA chain; retrying via system curl (OS trust store)...", flush=True)
            subprocess.run(
                [curl_bin, "-fL", "--retry", "3", "--retry-delay", "2", "-o", str(tmp), url],
                check=True,
            )
        else:
            raise
    tmp.replace(dest)
    elapsed = time.time() - t0
    print(f"Downloaded {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MiB in {elapsed:.1f}s)", flush=True)
    return dest


def download_and_extract_imdb(
    dest_dir: Path = DEFAULT_IMDB_DIR,
    url: str = IMDB_URL,
    force: bool = False,
) -> Path:
    """Download imdb.tgz and extract only the 6 required CSV files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / "imdb.tgz"
    needed = {f"{t}.csv": t for t in IMDB_TABLES}

    if not force and all((dest_dir / name).exists() and (dest_dir / name).stat().st_size > 0 for name in needed):
        print(f"All 6 IMDb CSV files already present in {dest_dir}; skipping download/extract.", flush=True)
        return dest_dir

    if force or not archive.exists() or archive.stat().st_size < 100_000_000:
        _download_file(url, archive, label="IMDb JOB archive")
    else:
        print(f"Using existing archive {archive} ({archive.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)

    print(f"Extracting 6 required CSV files from {archive}...", flush=True)
    t0 = time.time()
    extracted: set[str] = set()
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            base = Path(member.name).name
            if base in needed:
                out_path = dest_dir / base
                if not force and out_path.exists() and out_path.stat().st_size == member.size:
                    print(f"  Skipping existing {base} ({member.size / (1024 * 1024):.1f} MiB)", flush=True)
                    extracted.add(base)
                    continue
                print(f"  Extracting {base} ({member.size / (1024 * 1024):.1f} MiB)...", flush=True)
                src = tf.extractfile(member)
                assert src is not None
                with src, open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                extracted.add(base)
            if len(extracted) == len(needed):
                break

    missing = set(needed) - extracted
    if missing:
        raise FileNotFoundError(f"Missing expected CSV files in {archive}: {sorted(missing)}")
    print(f"Extracted {len(extracted)} tables in {time.time() - t0:.1f}s.", flush=True)
    return dest_dir


def ensure_readonly_role(conn: psycopg.Connection, cfg: PGConfig) -> None:
    """Idempotently create and configure the read-only inference role."""
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (cfg.ro_user,))
        if cur.fetchone() is None:
            cur.execute(
                pg_sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                    pg_sql.Identifier(cfg.ro_user),
                    pg_sql.Literal(cfg.ro_password),
                )
            )
        cur.execute(
            pg_sql.SQL("ALTER ROLE {} SET default_transaction_read_only = on").format(
                pg_sql.Identifier(cfg.ro_user)
            )
        )
        cur.execute(
            pg_sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
                pg_sql.Identifier(cfg.dbname),
                pg_sql.Identifier(cfg.ro_user),
            )
        )
        cur.execute(
            pg_sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(
                pg_sql.Identifier(cfg.ro_user)
            )
        )
        cur.execute(
            pg_sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {}").format(
                pg_sql.Identifier(cfg.ro_user)
            )
        )
        cur.execute(
            pg_sql.SQL(
                "ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO {}"
            ).format(pg_sql.Identifier(cfg.ro_user))
        )
    conn.commit()


def _existing_imdb_tables(conn: psycopg.Connection) -> list[str]:
    """Return IMDb tables that already exist in schema `public`."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename = ANY(%s) ORDER BY tablename;",
            (list(IMDB_TABLES),),
        )
        return [str(r[0]) for r in cur.fetchall()]


def _non_empty_imdb_tables(conn: psycopg.Connection) -> list[str]:
    """Return existing IMDb tables that already contain at least one row."""
    non_empty: list[str] = []
    existing = _existing_imdb_tables(conn)
    with conn.cursor() as cur:
        for table in existing:
            cur.execute(pg_sql.SQL("SELECT EXISTS (SELECT 1 FROM {} LIMIT 1);").format(pg_sql.Identifier(table)))
            if cur.fetchone()[0]:
                non_empty.append(table)
    return non_empty


def create_schema(cfg: PGConfig, *, allow_destructive: bool = False) -> None:
    """Create the 6 IMDb tables plus the read-only role.

    Refuses to DROP existing tables unless `allow_destructive=True` is explicitly set.
    """
    with connect_pg(cfg, readonly=False) as conn:
        existing = _existing_imdb_tables(conn)
        if existing and not allow_destructive:
            raise RuntimeError(
                f"Refusing to DROP existing IMDb table(s): {', '.join(existing)}. "
                f"Destructive reinitialization requires explicit opt-in (`--allow-destructive` / `allow_destructive=True`)."
            )
        with conn.cursor() as cur:
            for table in IMDB_TABLES:
                if allow_destructive:
                    cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE;")
                cur.execute(TABLE_DDL[table])
        conn.commit()
        ensure_readonly_role(conn, cfg)
    print(f"Created schema for {len(IMDB_TABLES)} tables and configured role '{cfg.ro_user}'.", flush=True)


def _detect_csv_options(csv_path: Path) -> tuple[bool, str]:
    """Inspect the first line of a JOB CSV to detect header presence and escape style."""
    with open(csv_path, "rb") as f:
        first_line = f.readline().decode("utf-8", errors="replace").strip()
    first_token = first_line.split(",", 1)[0].strip().strip('"')
    has_header = not first_token.lstrip("-").isdigit()
    # JOB CSVs use backslash escaping (ESCAPE '\') and empty unquoted strings for NULL.
    return has_header, "\\"


def import_tables(
    cfg: PGConfig,
    csv_dir: Path = DEFAULT_IMDB_DIR,
    *,
    allow_destructive: bool = False,
) -> dict[str, int]:
    """Stream-load the 6 CSV files into PostgreSQL using COPY FROM STDIN.

    Refuses to TRUNCATE non-empty tables unless `allow_destructive=True` is explicitly set.
    """
    counts: dict[str, int] = {}
    with connect_pg(cfg, readonly=False) as conn:
        non_empty = _non_empty_imdb_tables(conn)
        if non_empty and not allow_destructive:
            raise RuntimeError(
                f"Refusing to TRUNCATE non-empty IMDb table(s): {', '.join(non_empty)}. "
                f"Destructive reload requires explicit opt-in (`--allow-destructive` / `allow_destructive=True`)."
            )
        with conn.cursor() as cur:
            for table in IMDB_TABLES:
                csv_path = csv_dir / f"{table}.csv"
                if not csv_path.exists():
                    raise FileNotFoundError(f"Missing CSV file: {csv_path}")
                has_header, escape_char = _detect_csv_options(csv_path)
                size_mb = csv_path.stat().st_size / (1024 * 1024)
                header_clause = ", HEADER true" if has_header else ""
                copy_sql = (
                    f"COPY {table} FROM STDIN WITH ("
                    f"FORMAT csv, DELIMITER ',', NULL '', QUOTE '\"', ESCAPE '{escape_char}'{header_clause})"
                )
                print(
                    f"Importing {table} ({size_mb:.1f} MiB, header={has_header})...",
                    flush=True,
                )
                t0 = time.time()
                if allow_destructive:
                    cur.execute(f"TRUNCATE TABLE {table};")
                with open(csv_path, "rb") as f:
                    with cur.copy(copy_sql) as copy:
                        while True:
                            chunk = f.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            copy.write(chunk)
                cur.execute(f"SELECT COUNT(*) FROM {table};")
                n_rows = int(cur.fetchone()[0])
                conn.commit()
                counts[table] = n_rows
                print(f"  Loaded {table}: {n_rows:,} rows in {time.time() - t0:.1f}s", flush=True)
        ensure_readonly_role(conn, cfg)
    return counts


def create_indexes(cfg: PGConfig) -> None:
    """Create primary keys and B-tree indexes on join and predicate columns."""
    with connect_pg(cfg, readonly=False) as conn:
        with conn.cursor() as cur:
            for stmt in INDEX_STATEMENTS:
                t0 = time.time()
                print(f"Running: {stmt}", flush=True)
                cur.execute(stmt)
                conn.commit()
                print(f"  Done ({time.time() - t0:.1f}s)", flush=True)
        ensure_readonly_role(conn, cfg)


def analyze_tables(cfg: PGConfig) -> None:
    """Run PostgreSQL ANALYZE on all 6 tables."""
    with connect_pg(cfg, readonly=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            for table in IMDB_TABLES:
                t0 = time.time()
                cur.execute(f"ANALYZE {table};")
                print(f"ANALYZE {table} done ({time.time() - t0:.1f}s)", flush=True)


def _csv_row_to_sql(tables: list[str], joins: list[str], predicates: list[list[str]]) -> str:
    clauses = []
    if joins != [""]:
        clauses.extend(joins)
    if predicates != [[""]]:
        for col, op, val in predicates:
            clauses.append(f"{col} {op} {val}")
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    return f"SELECT COUNT(*) FROM {', '.join(tables)}{where};"


def _grouped_star_count_sql(sql: str) -> str | None:
    """Rewrite a star-join SELECT COUNT(*) into an algebraically exact grouped SQL count.

    Because `title.id` is a PRIMARY KEY, COUNT(*) over `title t JOIN R1 ON t.id=R1.movie_id ...`
    equals SUM(cnt_1 * cnt_2 * ...) over per-table `GROUP BY movie_id` counts. This runs in
    seconds in PostgreSQL even for multi-billion-row 4-way joins where raw tuple materialization
    exceeds the statement timeout.
    """
    from lca.db.parser import parse_sql

    pq = parse_sql(sql)
    if pq.num_joins == 0 or "title t" not in pq.tables:
        return None
    by_alias: dict[str, list[str]] = {}
    for p in pq.predicates:
        by_alias.setdefault(p.alias, []).append(f"{p.col_name} {p.op} {p.raw_value}")

    t_where = f" WHERE {' AND '.join(by_alias['t'])}" if "t" in by_alias else ""
    joins_sql = []
    prod_terms = []
    for tbl_str in pq.tables:
        base_table, alias = tbl_str.split(" ", 1)
        if alias == "t":
            continue
        w = f" WHERE {' AND '.join(by_alias[alias])}" if alias in by_alias else ""
        joins_sql.append(
            f"JOIN (SELECT movie_id, COUNT(*)::numeric AS cnt FROM {base_table}{w} GROUP BY movie_id) {alias} "
            f"ON t.id = {alias}.movie_id"
        )
        prod_terms.append(f"{alias}.cnt")
    prod_expr = " * ".join(prod_terms)
    return (
        f"SELECT COALESCE(SUM({prod_expr}), 0)::bigint "
        f"FROM (SELECT id FROM title{t_where}) t {' '.join(joins_sql)};"
    )


def verify_database(
    cfg: PGConfig,
    *,
    train_check_count: int = 30,
    train_check_seed: int = 42,
    timeout_ms: int = 20_000,
    output_path: Path = DEFAULT_VALIDATION_DIR / "db_validation.json",
) -> dict:
    """Verify table/column stats against column_min_max_vals.csv and validate JOB-light + train sample."""
    expected_rows = []
    with open(ROOT / "data" / "column_min_max_vals.csv") as f:
        for row in csv.DictReader(f):
            expected_rows.append(row)

    column_checks = []
    all_stats_exact = True

    with connect_pg(cfg, readonly=True, timeout_ms=timeout_ms) as conn:
        with conn.cursor() as cur:
            # Query PG server version for reproducibility report.
            cur.execute("SELECT version();")
            pg_version = cur.fetchone()[0]

            # Per-table cardinality cache.
            table_counts: dict[str, int] = {}
            for table in IMDB_TABLES:
                cur.execute(f"SELECT COUNT(*) FROM {table};")
                table_counts[table] = int(cur.fetchone()[0])

            print("\n=== Column & Table Verification vs data/column_min_max_vals.csv ===", flush=True)
            print(
                f"{'column':22s} {'exp_card':>10s} {'act_card':>10s} "
                f"{'exp_min..max':>18s} {'act_min..max':>18s} {'nulls':>9s} {'status':>8s}",
                flush=True,
            )
            for row in expected_rows:
                alias, col = row["name"].split(".")
                table = ALIAS_TO_TABLE[alias]
                exp_min = int(float(row["min"]))
                exp_max = int(float(row["max"]))
                exp_card = int(row["cardinality"])
                exp_ndv = int(row["num_unique_values"])

                cur.execute(
                    f"SELECT MIN({col}), MAX({col}), COUNT(*), COUNT(DISTINCT {col}), "
                    f"COUNT(*) - COUNT({col}) FROM {table};"
                )
                act_min, act_max, act_card, act_ndv, null_count = cur.fetchone()
                act_min = int(act_min) if act_min is not None else None
                act_max = int(act_max) if act_max is not None else None
                act_card = int(act_card)
                act_ndv = int(act_ndv)
                null_count = int(null_count)

                exact = (
                    act_card == exp_card
                    and act_min == exp_min
                    and act_max == exp_max
                )
                ndv_match = act_ndv == exp_ndv
                if not exact:
                    all_stats_exact = False
                status = "OK" if (exact and ndv_match) else ("OK*" if exact else "MISMATCH")
                print(
                    f"{row['name']:22s} {exp_card:10d} {act_card:10d} "
                    f"{f'{exp_min}..{exp_max}':>18s} {f'{act_min}..{act_max}':>18s} "
                    f"{null_count:9d} {status:>8s}",
                    flush=True,
                )
                column_checks.append(
                    {
                        "name": row["name"],
                        "table": table,
                        "column": col,
                        "expected_min": exp_min,
                        "actual_min": act_min,
                        "expected_max": exp_max,
                        "actual_max": act_max,
                        "expected_cardinality": exp_card,
                        "actual_cardinality": act_card,
                        "expected_num_unique": exp_ndv,
                        "actual_num_unique": act_ndv,
                        "null_count": null_count,
                        "min_max_card_match": exact,
                        "num_unique_match": ndv_match,
                    }
                )

            # Validate all 70 JOB-light queries.
            print("\n=== JOB-light Ground-Truth Validation (70 queries) ===", flush=True)
            sql_lines = [
                line.strip()
                for line in (ROOT / "workloads" / "job-light.sql").read_text().splitlines()
                if line.strip()
            ]
            _, _, _, jl_labels = _read_csv(ROOT / "workloads" / "job-light")
            assert len(sql_lines) == len(jl_labels)

            jl_results = []
            jl_mismatches = []
            jl_grouped_fallbacks = 0
            t_jl = time.time()
            for idx, (sql, exp_str) in enumerate(zip(sql_lines, jl_labels)):
                exp = int(exp_str)
                q_t0 = time.perf_counter()
                method = "direct_count_star"
                try:
                    cur.execute(sql)
                    act = int(cur.fetchone()[0])
                except psycopg.errors.QueryCanceled:
                    conn.rollback()
                    cur.execute("SET statement_timeout = 120000")
                    grouped_sql = _grouped_star_count_sql(sql)
                    if grouped_sql is None:
                        raise
                    method = "exact_grouped_star_count"
                    jl_grouped_fallbacks += 1
                    q_t0 = time.perf_counter()
                    cur.execute(grouped_sql)
                    act = int(cur.fetchone()[0])
                    cur.execute(f"SET statement_timeout = {int(timeout_ms)}")
                elapsed_ms = (time.perf_counter() - q_t0) * 1000.0
                match = act == exp
                rec = {
                    "index": idx,
                    "sql": sql,
                    "expected": exp,
                    "actual": act,
                    "match": match,
                    "method": method,
                    "elapsed_ms": round(elapsed_ms, 2),
                }
                jl_results.append(rec)
                if not match:
                    jl_mismatches.append(rec)
            print(
                f"JOB-light: {len(jl_results) - len(jl_mismatches)}/{len(jl_results)} exact matches "
                f"(first query: actual={jl_results[0]['actual']}, expected={jl_results[0]['expected']}, "
                f"grouped_fallbacks={jl_grouped_fallbacks}, total={time.time() - t_jl:.1f}s)",
                flush=True,
            )
            if jl_mismatches:
                print("JOB-light mismatches (showing up to 10):", flush=True)
                for m in jl_mismatches[:10]:
                    print(f"  q{m['index']}: expected={m['expected']} actual={m['actual']} | {m['sql']}", flush=True)

            # Spot-check a stratified random sample of data/train.csv queries.
            train_checks = []
            train_mismatches = []
            if train_check_count > 0:
                print(f"\n=== Training Label Spot-Check ({train_check_count} random queries from data/train.csv) ===", flush=True)
                tr_t, tr_j, tr_p, tr_l = _read_csv(ROOT / "data" / "train")
                rng = random.Random(train_check_seed)
                sample_indices = sorted(rng.sample(range(len(tr_t)), min(train_check_count, len(tr_t))))
                for idx in sample_indices:
                    sql = _csv_row_to_sql(tr_t[idx], tr_j[idx], tr_p[idx])
                    exp = int(tr_l[idx])
                    q_t0 = time.perf_counter()
                    method = "direct_count_star"
                    try:
                        cur.execute(sql)
                        act = int(cur.fetchone()[0])
                    except psycopg.errors.QueryCanceled:
                        conn.rollback()
                        cur.execute("SET statement_timeout = 120000")
                        grouped_sql = _grouped_star_count_sql(sql)
                        if grouped_sql is None:
                            raise
                        method = "exact_grouped_star_count"
                        q_t0 = time.perf_counter()
                        cur.execute(grouped_sql)
                        act = int(cur.fetchone()[0])
                        cur.execute(f"SET statement_timeout = {int(timeout_ms)}")
                    elapsed_ms = (time.perf_counter() - q_t0) * 1000.0
                    match = act == exp
                    rec = {
                        "train_index": idx,
                        "sql": sql,
                        "expected": exp,
                        "actual": act,
                        "match": match,
                        "method": method,
                        "elapsed_ms": round(elapsed_ms, 2),
                    }
                    train_checks.append(rec)
                    if not match:
                        train_mismatches.append(rec)
                print(
                    f"Train spot-check: {len(train_checks) - len(train_mismatches)}/{len(train_checks)} exact matches",
                    flush=True,
                )

    compatible = all_stats_exact and len(jl_mismatches) == 0 and len(train_mismatches) == 0
    report = {
        "pg_version": pg_version,
        "compatible_with_existing_labels": compatible,
        "table_counts": table_counts,
        "all_min_max_card_exact": all_stats_exact,
        "column_checks": column_checks,
        "job_light": {
            "total": len(jl_results),
            "exact_matches": len(jl_results) - len(jl_mismatches),
            "direct_count_star_count": len(jl_results) - jl_grouped_fallbacks,
            "grouped_star_fallbacks": jl_grouped_fallbacks,
            "first_query_expected": jl_results[0]["expected"],
            "first_query_actual": jl_results[0]["actual"],
            "mismatches": jl_mismatches,
        },
        "train_spot_check": {
            "seed": train_check_seed,
            "total": len(train_checks),
            "exact_matches": len(train_checks) - len(train_mismatches),
            "mismatches": train_mismatches,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nValidation report saved to {output_path}", flush=True)
    print(f"Dataset compatible with existing labels: {compatible}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Optional portable PostgreSQL 16 helper for Windows hosts without Docker
# ---------------------------------------------------------------------------

def _pg_bin(base_dir: Path, name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return base_dir / "pgsql" / "bin" / f"{name}{suffix}"


def local_pg_install(base_dir: Path = DEFAULT_LOCAL_PG_DIR) -> Path:
    """Download and extract official EnterpriseDB PostgreSQL 16 Windows binaries."""
    pg_ctl = _pg_bin(base_dir, "pg_ctl")
    if pg_ctl.exists():
        print(f"Portable PostgreSQL already installed at {base_dir / 'pgsql'}", flush=True)
        return base_dir
    base_dir.mkdir(parents=True, exist_ok=True)
    archive = base_dir / "postgresql-16-windows-x64-binaries.zip"
    if not archive.exists() or archive.stat().st_size < 100_000_000:
        last_err: Exception | None = None
        for url in EDB_PG16_URLS:
            try:
                _download_file(url, archive, label="PostgreSQL 16 portable binaries")
                last_err = None
                break
            except Exception as exc:
                print(f"  Mirror failed ({url}): {exc}", flush=True)
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f"Could not download PostgreSQL 16 binaries: {last_err}")
    print(f"Extracting {archive} -> {base_dir}...", flush=True)
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(base_dir)
    if not pg_ctl.exists():
        raise FileNotFoundError(f"Expected {pg_ctl} after extraction.")
    print(f"Portable PostgreSQL installed at {base_dir / 'pgsql'}", flush=True)
    return base_dir


def local_pg_start(cfg: PGConfig, base_dir: Path = DEFAULT_LOCAL_PG_DIR) -> None:
    """Initialize (if needed) and start the local portable PostgreSQL 16 server."""
    pg_ctl = _pg_bin(base_dir, "pg_ctl")
    initdb = _pg_bin(base_dir, "initdb")
    if not pg_ctl.exists():
        local_pg_install(base_dir)

    data_dir = base_dir / "pgdata"
    log_file = base_dir / "postgres.log"
    pw_file = base_dir / ".pgpass_init"

    if not (data_dir / "PG_VERSION").exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        pw_file.write_text(cfg.password, encoding="utf-8")
        try:
            subprocess.run(
                [
                    str(initdb),
                    "-D", str(data_dir),
                    "-U", cfg.user,
                    "--pwfile", str(pw_file),
                    "-E", "UTF8",
                    "--locale=C",
                    "-A", "scram-sha-256",
                ],
                check=True,
            )
        finally:
            if pw_file.exists():
                pw_file.unlink()
        # Tune config to match docker-compose.yml.
        conf = data_dir / "postgresql.conf"
        with open(conf, "a", encoding="utf-8") as f:
            f.write(
                f"\n# Added by lca.db.setup\n"
                f"listen_addresses = '{cfg.host}'\n"
                f"port = {cfg.port}\n"
                f"shared_buffers = 512MB\n"
                f"work_mem = 64MB\n"
                f"maintenance_work_mem = 256MB\n"
                f"effective_cache_size = 2GB\n"
                f"max_wal_size = 2GB\n"
            )

    status = subprocess.run([str(pg_ctl), "-D", str(data_dir), "status"], capture_output=True, text=True)
    if status.returncode != 0:
        subprocess.run(
            [str(pg_ctl), "-D", str(data_dir), "-l", str(log_file), "-w", "start"],
            check=True,
        )
    else:
        print("Portable PostgreSQL is already running.", flush=True)

    # Ensure database and read-only role exist.
    admin_cfg = PGConfig(
        host=cfg.host, port=cfg.port, dbname="postgres",
        user=cfg.user, password=cfg.password,
        ro_user=cfg.ro_user, ro_password=cfg.ro_password,
    )
    with connect_pg(admin_cfg, readonly=False, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (cfg.dbname,))
            if cur.fetchone() is None:
                cur.execute(
                    pg_sql.SQL("CREATE DATABASE {} OWNER {}").format(
                        pg_sql.Identifier(cfg.dbname),
                        pg_sql.Identifier(cfg.user),
                    )
                )
    with connect_pg(cfg, readonly=False) as conn:
        ensure_readonly_role(conn, cfg)
    print(f"Local PostgreSQL ready at {cfg.host}:{cfg.port}/{cfg.dbname}", flush=True)


def local_pg_serve(cfg: PGConfig, base_dir: Path = DEFAULT_LOCAL_PG_DIR) -> None:
    """Run local portable PostgreSQL 16 in the foreground (for daemon/supervised execution)."""
    postgres = _pg_bin(base_dir, "postgres")
    if not postgres.exists():
        local_pg_install(base_dir)
    data_dir = base_dir / "pgdata"
    if not (data_dir / "PG_VERSION").exists():
        # Initialize cluster via start+stop once, then serve in foreground.
        local_pg_start(cfg, base_dir)
        local_pg_stop(base_dir)
    # Remove stale postmaster.pid if the previous host process was terminated abruptly.
    pid_file = data_dir / "postmaster.pid"
    if pid_file.exists():
        status = subprocess.run(
            [str(_pg_bin(base_dir, "pg_ctl")), "-D", str(data_dir), "status"],
            capture_output=True,
        )
        if status.returncode != 0:
            pid_file.unlink(missing_ok=True)
    print(f"Serving local PostgreSQL 16 on {cfg.host}:{cfg.port} (data={data_dir})...", flush=True)
    subprocess.run([str(postgres), "-D", str(data_dir)], check=True)


def local_pg_stop(base_dir: Path = DEFAULT_LOCAL_PG_DIR) -> None:
    pg_ctl = _pg_bin(base_dir, "pg_ctl")
    data_dir = base_dir / "pgdata"
    if not pg_ctl.exists() or not (data_dir / "PG_VERSION").exists():
        print("Portable PostgreSQL is not initialized.", flush=True)
        return
    subprocess.run([str(pg_ctl), "-D", str(data_dir), "-m", "fast", "stop"], check=False)


def local_pg_status(base_dir: Path = DEFAULT_LOCAL_PG_DIR) -> int:
    pg_ctl = _pg_bin(base_dir, "pg_ctl")
    data_dir = base_dir / "pgdata"
    if not pg_ctl.exists() or not (data_dir / "PG_VERSION").exists():
        print("Portable PostgreSQL is not initialized.", flush=True)
        return 1
    res = subprocess.run([str(pg_ctl), "-D", str(data_dir), "status"])
    return res.returncode


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_pg_args(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download and extract the 6 IMDb CSV files.")
    p_dl.add_argument("--dest", type=Path, default=DEFAULT_IMDB_DIR)
    p_dl.add_argument("--url", default=IMDB_URL)
    p_dl.add_argument("--force", action="store_true")

    p_sch = sub.add_parser("schema", help="Create the 6 IMDb tables and read-only role.")
    p_sch.add_argument(
        "--allow-destructive",
        action="store_true",
        help="Explicitly allow dropping existing IMDb tables.",
    )

    p_imp = sub.add_parser("import", help="Import the 6 IMDb CSV files via COPY.")
    p_imp.add_argument("--csv-dir", type=Path, default=DEFAULT_IMDB_DIR)
    p_imp.add_argument(
        "--allow-destructive",
        action="store_true",
        help="Explicitly allow truncating non-empty IMDb tables.",
    )

    sub.add_parser("indexes", help="Create primary keys and B-tree indexes.")
    sub.add_parser("analyze", help="Run ANALYZE on all 6 tables.")

    p_ver = sub.add_parser("verify", help="Verify stats and JOB-light ground truth.")
    p_ver.add_argument("--train-checks", type=int, default=30)
    p_ver.add_argument("--timeout-ms", type=int, default=20_000)
    p_ver.add_argument("--output", type=Path, default=DEFAULT_VALIDATION_DIR / "db_validation.json")

    p_all = sub.add_parser("all", help="Run download -> schema -> import -> indexes -> analyze -> verify.")
    p_all.add_argument("--dest", type=Path, default=DEFAULT_IMDB_DIR)
    p_all.add_argument("--url", default=IMDB_URL)
    p_all.add_argument("--force-download", action="store_true")
    p_all.add_argument("--train-checks", type=int, default=30)
    p_all.add_argument(
        "--allow-destructive",
        action="store_true",
        help="Explicitly allow dropping/truncating an existing IMDb database.",
    )

    p_lpg = sub.add_parser("local-pg", help="Manage optional local portable PostgreSQL 16 (no Docker).")
    p_lpg.add_argument("action", choices=("install", "start", "serve", "stop", "status"))
    p_lpg.add_argument("--dir", type=Path, default=DEFAULT_LOCAL_PG_DIR)

    args = ap.parse_args(argv)
    cfg = pg_config_from_args(args)

    if args.cmd == "download":
        download_and_extract_imdb(args.dest, url=args.url, force=args.force)
    elif args.cmd == "schema":
        create_schema(cfg, allow_destructive=args.allow_destructive)
    elif args.cmd == "import":
        import_tables(cfg, args.csv_dir, allow_destructive=args.allow_destructive)
    elif args.cmd == "indexes":
        create_indexes(cfg)
    elif args.cmd == "analyze":
        analyze_tables(cfg)
    elif args.cmd == "verify":
        verify_database(
            cfg,
            train_check_count=args.train_checks,
            timeout_ms=args.timeout_ms,
            output_path=args.output,
        )
    elif args.cmd == "all":
        download_and_extract_imdb(args.dest, url=args.url, force=args.force_download)
        create_schema(cfg, allow_destructive=args.allow_destructive)
        import_tables(cfg, args.dest, allow_destructive=args.allow_destructive)
        create_indexes(cfg)
        analyze_tables(cfg)
        verify_database(cfg, train_check_count=args.train_checks)
    elif args.cmd == "local-pg":
        if args.action == "install":
            local_pg_install(args.dir)
        elif args.action == "start":
            local_pg_start(cfg, args.dir)
        elif args.action == "serve":
            local_pg_serve(cfg, args.dir)
        elif args.action == "stop":
            local_pg_stop(args.dir)
        elif args.action == "status":
            sys.exit(local_pg_status(args.dir))


if __name__ == "__main__":
    main()
