"""Shared configuration, schema metadata, and PostgreSQL connection helpers for lca.db."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import psycopg

from lca.config import N_SAMPLES, ROOT

DB_LOCAL_DIR = ROOT / "db_local"
DB_ARTIFACTS_DIR = ROOT / "db_artifacts"

DEFAULT_SAMPLE_SEED = 42
DEFAULT_SAMPLES_DIR = DB_ARTIFACTS_DIR / "samples" / f"seed{DEFAULT_SAMPLE_SEED}"
DEFAULT_DATASETS_DIR = DB_ARTIFACTS_DIR / "datasets" / f"seed{DEFAULT_SAMPLE_SEED}"
DEFAULT_MODELS_DIR = DB_ARTIFACTS_DIR / "models" / f"seed{DEFAULT_SAMPLE_SEED}"
DEFAULT_RESULTS_DIR = DB_ARTIFACTS_DIR / "results"
DEFAULT_FIGURES_DIR = DB_ARTIFACTS_DIR / "figures"
DEFAULT_VALIDATION_DIR = DB_ARTIFACTS_DIR / "validation"

IMDB_TABLES: tuple[str, ...] = (
    "title",
    "movie_companies",
    "cast_info",
    "movie_info",
    "movie_info_idx",
    "movie_keyword",
)

TABLE_TO_ALIAS: dict[str, str] = {
    "title": "t",
    "movie_companies": "mc",
    "cast_info": "ci",
    "movie_info": "mi",
    "movie_info_idx": "mi_idx",
    "movie_keyword": "mk",
}

ALIAS_TO_TABLE: dict[str, str] = {alias: table for table, alias in TABLE_TO_ALIAS.items()}
CANONICAL_TABLE_STR: dict[str, str] = {
    table: f"{table} {alias}" for table, alias in TABLE_TO_ALIAS.items()
}

# Numeric columns tracked in data/column_min_max_vals.csv (persisted in materialized samples).
SAMPLED_COLUMNS: dict[str, tuple[str, ...]] = {
    "title": ("id", "kind_id", "production_year"),
    "movie_companies": ("id", "company_id", "movie_id", "company_type_id"),
    "cast_info": ("id", "movie_id", "person_id", "role_id"),
    "movie_info": ("id", "movie_id", "info_type_id"),
    "movie_info_idx": ("id", "movie_id", "info_type_id"),
    "movie_keyword": ("id", "movie_id", "keyword_id"),
}

# Predicate columns supported by the trained MSCN / AttentionMSCN vocabulary.
PREDICATE_COLUMNS: dict[str, tuple[str, ...]] = {
    "title": ("kind_id", "production_year"),
    "movie_companies": ("company_id", "company_type_id"),
    "cast_info": ("person_id", "role_id"),
    "movie_info": ("info_type_id",),
    "movie_info_idx": ("info_type_id",),
    "movie_keyword": ("keyword_id",),
}

CANONICAL_PREDICATE_COLS: frozenset[str] = frozenset(
    f"{TABLE_TO_ALIAS[table]}.{col}"
    for table, cols in PREDICATE_COLUMNS.items()
    for col in cols
)

# Canonical star joins centered on title.id = <other>.movie_id.
CANONICAL_JOINS: frozenset[str] = frozenset(
    f"t.id={TABLE_TO_ALIAS[table]}.movie_id"
    for table in IMDB_TABLES
    if table != "title"
)

SUPPORTED_OPS: frozenset[str] = frozenset(("=", "<", ">"))

# Exact Join Order Benchmark (JOB) table schemas for the six IMDb tables.
TABLE_DDL: dict[str, str] = {
    "title": """
        CREATE TABLE title (
            id integer NOT NULL,
            title text NOT NULL,
            imdb_index character varying(12),
            kind_id integer NOT NULL,
            production_year integer,
            imdb_id integer,
            phonetic_code character varying(5),
            episode_of_id integer,
            season_nr integer,
            episode_nr integer,
            series_years character varying(49),
            md5sum character varying(32)
        );
    """,
    "movie_companies": """
        CREATE TABLE movie_companies (
            id integer NOT NULL,
            movie_id integer NOT NULL,
            company_id integer NOT NULL,
            company_type_id integer NOT NULL,
            note text
        );
    """,
    "cast_info": """
        CREATE TABLE cast_info (
            id integer NOT NULL,
            person_id integer NOT NULL,
            movie_id integer NOT NULL,
            person_role_id integer,
            note text,
            nr_order integer,
            role_id integer NOT NULL
        );
    """,
    "movie_info": """
        CREATE TABLE movie_info (
            id integer NOT NULL,
            movie_id integer NOT NULL,
            info_type_id integer NOT NULL,
            info text NOT NULL,
            note text
        );
    """,
    "movie_info_idx": """
        CREATE TABLE movie_info_idx (
            id integer NOT NULL,
            movie_id integer NOT NULL,
            info_type_id integer NOT NULL,
            info text NOT NULL,
            note text
        );
    """,
    "movie_keyword": """
        CREATE TABLE movie_keyword (
            id integer NOT NULL,
            movie_id integer NOT NULL,
            keyword_id integer NOT NULL
        );
    """,
}


@dataclass(frozen=True)
class PGConfig:
    """PostgreSQL connection settings (defaults match docker-compose.yml)."""

    host: str = "127.0.0.1"
    port: int = 5432
    dbname: str = "imdb"
    user: str = "imdb"
    password: str = "imdb"
    ro_user: str = "imdb_ro"
    ro_password: str = "imdb_ro"
    dsn: str | None = None
    ro_dsn: str | None = None

    @classmethod
    def from_env(cls, **overrides) -> "PGConfig":
        base = {
            "host": os.environ.get("LCA_PG_HOST", "127.0.0.1"),
            "port": int(os.environ.get("LCA_PG_PORT", "5432")),
            "dbname": os.environ.get("LCA_PG_DB", "imdb"),
            "user": os.environ.get("LCA_PG_USER", "imdb"),
            "password": os.environ.get("LCA_PG_PASSWORD", "imdb"),
            "ro_user": os.environ.get("LCA_PG_RO_USER", "imdb_ro"),
            "ro_password": os.environ.get("LCA_PG_RO_PASSWORD", "imdb_ro"),
            "dsn": os.environ.get("LCA_PG_DSN") or None,
            "ro_dsn": os.environ.get("LCA_PG_RO_DSN") or None,
        }
        for key, value in overrides.items():
            if value is not None:
                base[key] = value
        return cls(**base)

    def conninfo(self, readonly: bool = False) -> str:
        if readonly and self.ro_dsn:
            return self.ro_dsn
        if not readonly and self.dsn:
            return self.dsn
        user = self.ro_user if readonly else self.user
        password = self.ro_password if readonly else self.password
        return (
            f"host={self.host} port={self.port} dbname={self.dbname} "
            f"user={user} password={password}"
        )


def connect_pg(
    cfg: PGConfig | None = None,
    *,
    readonly: bool = False,
    timeout_ms: int | None = None,
    autocommit: bool = False,
) -> psycopg.Connection:
    """Open a PostgreSQL connection with optional read-only enforcement and statement timeout."""
    cfg = cfg or PGConfig.from_env()
    conn = psycopg.connect(cfg.conninfo(readonly=readonly), autocommit=autocommit)
    with conn.cursor() as cur:
        if readonly:
            cur.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        if timeout_ms is not None:
            ms = int(timeout_ms)
            if ms < 0:
                raise ValueError(f"timeout_ms must be >= 0, got {timeout_ms}")
            cur.execute(f"SET statement_timeout = {ms}")
    if not autocommit:
        conn.commit()
    return conn


def add_pg_args(parser) -> None:
    """Attach standard PostgreSQL CLI arguments to an argparse parser."""
    pg = parser.add_argument_group("PostgreSQL connection")
    pg.add_argument("--pg-dsn", default=None, help="Full admin PostgreSQL DSN (overrides host/port/user).")
    pg.add_argument("--pg-ro-dsn", default=None, help="Full read-only PostgreSQL DSN.")
    pg.add_argument("--pg-host", default=None, help="PostgreSQL host (default: $LCA_PG_HOST or 127.0.0.1).")
    pg.add_argument("--pg-port", type=int, default=None, help="PostgreSQL port (default: $LCA_PG_PORT or 5432).")
    pg.add_argument("--pg-db", default=None, help="PostgreSQL database (default: $LCA_PG_DB or imdb).")
    pg.add_argument("--pg-user", default=None, help="PostgreSQL admin user (default: $LCA_PG_USER or imdb).")
    pg.add_argument("--pg-password", default=None, help="PostgreSQL admin password (default: $LCA_PG_PASSWORD or imdb).")
    pg.add_argument("--pg-ro-user", default=None, help="PostgreSQL read-only user (default: $LCA_PG_RO_USER or imdb_ro).")
    pg.add_argument("--pg-ro-password", default=None, help="PostgreSQL read-only password (default: $LCA_PG_RO_PASSWORD or imdb_ro).")


def pg_config_from_args(args) -> PGConfig:
    return PGConfig.from_env(
        host=getattr(args, "pg_host", None),
        port=getattr(args, "pg_port", None),
        dbname=getattr(args, "pg_db", None),
        user=getattr(args, "pg_user", None),
        password=getattr(args, "pg_password", None),
        ro_user=getattr(args, "pg_ro_user", None),
        ro_password=getattr(args, "pg_ro_password", None),
        dsn=getattr(args, "pg_dsn", None),
        ro_dsn=getattr(args, "pg_ro_dsn", None),
    )


def ensure_tables_valid(tables: Iterable[str]) -> list[str]:
    result = list(tables)
    unknown = [t for t in result if t not in TABLE_TO_ALIAS]
    if unknown:
        raise ValueError(f"Unknown IMDb table(s): {unknown}. Expected subset of {IMDB_TABLES}.")
    return result


__all__ = [
    "ALIAS_TO_TABLE",
    "CANONICAL_JOINS",
    "CANONICAL_PREDICATE_COLS",
    "CANONICAL_TABLE_STR",
    "DB_ARTIFACTS_DIR",
    "DB_LOCAL_DIR",
    "DEFAULT_DATASETS_DIR",
    "DEFAULT_FIGURES_DIR",
    "DEFAULT_MODELS_DIR",
    "DEFAULT_RESULTS_DIR",
    "DEFAULT_SAMPLES_DIR",
    "DEFAULT_SAMPLE_SEED",
    "DEFAULT_VALIDATION_DIR",
    "IMDB_TABLES",
    "N_SAMPLES",
    "PGConfig",
    "PREDICATE_COLUMNS",
    "SAMPLED_COLUMNS",
    "SUPPORTED_OPS",
    "TABLE_DDL",
    "TABLE_TO_ALIAS",
    "add_pg_args",
    "connect_pg",
    "ensure_tables_valid",
    "pg_config_from_args",
]
