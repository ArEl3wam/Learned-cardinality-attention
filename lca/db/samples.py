"""Materialized uniform table samples for bitmap generation (Phase 2).

Implements Sections 3.4 and 3.5 of Kipf et al. (CIDR 2019):
- Uniformly samples 1,000 rows without replacement from each of the 6 IMDb tables.
- Assigns deterministic sample_ids 0..999.
- Persists samples locally (.npz + .csv + manifest.json with SHA-256 fingerprint).
- Optionally materializes sample tables in PostgreSQL (schema `lca_samples`) for
  SQL-level verification of bitmap generation.

Usage:
    uv run python -m lca.db.samples generate --seed 42 --materialize-pg
    uv run python -m lca.db.samples inspect
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from psycopg import sql as pg_sql

from lca.config import N_SAMPLES
from lca.db import (
    ALIAS_TO_TABLE,
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLES_DIR,
    IMDB_TABLES,
    PGConfig,
    SAMPLED_COLUMNS,
    TABLE_TO_ALIAS,
    add_pg_args,
    connect_pg,
    pg_config_from_args,
)

PG_SAMPLES_SCHEMA = "lca_samples"


@dataclass(frozen=True)
class ColumnSample:
    """In-memory column values and SQL NULL mask for a 1,000-row table sample."""

    values: np.ndarray   # shape (n_samples,), int64 (0 where NULL)
    is_null: np.ndarray  # shape (n_samples,), bool


@dataclass(frozen=True)
class TableSample:
    """In-memory materialized sample for one base table."""

    table: str
    alias: str
    sample_ids: np.ndarray              # shape (n_samples,), int64: 0..n_samples-1
    columns: dict[str, ColumnSample]    # column_name -> ColumnSample

    @property
    def n_samples(self) -> int:
        return int(len(self.sample_ids))


class SampleStore:
    """In-memory store of materialized samples for all 6 IMDb base tables."""

    def __init__(
        self,
        tables: dict[str, TableSample],
        *,
        seed: int = DEFAULT_SAMPLE_SEED,
        n_samples: int = N_SAMPLES,
        fingerprint: str | None = None,
    ) -> None:
        self.tables = dict(tables)
        self.seed = int(seed)
        self.n_samples = int(n_samples)
        self.by_alias: dict[str, TableSample] = {ts.alias: ts for ts in self.tables.values()}
        self.by_canonical: dict[str, TableSample] = {
            f"{ts.table} {ts.alias}": ts for ts in self.tables.values()
        }
        computed = compute_fingerprint(self.tables, self.n_samples)
        if fingerprint is not None and fingerprint != computed:
            raise ValueError(
                f"Sample store fingerprint mismatch! Manifest has {fingerprint}, "
                f"computed {computed}."
            )
        self.fingerprint = computed

    def get_table(self, key: str) -> TableSample:
        """Look up by base table name ('title'), alias ('t'), or canonical ('title t')."""
        if key in self.tables:
            return self.tables[key]
        if key in self.by_alias:
            return self.by_alias[key]
        if key in self.by_canonical:
            return self.by_canonical[key]
        raise KeyError(f"Table '{key}' not found in sample store.")

    def get_column(self, canonical_col: str) -> ColumnSample:
        """Look up a column by canonical '<alias>.<column>' name (e.g. 't.production_year')."""
        alias, col = canonical_col.split(".", 1)
        return self.by_alias[alias].columns[col]

    def save(self, out_dir: Path) -> Path:
        """Persist materialized samples (.npz + .csv per table + manifest.json)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_payload: dict[str, np.ndarray] = {}
        table_meta: dict[str, dict] = {}

        for table in sorted(self.tables):
            ts = self.tables[table]
            npz_payload[f"{table}__sample_id"] = ts.sample_ids.astype(np.int64)
            col_names = list(ts.columns.keys())
            for col, cs in ts.columns.items():
                npz_payload[f"{table}__{col}__val"] = cs.values.astype(np.int64)
                npz_payload[f"{table}__{col}__null"] = cs.is_null.astype(np.bool_)

            # Also save human-readable CSV for inspection & reproducibility.
            csv_path = out_dir / f"{table}.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["sample_id", *col_names])
                for i in range(ts.n_samples):
                    row = [int(ts.sample_ids[i])]
                    for col in col_names:
                        cs = ts.columns[col]
                        row.append("" if cs.is_null[i] else int(cs.values[i]))
                    writer.writerow(row)

            table_meta[table] = {
                "alias": ts.alias,
                "n_samples": ts.n_samples,
                "columns": col_names,
                "null_counts": {c: int(ts.columns[c].is_null.sum()) for c in col_names},
                "sha256": _table_digest(ts),
            }

        np.savez_compressed(out_dir / "samples.npz", **npz_payload)
        manifest = {
            "format_version": 1,
            "seed": self.seed,
            "n_samples": self.n_samples,
            "fingerprint": self.fingerprint,
            "tables": table_meta,
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, samples_dir: Path = DEFAULT_SAMPLES_DIR) -> "SampleStore":
        """Load persisted samples into memory and verify their SHA-256 fingerprint."""
        manifest_path = samples_dir / "manifest.json"
        npz_path = samples_dir / "samples.npz"
        if not manifest_path.exists() or not npz_path.exists():
            raise FileNotFoundError(
                f"Materialized samples not found in {samples_dir}. "
                f"Run `uv run python -m lca.db.samples generate` first."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data = np.load(npz_path)
        tables: dict[str, TableSample] = {}
        for table, meta in manifest["tables"].items():
            sample_ids = np.asarray(data[f"{table}__sample_id"], dtype=np.int64)
            cols: dict[str, ColumnSample] = {}
            for col in meta["columns"]:
                vals = np.asarray(data[f"{table}__{col}__val"], dtype=np.int64)
                nulls = np.asarray(data[f"{table}__{col}__null"], dtype=np.bool_)
                cols[col] = ColumnSample(values=vals, is_null=nulls)
            tables[table] = TableSample(
                table=table,
                alias=meta["alias"],
                sample_ids=sample_ids,
                columns=cols,
            )
        return cls(
            tables,
            seed=manifest["seed"],
            n_samples=manifest["n_samples"],
            fingerprint=manifest["fingerprint"],
        )

    @classmethod
    def from_raw_rows(
        cls,
        raw_tables: dict[str, dict[str, list[int | None]]],
        *,
        seed: int = DEFAULT_SAMPLE_SEED,
    ) -> "SampleStore":
        """Build an in-memory SampleStore from Python lists (useful for unit tests)."""
        tables: dict[str, TableSample] = {}
        n_samples: int | None = None
        for table, col_dict in raw_tables.items():
            alias = TABLE_TO_ALIAS[table]
            cols: dict[str, ColumnSample] = {}
            for col, raw_vals in col_dict.items():
                if n_samples is None:
                    n_samples = len(raw_vals)
                elif len(raw_vals) != n_samples:
                    raise ValueError(f"All sample columns must have length {n_samples}, got {len(raw_vals)}")
                is_null = np.array([v is None for v in raw_vals], dtype=np.bool_)
                vals = np.array([0 if v is None else int(v) for v in raw_vals], dtype=np.int64)
                cols[col] = ColumnSample(values=vals, is_null=is_null)
            assert n_samples is not None
            tables[table] = TableSample(
                table=table,
                alias=alias,
                sample_ids=np.arange(n_samples, dtype=np.int64),
                columns=cols,
            )
        return cls(tables, seed=seed, n_samples=n_samples or 0)


def _table_digest(ts: TableSample) -> str:
    h = hashlib.sha256()
    h.update(ts.table.encode("utf-8"))
    h.update(b"\x00")
    h.update(ts.sample_ids.astype("<i8").tobytes())
    for col in sorted(ts.columns):
        cs = ts.columns[col]
        h.update(col.encode("utf-8"))
        h.update(b"\x00")
        h.update(cs.values.astype("<i8").tobytes())
        h.update(cs.is_null.astype(np.uint8).tobytes())
    return h.hexdigest()


def compute_fingerprint(tables: dict[str, TableSample], n_samples: int) -> str:
    """Deterministic SHA-256 fingerprint across all materialized base-table samples."""
    h = hashlib.sha256()
    h.update(f"lca-samples-v1:{n_samples}:".encode("utf-8"))
    for table in sorted(tables):
        h.update(table.encode("utf-8"))
        h.update(b"=")
        h.update(_table_digest(tables[table]).encode("ascii"))
        h.update(b";")
    return h.hexdigest()


def _table_seed(global_seed: int, table: str) -> int:
    digest = hashlib.sha256(f"{global_seed}:{table}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _sample_one_table(conn, table: str, n_samples: int, seed: int) -> TableSample:
    """Uniformly sample `n_samples` rows without replacement from PostgreSQL `table`."""
    cols = SAMPLED_COLUMNS[table]
    col_sql = ", ".join(cols)
    rng = np.random.default_rng(_table_seed(seed, table))

    with conn.cursor() as cur:
        cur.execute(f"SELECT MIN(id), MAX(id), COUNT(*) FROM {table};")
        min_id, max_id, total_rows = cur.fetchone()
        min_id, max_id, total_rows = int(min_id), int(max_id), int(total_rows)
        if total_rows < n_samples:
            raise ValueError(f"Table {table} has only {total_rows} rows (< {n_samples}).")

        if min_id == 1 and max_id == total_rows:
            # Contiguous 1..N integer primary key -> O(k) exact uniform sample via PK index!
            sampled_ids = np.sort(rng.choice(total_rows, size=n_samples, replace=False) + 1)
            cur.execute(
                f"SELECT {col_sql} FROM {table} WHERE id = ANY(%s) ORDER BY id;",
                (sampled_ids.tolist(),),
            )
            rows = cur.fetchall()
        elif (max_id - min_id + 1) <= total_rows * 4:
            # Sparse IDs with moderate density -> exact uniform rejection sampling via PK index.
            chosen: dict[int, tuple] = {}
            span = max_id - min_id + 1
            batch_size = max(n_samples * 2, 2000)
            while len(chosen) < n_samples:
                candidates = (rng.integers(0, span, size=batch_size) + min_id).tolist()
                cur.execute(
                    f"SELECT {col_sql} FROM {table} WHERE id = ANY(%s);",
                    (candidates,),
                )
                found = {int(r[0]): r for r in cur.fetchall()}
                for cid in candidates:
                    if cid in found and cid not in chosen:
                        chosen[cid] = found[cid]
                        if len(chosen) == n_samples:
                            break
            rows = [chosen[k] for k in sorted(chosen)]
        else:
            # Very sparse fallback: load ordered IDs and sample uniformly without replacement.
            cur.execute(f"SELECT id FROM {table} ORDER BY id;")
            all_ids = np.fromiter((r[0] for r in cur), dtype=np.int64)
            sampled_ids = np.sort(rng.choice(all_ids, size=n_samples, replace=False))
            cur.execute(
                f"SELECT {col_sql} FROM {table} WHERE id = ANY(%s) ORDER BY id;",
                (sampled_ids.tolist(),),
            )
            rows = cur.fetchall()

    if len(rows) != n_samples:
        raise RuntimeError(f"Expected {n_samples} sampled rows from {table}, got {len(rows)}.")

    col_samples: dict[str, ColumnSample] = {}
    for col_idx, col_name in enumerate(cols):
        is_null = np.array([r[col_idx] is None for r in rows], dtype=np.bool_)
        values = np.array([0 if r[col_idx] is None else int(r[col_idx]) for r in rows], dtype=np.int64)
        col_samples[col_name] = ColumnSample(values=values, is_null=is_null)

    return TableSample(
        table=table,
        alias=TABLE_TO_ALIAS[table],
        sample_ids=np.arange(n_samples, dtype=np.int64),
        columns=col_samples,
    )


def materialize_samples_in_pg(cfg: PGConfig, store: SampleStore, schema_name: str = PG_SAMPLES_SCHEMA) -> None:
    """Create PostgreSQL sample tables (`lca_samples.sample_<table>`) matching `store`."""
    with connect_pg(cfg, readonly=False) as conn:
        with conn.cursor() as cur:
            cur.execute(pg_sql.SQL("CREATE SCHEMA IF NOT EXISTS {};").format(pg_sql.Identifier(schema_name)))
            cur.execute(
                pg_sql.SQL("GRANT USAGE ON SCHEMA {} TO {};").format(
                    pg_sql.Identifier(schema_name), pg_sql.Identifier(cfg.ro_user)
                )
            )
            for table in IMDB_TABLES:
                ts = store.tables[table]
                sample_table = f"sample_{table}"
                col_names = list(ts.columns.keys())
                col_defs = ", ".join(["sample_id integer PRIMARY KEY", *(f"{c} integer" for c in col_names)])
                cur.execute(f"DROP TABLE IF EXISTS {schema_name}.{sample_table};")
                cur.execute(f"CREATE TABLE {schema_name}.{sample_table} ({col_defs});")
                placeholders = ", ".join(["%s"] * (1 + len(col_names)))
                insert_sql = f"INSERT INTO {schema_name}.{sample_table} VALUES ({placeholders});"
                rows = [
                    (
                        int(ts.sample_ids[i]),
                        *(None if ts.columns[c].is_null[i] else int(ts.columns[c].values[i]) for c in col_names),
                    )
                    for i in range(ts.n_samples)
                ]
                cur.executemany(insert_sql, rows)
                cur.execute(f"ANALYZE {schema_name}.{sample_table};")
            cur.execute(
                pg_sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA {} TO {};").format(
                    pg_sql.Identifier(schema_name), pg_sql.Identifier(cfg.ro_user)
                )
            )
        conn.commit()
    print(f"Materialized {len(IMDB_TABLES)} sample tables in PostgreSQL schema '{schema_name}'.", flush=True)


def generate_samples(
    cfg: PGConfig,
    *,
    seed: int = DEFAULT_SAMPLE_SEED,
    n_samples: int = N_SAMPLES,
    out_dir: Path | None = None,
    materialize_pg: bool = False,
) -> SampleStore:
    """Generate uniform samples from PostgreSQL, persist to disk, and optionally materialize in PG."""
    if out_dir is None:
        out_dir = DEFAULT_SAMPLES_DIR.parent / f"seed{seed}"
    t0 = time.time()
    tables: dict[str, TableSample] = {}
    with connect_pg(cfg, readonly=True) as conn:
        for table in IMDB_TABLES:
            t_tbl = time.perf_counter()
            ts = _sample_one_table(conn, table, n_samples=n_samples, seed=seed)
            tables[table] = ts
            null_info = ", ".join(
                f"{c}={int(cs.is_null.sum())} nulls" for c, cs in ts.columns.items() if cs.is_null.any()
            )
            suffix = f" ({null_info})" if null_info else ""
            print(
                f"  Sampled {table:16s} ({ts.n_samples} rows) in {(time.perf_counter() - t_tbl) * 1000:.1f} ms{suffix}",
                flush=True,
            )

    store = SampleStore(tables, seed=seed, n_samples=n_samples)
    store.save(out_dir)
    print(
        f"Saved samples to {out_dir} in {time.time() - t0:.2f}s | fingerprint={store.fingerprint[:16]}...",
        flush=True,
    )
    if materialize_pg:
        materialize_samples_in_pg(cfg, store)
    return store


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_pg_args(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Sample 1,000 rows per table from PostgreSQL and save.")
    p_gen.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    p_gen.add_argument("--n-samples", type=int, default=N_SAMPLES)
    p_gen.add_argument("--out-dir", type=Path, default=None)
    p_gen.add_argument("--materialize-pg", action="store_true", help="Also create lca_samples.sample_* tables in PG.")

    p_ins = sub.add_parser("inspect", help="Load and display summary of persisted samples.")
    p_ins.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)

    p_mat = sub.add_parser("materialize-pg", help="Load persisted samples and materialize into PostgreSQL.")
    p_mat.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)

    args = ap.parse_args(argv)
    cfg = pg_config_from_args(args)

    if args.cmd == "generate":
        generate_samples(
            cfg,
            seed=args.seed,
            n_samples=args.n_samples,
            out_dir=args.out_dir,
            materialize_pg=args.materialize_pg,
        )
    elif args.cmd == "inspect":
        store = SampleStore.load(args.samples_dir)
        print(f"Samples dir : {args.samples_dir}")
        print(f"Seed        : {store.seed}")
        print(f"N samples   : {store.n_samples}")
        print(f"Fingerprint : {store.fingerprint}")
        for table in IMDB_TABLES:
            ts = store.tables[table]
            col_summary = ", ".join(
                f"{c}[min={cs.values[~cs.is_null].min()}, max={cs.values[~cs.is_null].max()}, nulls={int(cs.is_null.sum())}]"
                for c, cs in ts.columns.items()
            )
            print(f"  {table:16s} ({ts.alias:6s}): {col_summary}")
    elif args.cmd == "materialize-pg":
        store = SampleStore.load(args.samples_dir)
        materialize_samples_in_pg(cfg, store)


if __name__ == "__main__":
    main()
