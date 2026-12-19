"""Comprehensive unit and live-PostgreSQL integration tests for lca.db.

Run unit tests (offline, fast):
    uv run pytest tests/test_db_integration.py -m "not live_db"

Run full test suite including live PostgreSQL & retrained checkpoint tests:
    uv run pytest tests/test_db_integration.py -v
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from lca.config import N_SAMPLES, ROOT, load_experiment
from lca.data import _encode, _read_bitmaps, load_schema
from lca.db import IMDB_TABLES, PGConfig, SAMPLED_COLUMNS, connect_pg
from lca.db.bitmaps import (
    encode_parsed_queries,
    generate_bitmaps_for_parsed,
    pack_bitmaps,
    read_bitmaps,
    write_bitmaps,
)
from lca.db.dataset import SampleFingerprintMismatchError, load_checkpoint_model, schema_to_dict
from lca.db.parser import UnsupportedSQLError, parse_sql
from lca.db.predict import (
    DEFAULT_ATTN_CKPT,
    DEFAULT_MSCN_CKPT,
    CardinalityPredictor,
    compute_qerror,
    estimate_pg_cardinality,
    execute_ground_truth,
    extract_pg_plan_rows,
)
from lca.db.samples import PG_SAMPLES_SCHEMA, SampleStore
from lca.models import build_model


def _pg_available() -> bool:
    try:
        with connect_pg(PGConfig.from_env(), readonly=True, timeout_ms=3000) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM title LIMIT 1;")
                return cur.fetchone() is not None
    except Exception:
        return False


def _make_synthetic_store(seed: int = 7) -> SampleStore:
    """Create a deterministic in-memory 1,000-row SampleStore with deliberate NULLs."""
    rng = np.random.default_rng(seed)
    raw: dict[str, dict[str, list[int | None]]] = {}
    for table in IMDB_TABLES:
        cols: dict[str, list[int | None]] = {}
        for col in SAMPLED_COLUMNS[table]:
            if col == "id":
                cols[col] = list(range(1, N_SAMPLES + 1))
            elif col == "production_year":
                vals: list[int | None] = rng.integers(1900, 2019, size=N_SAMPLES).tolist()
                # Inject 50 SQL NULL values at deterministic positions.
                for idx in range(0, N_SAMPLES, 20):
                    vals[idx] = None
                cols[col] = vals
            elif col == "company_type_id":
                cols[col] = rng.choice([1, 2], size=N_SAMPLES).tolist()
            elif col == "kind_id":
                cols[col] = rng.choice([1, 2, 3, 4, 6, 7], size=N_SAMPLES).tolist()
            elif col == "info_type_id":
                cols[col] = rng.choice([99, 100, 101], size=N_SAMPLES).tolist()
            else:
                cols[col] = rng.integers(1, 500, size=N_SAMPLES).tolist()
        raw[table] = cols
    return SampleStore.from_raw_rows(raw, seed=seed)


# ---------------------------------------------------------------------------
# Phase 3: SQL Parsing, Alias Normalization, Join Normalization
# ---------------------------------------------------------------------------

class TestSQLParser:
    def test_single_table_no_predicates(self):
        pq = parse_sql("SELECT COUNT(*) FROM title t;")
        assert pq.tables == ("title t",)
        assert pq.joins == ()
        assert pq.predicates == ()
        assert pq.joins_for_encoding() == [""]
        assert pq.predicates_for_encoding() == [[""]]
        assert "SELECT *" in pq.explain_sql.upper()

    def test_explicit_inner_join_and_multiple_predicates(self):
        sql = """
        SELECT COUNT(*)
        FROM title t
        INNER JOIN movie_companies mc ON t.id = mc.movie_id
        WHERE t.production_year > 2000
          AND t.production_year < 2010
          AND mc.company_type_id = 2;
        """
        pq = parse_sql(sql)
        assert pq.tables == ("title t", "movie_companies mc")
        assert pq.joins == ("t.id=mc.movie_id",)
        assert [(p.column, p.op, p.raw_value) for p in pq.predicates] == [
            ("t.production_year", ">", "2000"),
            ("t.production_year", "<", "2010"),
            ("mc.company_type_id", "=", "2"),
        ]

    def test_implicit_comma_join(self):
        sql = (
            "SELECT COUNT(*) FROM movie_companies mc, title t, movie_info_idx mi_idx "
            "WHERE t.id=mc.movie_id AND t.id=mi_idx.movie_id "
            "AND mi_idx.info_type_id=112 AND mc.company_type_id=2;"
        )
        pq = parse_sql(sql)
        assert pq.tables == ("movie_companies mc", "title t", "movie_info_idx mi_idx")
        assert pq.joins == ("t.id=mc.movie_id", "t.id=mi_idx.movie_id")
        assert pq.predicates_for_encoding() == [
            ["mi_idx.info_type_id", "=", "112"],
            ["mc.company_type_id", "=", "2"],
        ]

    def test_alias_normalization_custom_and_unaliased(self):
        sql1 = (
            "SELECT COUNT(*) FROM title AS movies "
            "JOIN movie_companies AS comps ON comps.movie_id = movies.id "
            "WHERE movies.production_year > 2005 AND comps.company_type_id = 1"
        )
        pq1 = parse_sql(sql1)
        assert pq1.tables == ("title t", "movie_companies mc")
        assert pq1.joins == ("t.id=mc.movie_id",)
        assert pq1.alias_map == {"movies": "t", "comps": "mc"}
        assert [(p.column, p.op, p.raw_value) for p in pq1.predicates] == [
            ("t.production_year", ">", "2005"),
            ("mc.company_type_id", "=", "1"),
        ]

        sql2 = (
            "SELECT COUNT(*) FROM title JOIN movie_keyword ON movie_keyword.movie_id = title.id "
            "WHERE 2000 < production_year AND keyword_id = 117"
        )
        pq2 = parse_sql(sql2)
        assert pq2.tables == ("title t", "movie_keyword mk")
        assert pq2.joins == ("t.id=mk.movie_id",)
        assert [(p.column, p.op, p.raw_value) for p in pq2.predicates] == [
            ("t.production_year", ">", "2000"),
            ("mk.keyword_id", "=", "117"),
        ]

    def test_join_direction_normalization(self):
        sql = (
            "SELECT COUNT(*) FROM cast_info ci, title t, movie_info mi "
            "WHERE ci.movie_id = t.id AND mi.movie_id = t.id AND ci.role_id = 2"
        )
        pq = parse_sql(sql)
        assert pq.joins == ("t.id=ci.movie_id", "t.id=mi.movie_id")

    @pytest.mark.parametrize(
        "bad_sql",
        [
            "SELECT * FROM title t WHERE t.production_year > 2000",
            "SELECT COUNT(t.id) FROM title t",
            "SELECT COUNT(DISTINCT t.id) FROM title t",
            "SELECT COUNT(*) FROM title t WHERE t.production_year > 2000 OR t.kind_id = 1",
            "SELECT COUNT(*) FROM title t LEFT JOIN movie_companies mc ON t.id = mc.movie_id",
            "SELECT COUNT(*) FROM title t WHERE t.production_year >= 2000",
            "SELECT COUNT(*) FROM title t WHERE t.production_year BETWEEN 2000 AND 2010",
            "SELECT COUNT(*) FROM title t WHERE t.kind_id IN (1, 2)",
            "SELECT COUNT(*) FROM title t WHERE t.title LIKE 'Star%'",
            "SELECT COUNT(*) FROM title t WHERE t.production_year IS NULL",
            "SELECT COUNT(*) FROM title t WHERE t.imdb_id = 5",
            "SELECT COUNT(*) FROM title t, movie_companies mc WHERE t.production_year > 2000",  # Cartesian
            "SELECT COUNT(*) FROM title t1, title t2 WHERE t1.id = t2.id",  # self-join
            "SELECT COUNT(*) FROM unknown_table u",
            "SELECT COUNT(*) FROM title t GROUP BY t.kind_id",
            "SELECT COUNT(*) FROM title t LIMIT 10",
            "DELETE FROM title WHERE id = 1",
            "SELECT COUNT(*) FROM title t; DROP TABLE title;",
            "SELECT COUNT(*) FROM (SELECT * FROM title) sub",
        ],
    )
    def test_rejects_unsupported_sql(self, bad_sql: str):
        with pytest.raises(UnsupportedSQLError):
            parse_sql(bad_sql)


# ---------------------------------------------------------------------------
# Phase 4: Dynamic Bitmaps, NULL Semantics, Serialization, Feature Encoding
# ---------------------------------------------------------------------------

class TestBitmapsAndEncoding:
    def test_multiple_predicates_on_one_table_and_no_predicate_table(self):
        store = _make_synthetic_store()
        pq = parse_sql(
            "SELECT COUNT(*) FROM title t "
            "JOIN movie_companies mc ON t.id = mc.movie_id "
            "WHERE t.production_year > 2000 AND t.production_year < 2010;"
        )
        bm = generate_bitmaps_for_parsed(pq, store)
        assert bm.shape == (2, N_SAMPLES)
        assert bm.dtype == np.uint8

        # Verify title bitmap matches both conditions AND excludes NULLs.
        cs = store.get_column("t.production_year")
        expected_t = (~cs.is_null) & (cs.values > 2000) & (cs.values < 2010)
        assert np.array_equal(bm[0], expected_t.astype(np.uint8))
        # NULL positions must strictly be 0.
        assert np.all(bm[0, cs.is_null] == 0)

        # movie_companies has no local predicate -> all ones (join is NOT evaluated locally!).
        assert int(bm[1].sum()) == N_SAMPLES

    def test_null_semantics_for_all_operators(self):
        store = SampleStore.from_raw_rows(
            {
                "title": {
                    "id": [1, 2, 3, 4],
                    "kind_id": [1, 1, 1, 1],
                    "production_year": [None, 1995, 2000, 2010],
                }
            }
        )
        for op, val, expected in (
            ("=", 2000, [0, 0, 1, 0]),
            ("<", 2000, [0, 1, 0, 0]),
            (">", 2000, [0, 0, 0, 1]),
            ("<", 9999, [0, 1, 1, 1]),  # NULL < 9999 is UNKNOWN (False)
            (">", -9999, [0, 1, 1, 1]),  # NULL > -9999 is UNKNOWN (False)
        ):
            pq = parse_sql(f"SELECT COUNT(*) FROM title t WHERE t.production_year {op} {val};")
            bm = generate_bitmaps_for_parsed(pq, store)
            assert bm[0].tolist() == expected

    def test_empty_sample_matches(self):
        store = _make_synthetic_store()
        pq = parse_sql("SELECT COUNT(*) FROM movie_info_idx mi_idx WHERE mi_idx.info_type_id = 112;")
        bm = generate_bitmaps_for_parsed(pq, store)
        assert bm.shape == (1, N_SAMPLES)
        assert int(bm[0].sum()) == 0

    def test_bitmap_serialization_matches_lca_data_format(self, tmp_path: Path):
        store = _make_synthetic_store()
        queries = [
            parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year > 2000"),
            parse_sql(
                "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id "
                "WHERE t.kind_id = 7 AND mc.company_type_id = 2"
            ),
            parse_sql("SELECT COUNT(*) FROM movie_info_idx mi_idx WHERE mi_idx.info_type_id = 112"),
        ]
        bms = [generate_bitmaps_for_parsed(q, store) for q in queries]
        bm_file = tmp_path / "test.bitmaps"
        write_bitmaps(bm_file, bms)

        # Verify byte length: 4-byte little-endian count + 125 bytes per table bitmap.
        expected_bytes = sum(4 + len(q.tables) * (N_SAMPLES // 8) for q in queries)
        assert bm_file.stat().st_size == expected_bytes

        # Read back using BOTH our reader and original lca.data._read_bitmaps.
        loaded_ours = read_bitmaps(bm_file, len(queries))
        loaded_orig = _read_bitmaps(tmp_path / "test", [list(q.tables) for q in queries], no_bitmaps=False)
        for orig, a, b in zip(bms, loaded_ours, loaded_orig):
            assert np.array_equal(orig, a)
            assert np.array_equal(orig, b)

        # Verify explicit bit order (MSB-first within each byte, matching numpy.packbits default).
        b_single = np.zeros((1, N_SAMPLES), dtype=np.uint8)
        b_single[0, 0] = 1
        b_single[0, 7] = 1
        raw = pack_bitmaps(b_single)
        assert int.from_bytes(raw[:4], "little") == 1
        assert raw[4] == 0b10000001

    def test_feature_dimensions_and_encoding_parity(self):
        schema = load_schema()
        store = _make_synthetic_store()
        pq = parse_sql(
            "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id "
            "WHERE t.production_year > 2005 AND mc.company_type_id = 2"
        )
        bm = generate_bitmaps_for_parsed(pq, store)
        s_t, p_t, j_t, s_m, p_m, j_m = encode_parsed_queries([pq], [bm], schema)

        assert schema.feats == (1006, 13, 6)
        assert tuple(s_t.shape) == (1, 2, 1006)
        assert tuple(p_t.shape) == (1, 2, 13)
        assert tuple(j_t.shape) == (1, 1, 6)
        assert torch.all(s_m == 1.0) and torch.all(p_m == 1.0) and torch.all(j_m == 1.0)

        # Check exact parity with lca.data._encode
        s_enc, p_enc, j_enc = _encode(
            [list(pq.tables)], [bm], [pq.predicates_for_encoding()], [pq.joins_for_encoding()], schema
        )
        assert np.allclose(s_t[0].numpy(), np.asarray(s_enc[0]))
        assert np.allclose(p_t[0].numpy(), np.asarray(p_enc[0]))
        assert np.allclose(j_t[0].numpy(), np.asarray(j_enc[0]))

    def test_checkpoint_fingerprint_compatibility(self, tmp_path: Path):
        schema = load_schema()
        store_a = _make_synthetic_store(seed=10)
        store_b = _make_synthetic_store(seed=11)
        assert store_a.fingerprint != store_b.fingerprint

        cfg = load_experiment("mscn-stable")
        model = build_model(schema.feats, cfg)
        ckpt_path = tmp_path / "dummy.pt"
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": cfg,
                "feats": schema.feats,
                "schema": schema_to_dict(schema),
                "sample_fingerprint": store_a.fingerprint,
            },
            ckpt_path,
        )

        # Compatible sample store loads cleanly.
        loaded_m, loaded_s, _ = load_checkpoint_model(ckpt_path, store_a, torch.device("cpu"))
        assert loaded_s.feats == schema.feats
        assert loaded_m is not None

        # Incompatible sample store is strictly rejected.
        with pytest.raises(SampleFingerprintMismatchError):
            load_checkpoint_model(ckpt_path, store_b, torch.device("cpu"))

    def test_pg_explain_extractor_handles_aggregate_fallback(self):
        direct_plan = [{"Planning Time": 0.42, "Plan": {"Node Type": "Hash Join", "Plan Rows": 12345}}]
        rows, pms = extract_pg_plan_rows(direct_plan)
        assert rows == 12345.0 and pms == 0.42

        agg_plan = [
            {
                "Planning Time": 0.55,
                "Plan": {
                    "Node Type": "Aggregate",
                    "Plan Rows": 1,
                    "Plans": [{"Node Type": "Seq Scan", "Plan Rows": 98765}],
                },
            }
        ]
        rows2, pms2 = extract_pg_plan_rows(agg_plan)
        assert rows2 == 98765.0 and pms2 == 0.55

    def test_qerror_zero_cardinality_convention(self):
        q, sq = compute_qerror(50.0, 25)
        assert q == 2.0 and sq == 2.0
        q0, sq0 = compute_qerror(17.0, 0)
        assert q0 is None and sq0 == 17.0

    def test_padding_invariance_mscn_and_attention(self):
        """Single-query inference with minimal padding must match padded batch inference."""
        schema = load_schema()
        store = _make_synthetic_store()
        q1 = parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year > 2005")
        q2 = parse_sql(
            "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id "
            "JOIN movie_keyword mk ON t.id = mk.movie_id "
            "WHERE t.kind_id = 1 AND t.production_year > 1990 AND mc.company_type_id = 2 AND mk.keyword_id < 100"
        )
        bm1 = generate_bitmaps_for_parsed(q1, store)
        bm2 = generate_bitmaps_for_parsed(q2, store)

        single_t = encode_parsed_queries([q1], [bm1], schema)
        batch_t = encode_parsed_queries([q1, q2], [bm1, bm2], schema)

        torch.manual_seed(0)
        for exp_name in ("mscn-stable", "attn-stable"):
            model = build_model(schema.feats, load_experiment(exp_name)).eval()
            with torch.no_grad():
                out_single = model(*single_t).view(-1)[0].item()
                out_batch = model(*batch_t).view(-1)[0].item()
            assert abs(out_single - out_batch) < 1e-5, f"{exp_name} padding mismatch: {out_single} vs {out_batch}"


# ---------------------------------------------------------------------------
# Live PostgreSQL Integration Tests
# ---------------------------------------------------------------------------

@pytest.mark.live_db
@pytest.mark.skipif(not _pg_available(), reason="Live PostgreSQL IMDb database is not reachable")
class TestLivePostgreSQLIntegration:
    def test_readonly_connection_blocks_writes(self):
        import psycopg
        with connect_pg(PGConfig.from_env(), readonly=True, timeout_ms=5000) as conn:
            with conn.cursor() as cur:
                with pytest.raises(psycopg.Error):
                    cur.execute("CREATE TABLE should_fail (x int);")
            conn.rollback()
    def test_first_job_light_query_ground_truth_is_715(self):
        first_sql = (ROOT / "workloads" / "job-light.sql").read_text(encoding="utf-8").splitlines()[0].strip()
        pq = parse_sql(first_sql)
        with connect_pg(PGConfig.from_env(), readonly=True, timeout_ms=30_000) as conn:
            actual, _ = execute_ground_truth(conn, pq)
            pg_est, _, _ = estimate_pg_cardinality(conn, pq)
        assert actual == 715
        assert pg_est >= 1.0

    def test_bitmaps_match_postgresql_sample_tables_bit_for_bit(self):
        store = SampleStore.load()
        test_queries = [
            "SELECT COUNT(*) FROM title t WHERE t.production_year > 2000 AND t.production_year < 2010;",
            "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id WHERE mc.company_type_id = 2;",
            "SELECT COUNT(*) FROM title t JOIN movie_info_idx mi_idx ON t.id = mi_idx.movie_id WHERE mi_idx.info_type_id = 112 AND t.kind_id = 7;",
            "SELECT COUNT(*) FROM cast_info ci WHERE ci.role_id > 2 AND ci.person_id < 1000000;",
            "SELECT COUNT(*) FROM movie_info mi WHERE mi.info_type_id = 16;",
            "SELECT COUNT(*) FROM movie_keyword mk WHERE mk.keyword_id < 5000;",
        ]
        with connect_pg(PGConfig.from_env(), readonly=True, timeout_ms=15_000) as conn:
            with conn.cursor() as cur:
                for sql in test_queries:
                    pq = parse_sql(sql)
                    bm = generate_bitmaps_for_parsed(pq, store)
                    for idx, tbl_str in enumerate(pq.tables):
                        base_table, canon_alias = tbl_str.split(" ", 1)
                        local_preds = [p for p in pq.predicates if p.alias == canon_alias]
                        where_sql = (
                            " WHERE " + " AND ".join(f"{p.col_name} {p.op} {p.raw_value}" for p in local_preds)
                            if local_preds
                            else ""
                        )
                        cur.execute(
                            f"SELECT sample_id FROM {PG_SAMPLES_SCHEMA}.sample_{base_table}{where_sql} ORDER BY sample_id;"
                        )
                        pg_ids = {int(r[0]) for r in cur.fetchall()}
                        expected = np.array([1 if i in pg_ids else 0 for i in range(store.n_samples)], dtype=np.uint8)
                        assert np.array_equal(bm[idx], expected), f"Bitmap mismatch vs PG for {tbl_str} on {sql}"

    def test_end_to_end_inference_on_unseen_sql(self):
        if not (DEFAULT_MSCN_CKPT.exists() and DEFAULT_ATTN_CKPT.exists()):
            pytest.skip("Retrained checkpoints not yet available")

        unseen_sql = (
            "SELECT COUNT(*) "
            "FROM title AS m "
            "INNER JOIN movie_companies AS c ON c.movie_id = m.id "
            "WHERE m.production_year > 2001 AND m.production_year < 2009 AND c.company_type_id = 2"
        )
        predictor = CardinalityPredictor(
            mscn_ckpt=DEFAULT_MSCN_CKPT,
            attn_ckpt=DEFAULT_ATTN_CKPT,
            device="cpu",
        )
        with connect_pg(PGConfig.from_env(), readonly=True, timeout_ms=30_000) as conn:
            res = predictor.predict_one(unseen_sql, pg_conn=conn, execute=True, inspect=True)

        assert res.tables == ["title t", "movie_companies mc"]
        assert res.joins == ["t.id=mc.movie_id"]
        assert res.estimates["mscn"] is not None and res.estimates["mscn"] >= 1.0
        assert res.estimates["attn"] is not None and res.estimates["attn"] >= 1.0
        assert res.estimates["postgres"] is not None and res.estimates["postgres"] >= 1.0
        assert res.actual is not None and res.actual > 0
        assert res.qerrors["mscn"] is not None and res.qerrors["mscn"] >= 1.0
        assert res.qerrors["attn"] is not None and res.qerrors["attn"] >= 1.0
        assert res.qerrors["postgres"] is not None and res.qerrors["postgres"] >= 1.0
        assert res.timings_ms["ground_truth_exec"] is not None
        assert res.inspection is not None
        assert res.inspection["tensor_shapes"]["samples"] == [1, 2, 1006]
