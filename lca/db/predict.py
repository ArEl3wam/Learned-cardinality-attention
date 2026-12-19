"""Inference CLI and programmatic predictor for real SQL cardinality estimation (Phase 6).

Example:
    uv run python -m lca.db.predict \
        --sql "SELECT COUNT(*) FROM title t WHERE t.production_year > 2005"

    uv run python -m lca.db.predict \
        --sql "SELECT COUNT(*) FROM title t JOIN movie_companies mc ON t.id = mc.movie_id WHERE t.production_year > 2000 AND t.production_year < 2010 AND mc.company_type_id = 2" \
        --execute --inspect
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from lca.data import Schema, _encode
from lca.db import (
    DEFAULT_MODELS_DIR,
    DEFAULT_SAMPLES_DIR,
    PGConfig,
    add_pg_args,
    connect_pg,
    pg_config_from_args,
)
from lca.db.bitmaps import (
    encode_parsed_queries,
    generate_bitmaps_for_parsed,
    unnormalize_cardinality,
)
from lca.db.dataset import load_checkpoint_model
from lca.db.parser import ParsedQuery, UnsupportedSQLError, parse_sql
from lca.db.samples import SampleStore

DEFAULT_MSCN_CKPT = DEFAULT_MODELS_DIR / "mscn-stable" / "seed1.pt"
DEFAULT_ATTN_CKPT = DEFAULT_MODELS_DIR / "attn-stable" / "seed1.pt"


def compute_qerror(pred: float, actual: int) -> tuple[float | None, float]:
    """Compute standard q-error (for actual >= 1) and shifted q-error (max(x, 1) convention).

    Convention for zero-cardinality queries (actual == 0):
    - Standard q-error is undefined (returned as None) so zero-cardinality queries
      can be reported separately without distorting standard positive-cardinality metrics.
    - Shifted q-error uses max(pred, 1) / max(actual, 1) = max(pred, 1).
    """
    p = max(float(pred), 1.0)
    if actual <= 0:
        return None, p
    a = float(actual)
    q = max(p / a, a / p)
    return q, q


def extract_pg_plan_rows(plan_json: list | dict) -> tuple[float, float | None]:
    """Extract pre-aggregation estimated rows and planning time from EXPLAIN (FORMAT JSON)."""
    root = plan_json[0] if isinstance(plan_json, list) else plan_json
    planning_ms = root.get("Planning Time")
    node = root["Plan"]
    # Because we explain `SELECT * ...`, top node is the scan/join/gather before aggregation.
    # Defensive fallback: if an Aggregate node still appears at the top, step to its child.
    while node.get("Node Type") == "Aggregate" and node.get("Plans"):
        node = node["Plans"][0]
    est_rows = max(float(node["Plan Rows"]), 1.0)
    return est_rows, (float(planning_ms) if planning_ms is not None else None)


def estimate_pg_cardinality(conn, parsed: ParsedQuery) -> tuple[float, float, float | None]:
    """Estimate cardinality using PostgreSQL EXPLAIN (FORMAT JSON, SUMMARY true) on equivalent SELECT * query.

    Returns (estimated_rows, wall_time_ms, pg_reported_planning_ms).
    """
    explain_cmd = f"EXPLAIN (FORMAT JSON, SUMMARY true) {parsed.explain_sql}"
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(explain_cmd)
        payload = cur.fetchone()[0]
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if isinstance(payload, str):
        payload = json.loads(payload)
    est_rows, pg_plan_ms = extract_pg_plan_rows(payload)
    return est_rows, wall_ms, pg_plan_ms


def execute_ground_truth(conn, parsed: ParsedQuery) -> tuple[int, float]:
    """Execute actual SELECT COUNT(*) query against PostgreSQL (timed separately)."""
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(parsed.count_sql)
        actual = int(cur.fetchone()[0])
    exec_ms = (time.perf_counter() - t0) * 1000.0
    return actual, exec_ms


@dataclass
class PredictionResult:
    sql: str
    tables: list[str]
    joins: list[str]
    predicates: list[list[str]]
    sample_matches: dict[str, int]
    n_samples: int
    estimates: dict[str, float | None]
    actual: int | None
    qerrors: dict[str, float | None]
    shifted_qerrors: dict[str, float | None]
    timings_ms: dict[str, float | None]
    inspection: dict | None = None


class CardinalityPredictor:
    """End-to-end predictor combining SQL parsing, sample bitmaps, MSCN, AttentionMSCN, and PostgreSQL."""

    def __init__(
        self,
        *,
        samples_dir: Path = DEFAULT_SAMPLES_DIR,
        mscn_ckpt: Path | None = DEFAULT_MSCN_CKPT,
        attn_ckpt: Path | None = DEFAULT_ATTN_CKPT,
        device: str = "auto",
    ) -> None:
        t0 = time.perf_counter()
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.sample_store = SampleStore.load(samples_dir)
        self.models: dict[str, torch.nn.Module] = {}
        self.schemas: dict[str, Schema] = {}
        self.ckpt_meta: dict[str, dict] = {}

        if mscn_ckpt is not None:
            m, s, meta = load_checkpoint_model(mscn_ckpt, self.sample_store, self.device)
            self.models["mscn"] = m
            self.schemas["mscn"] = s
            self.ckpt_meta["mscn"] = meta
        if attn_ckpt is not None:
            m, s, meta = load_checkpoint_model(attn_ckpt, self.sample_store, self.device)
            self.models["attn"] = m
            self.schemas["attn"] = s
            self.ckpt_meta["attn"] = meta

        # Verify schemas match if both models are loaded.
        if "mscn" in self.schemas and "attn" in self.schemas:
            assert self.schemas["mscn"].feats == self.schemas["attn"].feats
            assert self.schemas["mscn"].min_val == self.schemas["attn"].min_val
            assert self.schemas["mscn"].max_val == self.schemas["attn"].max_val

        self.schema: Schema | None = next(iter(self.schemas.values()), None)
        self.load_time_ms = (time.perf_counter() - t0) * 1000.0

    def warmup(self, n_iters: int = 3) -> None:
        """Run dummy forward passes so warm inference timings exclude first-call overhead."""
        if not self.models or self.schema is None:
            return
        sample_sql = "SELECT COUNT(*) FROM title t WHERE t.production_year > 2005"
        parsed = parse_sql(sample_sql)
        bm = generate_bitmaps_for_parsed(parsed, self.sample_store)
        tensors = tuple(t.to(self.device) for t in encode_parsed_queries([parsed], [bm], self.schema))
        with torch.no_grad():
            for _ in range(n_iters):
                for model in self.models.values():
                    _ = model(*tensors)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _inspect_features(
        self,
        parsed: ParsedQuery,
        bitmaps: np.ndarray,
        tensors: tuple[torch.Tensor, ...],
    ) -> dict:
        assert self.schema is not None
        table2vec, col2vec, op2vec, join2vec = self.schema.dicts
        s_t, p_t, j_t, s_m, p_m, j_m = tensors

        table_details = []
        for idx, tbl in enumerate(parsed.tables):
            bm = bitmaps[idx]
            matched_ids = np.flatnonzero(bm)
            table_details.append(
                {
                    "table": tbl,
                    "onehot_index": int(np.argmax(table2vec[tbl])),
                    "matching_samples": int(bm.sum()),
                    "selectivity_sample": round(float(bm.mean()), 4),
                    "first_matching_sample_ids": matched_ids[:10].tolist(),
                }
            )

        pred_details = []
        for p in parsed.predicates:
            lo, hi = self.schema.col_mm[p.column]
            norm_val = (float(p.raw_value) - lo) / (hi - lo)
            pred_details.append(
                {
                    "column": p.column,
                    "op": p.op,
                    "value": p.raw_value,
                    "col_min_max": [lo, hi],
                    "normalized_value": round(float(norm_val), 6),
                    "col_onehot_index": int(np.argmax(col2vec[p.column])),
                    "op_onehot_index": int(np.argmax(op2vec[p.op])),
                }
            )

        join_details = [
            {"join": j, "onehot_index": int(np.argmax(join2vec[j]))}
            for j in parsed.joins_for_encoding()
        ]

        return {
            "sample_fingerprint": self.sample_store.fingerprint,
            "alias_map": parsed.alias_map,
            "explain_sql": parsed.explain_sql,
            "count_sql": parsed.count_sql,
            "tensor_shapes": {
                "samples": list(s_t.shape),
                "predicates": list(p_t.shape),
                "joins": list(j_t.shape),
                "sample_mask": list(s_m.shape),
                "predicate_mask": list(p_m.shape),
                "join_mask": list(j_m.shape),
            },
            "tables": table_details,
            "predicates": pred_details,
            "joins": join_details,
        }

    def predict_one(
        self,
        sql: str,
        *,
        pg_conn=None,
        execute: bool = False,
        inspect: bool = False,
    ) -> PredictionResult:
        # 1. SQL parsing
        t0 = time.perf_counter()
        parsed = parse_sql(sql)
        parse_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Dynamic bitmap generation
        t0 = time.perf_counter()
        bitmaps = generate_bitmaps_for_parsed(parsed, self.sample_store)
        bitmap_ms = (time.perf_counter() - t0) * 1000.0

        sample_matches = {tbl: int(bitmaps[i].sum()) for i, tbl in enumerate(parsed.tables)}

        # 3. Feature encoding (only if at least one neural model is loaded)
        encode_ms: float | None = None
        tensors_cpu = None
        tensors_dev = None
        if self.models and self.schema is not None:
            t0 = time.perf_counter()
            tensors_cpu = encode_parsed_queries([parsed], [bitmaps], self.schema)
            tensors_dev = tuple(t.to(self.device) for t in tensors_cpu)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            encode_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Neural network inference (timed per model)
        estimates: dict[str, float | None] = {"mscn": None, "attn": None, "postgres": None}
        mscn_ms: float | None = None
        attn_ms: float | None = None
        with torch.no_grad():
            for name in ("mscn", "attn"):
                if name in self.models and tensors_dev is not None:
                    schema = self.schemas[name]
                    t0 = time.perf_counter()
                    out = self.models[name](*tensors_dev).view(-1)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    pred_norm = float(out[0].cpu().item())
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    est = float(unnormalize_cardinality(pred_norm, schema.min_val, schema.max_val))
                    estimates[name] = est
                    if name == "mscn":
                        mscn_ms = dt_ms
                    else:
                        attn_ms = dt_ms

        # 5. PostgreSQL native estimate (pre-aggregation EXPLAIN)
        pg_wall_ms: float | None = None
        pg_plan_ms: float | None = None
        if pg_conn is not None:
            pg_est, pg_wall_ms, pg_plan_ms = estimate_pg_cardinality(pg_conn, parsed)
            estimates["postgres"] = pg_est

        # 6. Optional ground-truth COUNT(*) execution (strictly separate from prediction timing)
        actual: int | None = None
        gt_exec_ms: float | None = None
        if execute:
            if pg_conn is None:
                raise RuntimeError("Ground-truth execution (`--execute`) requires an active PostgreSQL connection.")
            actual, gt_exec_ms = execute_ground_truth(pg_conn, parsed)

        qerrs: dict[str, float | None] = {"mscn": None, "attn": None, "postgres": None}
        shifted_qerrs: dict[str, float | None] = {"mscn": None, "attn": None, "postgres": None}
        if actual is not None:
            for key in ("mscn", "attn", "postgres"):
                est = estimates[key]
                if est is not None:
                    q, sq = compute_qerror(est, actual)
                    qerrs[key] = q
                    shifted_qerrs[key] = sq

        mscn_total = (
            parse_ms + bitmap_ms + (encode_ms or 0.0) + mscn_ms
            if mscn_ms is not None
            else None
        )
        attn_total = (
            parse_ms + bitmap_ms + (encode_ms or 0.0) + attn_ms
            if attn_ms is not None
            else None
        )

        timings = {
            "parse": round(parse_ms, 4),
            "bitmaps": round(bitmap_ms, 4),
            "encode": round(encode_ms, 4) if encode_ms is not None else None,
            "mscn_infer": round(mscn_ms, 4) if mscn_ms is not None else None,
            "attn_infer": round(attn_ms, 4) if attn_ms is not None else None,
            "mscn_total": round(mscn_total, 4) if mscn_total is not None else None,
            "attn_total": round(attn_total, 4) if attn_total is not None else None,
            "pg_explain_wall": round(pg_wall_ms, 4) if pg_wall_ms is not None else None,
            "pg_planning_reported": round(pg_plan_ms, 4) if pg_plan_ms is not None else None,
            "ground_truth_exec": round(gt_exec_ms, 4) if gt_exec_ms is not None else None,
        }

        inspection = None
        if inspect:
            if tensors_cpu is not None:
                inspection = self._inspect_features(parsed, bitmaps, tensors_cpu)
            else:
                inspection = {
                    "sample_fingerprint": self.sample_store.fingerprint,
                    "alias_map": parsed.alias_map,
                    "explain_sql": parsed.explain_sql,
                    "count_sql": parsed.count_sql,
                    "sample_matches": sample_matches,
                }

        return PredictionResult(
            sql=parsed.raw_sql,
            tables=list(parsed.tables),
            joins=list(parsed.joins),
            predicates=[p.as_triplet() for p in parsed.predicates],
            sample_matches=sample_matches,
            n_samples=self.sample_store.n_samples,
            estimates=estimates,
            actual=actual,
            qerrors=qerrs,
            shifted_qerrors=shifted_qerrs,
            timings_ms=timings,
            inspection=inspection,
        )


def _fmt_num(x: float | int | None) -> str:
    if x is None:
        return "—"
    if isinstance(x, int) or abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.2f}"


def _fmt_ms(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f} ms"


def format_result(res: PredictionResult, index: int | None = None) -> str:
    lines = []
    hdr = f"=== Query #{index + 1} ===" if index is not None else "=== Cardinality Estimation ==="
    lines.append(hdr)
    lines.append(f"SQL        : {res.sql}")
    lines.append(f"Tables     : {', '.join(res.tables)}")
    lines.append(f"Joins      : {', '.join(res.joins) if res.joins else '(none)'}")
    preds_str = ", ".join(f"{c} {o} {v}" for c, o, v in res.predicates) if res.predicates else "(none)"
    lines.append(f"Predicates : {preds_str}")
    matches_str = ", ".join(f"{t}: {c}/{res.n_samples}" for t, c in res.sample_matches.items())
    lines.append(f"Samples    : {matches_str}")
    lines.append("")
    lines.append(f"{'Estimator':16s} {'Estimate':>14s} {'Actual':>14s} {'Q-error':>12s} {'Latency':>14s}")
    lines.append("-" * 74)

    rows = [
        ("MSCN", res.estimates["mscn"], res.qerrors["mscn"], res.shifted_qerrors["mscn"], res.timings_ms["mscn_total"]),
        ("AttentionMSCN", res.estimates["attn"], res.qerrors["attn"], res.shifted_qerrors["attn"], res.timings_ms["attn_total"]),
        ("PostgreSQL", res.estimates["postgres"], res.qerrors["postgres"], res.shifted_qerrors["postgres"], res.timings_ms["pg_explain_wall"]),
    ]
    for label, est, q, sq, lat in rows:
        if est is None:
            continue
        if res.actual is None:
            q_str = "—"
        elif res.actual == 0:
            q_str = f"N/A (s={sq:.2f})"
        else:
            q_str = f"{q:.3f}"
        lines.append(
            f"{label:16s} {_fmt_num(est):>14s} {_fmt_num(res.actual):>14s} {q_str:>12s} {_fmt_ms(lat):>14s}"
        )

    t = res.timings_ms
    lines.append("")
    lines.append(
        f"Timings    : parse={_fmt_ms(t['parse'])} | bitmaps={_fmt_ms(t['bitmaps'])} | "
        f"encode={_fmt_ms(t['encode'])} | mscn_nn={_fmt_ms(t['mscn_infer'])} | "
        f"attn_nn={_fmt_ms(t['attn_infer'])} | pg_explain={_fmt_ms(t['pg_explain_wall'])}"
        + (f" (pg_plan={_fmt_ms(t['pg_planning_reported'])})" if t["pg_planning_reported"] is not None else "")
    )
    if t["ground_truth_exec"] is not None:
        lines.append(f"GroundTruth: actual={res.actual:,} | execution_time={_fmt_ms(t['ground_truth_exec'])} (timed separately)")
        if res.actual == 0:
            lines.append("Note       : Actual cardinality is 0; shifted q-error s=max(pred,1)/1 is shown in parentheses.")

    if res.inspection is not None:
        lines.append("")
        lines.append("--- Detailed Feature & Bitmap Inspection ---")
        lines.append(json.dumps(res.inspection, indent=2))
    return "\n".join(lines)


def _read_sql_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    queries = []
    buf: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("--"):
            continue
        buf.append(line)
        if line.endswith(";"):
            queries.append(" ".join(buf))
            buf.clear()
    if buf:
        queries.append(" ".join(buf))
    return queries


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sql", help="Single SQL query string (`SELECT COUNT(*) ...`).")
    src.add_argument("--sql-file", type=Path, help="Path to a file containing one or more SQL queries.")

    ap.add_argument("--models", choices=("both", "mscn", "attn", "none"), default="both")
    ap.add_argument("--mscn-ckpt", type=Path, default=DEFAULT_MSCN_CKPT)
    ap.add_argument("--attn-ckpt", type=Path, default=DEFAULT_ATTN_CKPT)
    ap.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES_DIR)
    ap.add_argument("--no-pg", action="store_true", help="Skip PostgreSQL EXPLAIN estimation.")
    ap.add_argument("--execute", action="store_true", help="Also execute SELECT COUNT(*) for true cardinality.")
    ap.add_argument("--inspect", action="store_true", help="Print detailed feature and bitmap inspection.")
    ap.add_argument("--timeout-ms", type=int, default=30_000, help="PostgreSQL statement_timeout in ms.")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Output JSON.")
    add_pg_args(ap)
    args = ap.parse_args(argv)

    if args.execute and args.no_pg:
        ap.error("--execute cannot be combined with --no-pg.")

    mscn_ckpt = args.mscn_ckpt if args.models in ("both", "mscn") else None
    attn_ckpt = args.attn_ckpt if args.models in ("both", "attn") else None

    predictor = CardinalityPredictor(
        samples_dir=args.samples,
        mscn_ckpt=mscn_ckpt,
        attn_ckpt=attn_ckpt,
        device=args.device,
    )
    predictor.warmup()

    sqls = [args.sql] if args.sql else _read_sql_file(args.sql_file)
    pg_conn = None
    try:
        if not args.no_pg:
            cfg = pg_config_from_args(args)
            pg_conn = connect_pg(cfg, readonly=True, timeout_ms=args.timeout_ms)

        results: list[PredictionResult] = []
        for idx, sql in enumerate(sqls):
            try:
                res = predictor.predict_one(sql, pg_conn=pg_conn, execute=args.execute, inspect=args.inspect)
                results.append(res)
                if not args.as_json:
                    if idx > 0:
                        print()
                    print(format_result(res, index=idx if len(sqls) > 1 else None))
            except UnsupportedSQLError as exc:
                print(f"Unsupported SQL (query #{idx + 1}): {exc}", file=sys.stderr)
                sys.exit(2)

        if args.as_json:
            payload = {
                "device": str(predictor.device),
                "model_load_time_ms": round(predictor.load_time_ms, 3),
                "sample_fingerprint": predictor.sample_store.fingerprint,
                "results": [asdict(r) for r in results],
            }
            print(json.dumps(payload, indent=2))
    finally:
        if pg_conn is not None:
            pg_conn.close()


if __name__ == "__main__":
    main()
