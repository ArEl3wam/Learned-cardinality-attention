"""Shared experimental training, evaluation, JSONL persistence, and comparison runner."""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

from lca.config import ROOT, WORKLOADS, load_experiment
from lca.data import (
    Schema,
    _build_schema,
    _encode,
    _make_dataset,
    _norm_labels,
    _read_bitmaps,
    _read_csv,
)
from lca.db import (
    DEFAULT_DATASETS_DIR,
    DEFAULT_SAMPLES_DIR,
    IMDB_TABLES,
    PGConfig,
    connect_pg,
)
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed, unnormalize_cardinality
from lca.db.dataset import (
    SampleFingerprintMismatchError,
    load_checkpoint_model,
    schema_to_dict,
)
from lca.db.parser import ParsedQuery, parse_sql
from lca.db.predict import estimate_pg_cardinality
from lca.db.samples import SampleStore
from lca.evaluate import geo_mean, qerrors, stats
from lca.losses import compute_loss
from lca.models import build_model
from lca.research import (
    MANIFESTS_DIR,
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    RESEARCH_WORKLOADS_DIR,
    TRAIN_SPLIT_SIZE,
)
from lca.research.canonicalize import (
    canonicalize_parsed,
    load_train_val_signatures,
)
from lca.research.metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_PERMUTATIONS,
    compute_qerror,
    error_direction,
    paired_bootstrap_comparison,
    signed_log_error,
    summarize_per_query_records,
    timing_metrics,
)
from lca.research.workloads import compute_workload_fingerprint, load_workload_queries
from lca.run import epoch_lr


def git_metadata() -> dict[str, Any]:
    """Capture current Git branch and HEAD commit for experiment manifests."""
    def _cmd(*args: str) -> str | None:
        try:
            res = subprocess.run(
                ["git", *args],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            return res.stdout.strip()
        except Exception:
            return None

    return {
        "branch": _cmd("rev-parse", "--abbrev-ref", "HEAD"),
        "commit": _cmd("rev-parse", "HEAD"),
        "short_commit": _cmd("rev-parse", "--short", "HEAD"),
    }


def _iter_tensor_batches(
    tensors: tuple[torch.Tensor, ...],
    batch_size: int,
    *,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
):
    """Yield mini-batches by direct tensor slicing (exact match to DataLoader(TensorDataset))."""
    n = tensors[0].size(0)
    if shuffle:
        perm = torch.randperm(n, generator=generator, device=tensors[0].device if generator is None else "cpu")
        if perm.device != tensors[0].device:
            perm = perm.to(tensors[0].device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            yield tuple(t.index_select(0, idx) for t in tensors)
    else:
        for start in range(0, n, batch_size):
            end = start + batch_size
            yield tuple(t[start:end] for t in tensors)


@torch.no_grad()
def predict_tensors(
    model: nn.Module,
    input_tensors: tuple[torch.Tensor, ...],
    batch_size: int,
    dev: torch.device,
    *,
    dropout_on: bool = False,
) -> np.ndarray:
    """Batched forward pass over a tuple of input tensors."""
    model.train(dropout_on)
    n = input_tensors[0].size(0)
    on_dev = input_tensors[0].device == dev
    outs = []
    for start in range(0, n, batch_size):
        end = start + batch_size
        batch = tuple(t[start:end] if on_dev else t[start:end].to(dev) for t in input_tensors)
        outs.append(model(*batch).view(-1).cpu())
    return torch.cat(outs).numpy()


def train_model_fast(
    model: nn.Module,
    train_tensors: tuple[torch.Tensor, ...],
    val_tensors: tuple[torch.Tensor, ...],
    val_cards: np.ndarray,
    cfg: dict[str, Any],
    dev: torch.device,
    schema: Schema,
    *,
    seed: int = 1,
    loss_fn: Callable[[dict, torch.Tensor, torch.Tensor, float], torch.Tensor] = compute_loss,
    pred_to_qerrors: Callable[[np.ndarray, np.ndarray, Schema], np.ndarray] | None = None,
    preload_gpu: bool = True,
    verbose: bool = True,
) -> tuple[list[float], list[float], int, float]:
    """GPU-resident vectorized training loop mathematically equivalent to lca.run.train_model.

    `train_tensors` and `val_tensors` end with the target tensor `y` as their last element.
    """
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scale = schema.max_val - schema.min_val
    batch_size = int(cfg["batch"])
    shuffle = bool(cfg["shuffle"])
    gen = torch.Generator().manual_seed(seed)

    # Preload onto GPU when total tensor memory fits comfortably (< 3.5 GiB).
    total_bytes = sum(t.numel() * t.element_size() for t in train_tensors) + sum(
        t.numel() * t.element_size() for t in val_tensors
    )
    use_gpu_preload = preload_gpu and dev.type == "cuda" and total_bytes < int(3.5 * 1024**3)
    tr_t = tuple(t.to(dev) for t in train_tensors) if use_gpu_preload else train_tensors
    va_inputs = tuple(t.to(dev) for t in val_tensors[:-1]) if use_gpu_preload else val_tensors[:-1]

    losses: list[float] = []
    val_curve: list[float] = []
    best_score, best_epoch, best_state = float("inf"), cfg["epochs"] - 1, None
    t0 = time.time()

    n_train = tr_t[0].size(0)
    n_batches = (n_train + batch_size - 1) // batch_size

    for epoch in range(cfg["epochs"]):
        lr = epoch_lr(epoch, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        total = 0.0
        for batch in _iter_tensor_batches(tr_t, batch_size, shuffle=shuffle, generator=gen):
            if not use_gpu_preload:
                batch = tuple(x.to(dev) for x in batch)
            *inputs, y = batch
            opt.zero_grad(set_to_none=True)
            out = model(*inputs)
            loss = loss_fn(cfg, out, y, scale)
            loss.backward()
            if cfg["clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            total += float(loss.item())
        losses.append(round(total / max(1, n_batches), 5))

        if cfg["best_val"]:
            val_preds = predict_tensors(model, va_inputs, batch_size, dev)
            if pred_to_qerrors is not None:
                q_val = pred_to_qerrors(val_preds, val_cards, schema)
            else:
                q_val = qerrors(val_preds, val_cards, schema.min_val, schema.max_val)
            val_score = geo_mean(q_val)
            val_curve.append(round(val_score, 5))
            if val_score < best_score:
                best_score, best_epoch = val_score, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if verbose and (epoch % 20 == 0 or epoch == cfg["epochs"] - 1):
                print(
                    f"  Epoch {epoch:3d}  loss {losses[-1]:.4f}  val_gmean {val_score:.4f}  "
                    f"lr {lr:.2e}  ({time.time() - t0:.1f}s)",
                    flush=True,
                )
        elif verbose and (epoch % 20 == 0 or epoch == cfg["epochs"] - 1):
            print(f"  Epoch {epoch:3d}  loss {losses[-1]:.4f}  ({time.time() - t0:.1f}s)", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            print(f"  Restored best checkpoint from epoch {best_epoch} (val_gmean {best_score:.4f})", flush=True)

    return losses, val_curve, best_epoch, time.time() - t0


def train_and_save_experiment(
    experiment: str,
    *,
    seeds: Sequence[int] = (1, 2, 3),
    overrides: Sequence[str] = (),
    save_as: str | None = None,
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    models_dir: Path | None = None,
    force: bool = False,
    extra_config: dict[str, Any] | None = None,
) -> list[Path]:
    """Train a standard or extended experiment on regenerated seed42 bitmaps and save checkpoints."""
    store = SampleStore.load(samples_dir)
    ds_meta = json.loads((datasets_dir / "metadata.json").read_text(encoding="utf-8"))
    if ds_meta["sample_fingerprint"] != store.fingerprint:
        raise SampleFingerprintMismatchError(
            f"Regenerated dataset fingerprint ({ds_meta['sample_fingerprint']}) != sample store ({store.fingerprint})."
        )

    cfg = load_experiment(experiment, overrides)
    if extra_config:
        cfg.update(extra_config)
    cfg["save_ckpt"] = True

    exp_name = save_as or experiment
    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    out_dir = models_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = [int(s) for s in seeds if force or not (out_dir / f"seed{s}.pt").exists()]
    if not pending:
        print(f"Skipping {exp_name}: seeds {list(seeds)} already trained in {out_dir}.", flush=True)
        return [out_dir / f"seed{s}.pt" for s in seeds]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_prefix = ROOT / "data" / "train"
    tables, joins, predicates, labels = _read_csv(csv_prefix)
    schema = _build_schema(tables, joins, predicates, labels)
    samples = _read_bitmaps(datasets_dir / "train", tables, no_bitmaps=cfg["no_bitmaps"])

    s_enc, p_enc, j_enc = _encode(tables, samples, predicates, joins, schema)
    y_norm = _norm_labels(labels, schema)
    cards = np.asarray(labels, dtype=np.float64)

    n_train = int(cfg["queries"] * 0.9)
    tr = slice(0, n_train)
    val = slice(TRAIN_SPLIT_SIZE, None) if cfg["queries"] >= 10000 else slice(n_train, cfg["queries"])
    max_j = max(max(len(x) for x in j_enc[tr]), max(len(x) for x in j_enc[val]))
    max_p = max(max(len(x) for x in p_enc[tr]), max(len(x) for x in p_enc[val]))

    train_ds = _make_dataset(s_enc[tr], p_enc[tr], j_enc[tr], y_norm[tr], max_j, max_p)
    val_ds = _make_dataset(s_enc[val], p_enc[val], j_enc[val], y_norm[val], max_j, max_p)
    train_tensors = train_ds.tensors
    val_tensors = val_ds.tensors
    y_train, y_val = cards[tr], cards[val]

    saved: list[Path] = []
    for seed in pending:
        print(f"\n=== Training {exp_name} (base={experiment}) | seed {seed} | device={dev} ===", flush=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = build_model(schema.feats, cfg).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        losses, val_curve, best_epoch, train_sec = train_model_fast(
            model, train_tensors, val_tensors, y_val, cfg, dev, schema, seed=seed,
        )

        # Quick train/val summary
        val_pred = predict_tensors(model, val_tensors[:-1], cfg["batch"], dev)
        val_q = qerrors(val_pred, y_val, schema.min_val, schema.max_val)
        val_stats = stats(val_q)
        tr_pred = predict_tensors(model, train_tensors[:-1], cfg["batch"], dev)
        tr_stats = stats(qerrors(tr_pred, y_train, schema.min_val, schema.max_val))

        ckpt_path = out_dir / f"seed{seed}.pt"
        json_path = out_dir / f"seed{seed}.json"
        torch.save(
            {
                "format_version": 2,
                "experiment": exp_name,
                "base_experiment": experiment,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg,
                "feats": schema.feats,
                "params": n_params,
                "min_val": schema.min_val,
                "max_val": schema.max_val,
                "schema": schema_to_dict(schema),
                "sample_fingerprint": store.fingerprint,
                "sample_seed": store.seed,
                "n_samples": store.n_samples,
                "seed": seed,
                "best_epoch": best_epoch,
                "train_seconds": round(train_sec, 2),
                "git": git_metadata(),
            },
            ckpt_path,
        )
        meta = {
            "experiment": exp_name,
            "base_experiment": experiment,
            "seed": seed,
            "sample_seed": store.seed,
            "sample_fingerprint": store.fingerprint,
            "params": n_params,
            "train_seconds": round(train_sec, 2),
            "device": str(dev),
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "best_epoch": best_epoch,
            "config": cfg,
            "train_overall": tr_stats,
            "validation_overall": val_stats,
            "loss": losses,
            "val_geo_qerror": val_curve,
            "git": git_metadata(),
        }
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"  Done {exp_name} seed={seed} ({n_params:,} params, {train_sec:.1f}s) | "
            f"val med={val_stats['median']:.2f} p95={val_stats['p95']:.2f} gmean={geo_mean(val_q):.3f}",
            flush=True,
        )
        saved.append(ckpt_path)

    return [out_dir / f"seed{s}.pt" for s in seeds]


@dataclass
class EstimatorSpec:
    """Unified wrapper for any cardinality estimator (neural, PostgreSQL, statistical, hybrid)."""

    name: str
    predict_single: Callable[[ParsedQuery, np.ndarray, dict[str, Any]], tuple[float, dict[str, float]]]
    train_seed: int | None = None
    params: int | None = None
    metadata: dict[str, Any] | None = None


def make_neural_estimator(
    name: str,
    ckpt_path: Path,
    sample_store: SampleStore,
    device: torch.device,
) -> EstimatorSpec:
    """Create an EstimatorSpec from a fingerprint-verified PyTorch checkpoint."""
    model, schema, meta = load_checkpoint_model(ckpt_path, sample_store, device)
    n_params = sum(p.numel() for p in model.parameters())

    # Warmup
    pq_w = parse_sql("SELECT COUNT(*) FROM title t WHERE t.production_year > 2005")
    bm_w = generate_bitmaps_for_parsed(pq_w, sample_store)
    t_w = tuple(t.to(device) for t in encode_parsed_queries([pq_w], [bm_w], schema))
    with torch.no_grad():
        for _ in range(3):
            _ = model(*t_w)
    if device.type == "cuda":
        torch.cuda.synchronize()

    def _predict_one(parsed: ParsedQuery, bitmaps: np.ndarray, _ctx: dict[str, Any]) -> tuple[float, dict[str, float]]:
        t0 = time.perf_counter()
        tensors_cpu = encode_parsed_queries([parsed], [bitmaps], schema)
        tensors_dev = tuple(t.to(device) for t in tensors_cpu)
        encode_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        with torch.no_grad():
            out = model(*tensors_dev).view(-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            pred_norm = float(out[0].cpu().item())
        infer_ms = (time.perf_counter() - t1) * 1000.0
        est = float(unnormalize_cardinality(pred_norm, schema.min_val, schema.max_val))
        return est, {f"{name}_encode": round(encode_ms, 4), f"{name}_infer": round(infer_ms, 4)}

    return EstimatorSpec(
        name=name,
        predict_single=_predict_one,
        train_seed=meta.get("seed"),
        params=n_params,
        metadata={
            "ckpt_path": str(ckpt_path),
            "config": meta.get("config"),
            "best_epoch": meta.get("best_epoch"),
            "train_seconds": meta.get("train_seconds"),
        },
    )


PG_CACHE_FORMAT_VERSION: int = 2
PG_CACHE_PLANNER_SETTINGS: tuple[str, ...] = (
    "default_statistics_target",
    "random_page_cost",
    "seq_page_cost",
    "effective_cache_size",
    "work_mem",
    "max_parallel_workers_per_gather",
    "enable_hashjoin",
    "enable_mergejoin",
    "enable_nestloop",
)


def compute_pg_metadata_digest(db_metadata: dict[str, Any]) -> str:
    """Deterministic SHA-256 digest over PostgreSQL version, planner settings, and table stats."""
    payload = json.dumps(db_metadata, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def collect_pg_cache_metadata(pg_conn) -> dict[str, Any]:
    """Query live PostgreSQL version, planner settings, and IMDb catalog statistics for cache validation."""
    planner_settings: dict[str, str] = {}
    table_stats: dict[str, dict[str, Any]] = {}
    with pg_conn.cursor() as cur:
        cur.execute("SHOW server_version;")
        server_version = str(cur.fetchone()[0])

        for setting in PG_CACHE_PLANNER_SETTINGS:
            cur.execute(f"SHOW {setting};")
            planner_settings[setting] = str(cur.fetchone()[0])

        cur.execute(
            """
            SELECT c.relname,
                   c.reltuples::bigint,
                   c.relpages::bigint,
                   COALESCE(s.n_live_tup, 0)::bigint,
                   COALESCE(s.n_mod_since_analyze, 0)::bigint,
                   s.last_analyze::text,
                   s.last_autoanalyze::text
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            LEFT JOIN pg_stat_user_tables s ON s.relid = c.oid
            WHERE n.nspname = 'public' AND c.relname = ANY(%s)
            ORDER BY c.relname;
            """,
            (list(IMDB_TABLES),),
        )
        for relname, reltuples, relpages, n_live, n_mod, last_a, last_aa in cur.fetchall():
            table_stats[str(relname)] = {
                "reltuples": int(reltuples),
                "relpages": int(relpages),
                "n_live_tup": int(n_live),
                "n_mod_since_analyze": int(n_mod),
                "last_analyze": last_a,
                "last_autoanalyze": last_aa,
            }

    return {
        "server_version": server_version,
        "planner_settings": planner_settings,
        "table_stats": table_stats,
    }


def make_postgres_estimator(
    pg_conn,
    *,
    name: str = "postgres",
    cache_path: Path | None = None,
    workload_name: str | None = None,
    workload_fingerprint: str | None = None,
    db_metadata: dict[str, Any] | None = None,
) -> EstimatorSpec:
    """Create an EstimatorSpec querying PostgreSQL EXPLAIN with validated v2 cache invalidation.

    Cache entries are validated against:
      1. Cache format version (`cache_format_version == 2`).
      2. Live PostgreSQL metadata digest (server version, planner settings, and table statistics).
      3. Workload fingerprint (when provided).
      4. Per-query `canonical_sql`, `canonical_hash`, and `explain_sql`.
    Any mismatch automatically invalidates the stale cache or entry and queries live PostgreSQL.
    """
    live_meta = db_metadata if db_metadata is not None else (collect_pg_cache_metadata(pg_conn) if pg_conn is not None else {})
    live_digest = compute_pg_metadata_digest(live_meta)

    entries: dict[str, dict[str, Any]] = {}
    cache_stats: dict[str, Any] = {
        "format_version": PG_CACHE_FORMAT_VERSION,
        "workload_name": workload_name,
        "workload_fingerprint": workload_fingerprint,
        "db_metadata_digest": live_digest,
        "invalidated": False,
        "invalidated_reason": None,
        "hits": 0,
        "misses": 0,
        "entry_mismatches": 0,
    }

    if cache_path is not None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("cache_format_version") != PG_CACHE_FORMAT_VERSION:
            cache_stats["invalidated"] = True
            cache_stats["invalidated_reason"] = "legacy_or_unknown_cache_format"
        elif workload_fingerprint is not None and raw.get("workload_fingerprint") != workload_fingerprint:
            cache_stats["invalidated"] = True
            cache_stats["invalidated_reason"] = "workload_fingerprint_mismatch"
        elif raw.get("db_metadata_digest") != live_digest:
            cache_stats["invalidated"] = True
            cache_stats["invalidated_reason"] = "db_metadata_digest_mismatch"
        else:
            raw_entries = raw.get("entries")
            if isinstance(raw_entries, dict):
                entries = dict(raw_entries)
            else:
                cache_stats["invalidated"] = True
                cache_stats["invalidated_reason"] = "malformed_entries"

    def _predict_one(parsed: ParsedQuery, _bitmaps: np.ndarray, ctx: dict[str, Any]) -> tuple[float, dict[str, float]]:
        cq = ctx.get("canonical_query") or canonicalize_parsed(parsed)
        qid = ctx.get("query_id") or cq.query_hash
        key = str(qid)

        if cache_path is not None and key in entries:
            entry = entries[key]
            sql_match = (
                entry.get("canonical_sql") == cq.canonical_sql
                and entry.get("canonical_hash") == cq.query_hash
                and entry.get("explain_sql") == parsed.explain_sql
            )
            if sql_match:
                cache_stats["hits"] += 1
                timings: dict[str, float] = {}
                if entry.get("pg_explain_wall") is not None:
                    timings["pg_explain_wall"] = float(entry["pg_explain_wall"])
                if entry.get("pg_planning_reported") is not None:
                    timings["pg_planning_reported"] = float(entry["pg_planning_reported"])
                return float(entry["estimate"]), timings
            cache_stats["entry_mismatches"] += 1

        cache_stats["misses"] += 1
        est, wall_ms, plan_ms = estimate_pg_cardinality(pg_conn, parsed)
        timings = {"pg_explain_wall": round(wall_ms, 4)}
        if plan_ms is not None:
            timings["pg_planning_reported"] = round(plan_ms, 4)
        if cache_path is not None:
            entries[key] = {
                "query_id": key,
                "canonical_sql": cq.canonical_sql,
                "canonical_hash": cq.query_hash,
                "explain_sql": parsed.explain_sql,
                "estimate": float(est),
                "pg_explain_wall": timings["pg_explain_wall"],
                "pg_planning_reported": timings.get("pg_planning_reported"),
            }
        return est, timings

    def _flush_cache() -> None:
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "cache_format_version": PG_CACHE_FORMAT_VERSION,
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "workload_name": workload_name,
                "workload_fingerprint": workload_fingerprint,
                "db_metadata_digest": live_digest,
                "db_metadata": live_meta,
                "entries": entries,
            }
            cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    spec = EstimatorSpec(
        name=name,
        predict_single=_predict_one,
        train_seed=None,
        params=0,
        metadata={
            "flush_cache": _flush_cache,
            "cache_stats": cache_stats,
            "db_metadata": live_meta,
            "db_metadata_digest": live_digest,
        },
    )
    return spec


def evaluate_workload_suite(
    workload_name: str,
    estimators: Sequence[EstimatorSpec],
    sample_store: SampleStore,
    *,
    jsonl_path: Path | None = None,
    workloads_dir: Path = RESEARCH_WORKLOADS_DIR,
    manifest_path: Path = MANIFESTS_DIR / "workloads_manifest.json",
    train_sigs: dict[tuple, list[int]] | None = None,
    val_sigs: dict[tuple, list[int]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a list of EstimatorSpecs on one workload, persist per-query JSONL, and return original + leakage-filtered reports."""
    if train_sigs is None or val_sigs is None:
        train_sigs, val_sigs = load_train_val_signatures()

    queries = load_workload_queries(
        workload_name, workloads_dir=workloads_dir, manifest_path=manifest_path
    )
    est_names = [e.name for e in estimators]
    seed_map = {e.name: e.train_seed for e in estimators}

    records: list[dict[str, Any]] = []
    timing_lists: dict[str, list[float]] = {"parse": [], "bitmaps": []}

    t_start = time.time()
    for q in queries:
        sql = q["raw_sql"]
        actual = int(q["actual"])

        t0 = time.perf_counter()
        parsed = parse_sql(sql)
        parse_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        bitmaps = generate_bitmaps_for_parsed(parsed, sample_store)
        bitmap_ms = (time.perf_counter() - t1) * 1000.0

        cq = canonicalize_parsed(parsed)
        in_tr = cq.signature in train_sigs
        in_va = cq.signature in val_sigs

        matching_samples = {tbl: int(bitmaps[i].sum()) for i, tbl in enumerate(parsed.tables)}
        empty_tables = [tbl for tbl, cnt in matching_samples.items() if cnt == 0]
        any_empty = len(empty_tables) > 0

        preds: dict[str, float] = {}
        qerrs: dict[str, float | None] = {}
        shifted_qerrs: dict[str, float] = {}
        sles: dict[str, float] = {}
        dirs: dict[str, str] = {}
        rec_timings: dict[str, float] = {
            "parse": round(parse_ms, 4),
            "bitmaps": round(bitmap_ms, 4),
        }
        timing_lists["parse"].append(parse_ms)
        timing_lists["bitmaps"].append(bitmap_ms)

        ctx = {
            "query_id": q["query_id"],
            "workload": workload_name,
            "canonical_query": cq,
            "matching_samples": matching_samples,
            "any_empty_bitmap": any_empty,
            "predictions_so_far": preds,
        }

        for est in estimators:
            pred_val, est_t = est.predict_single(parsed, bitmaps, ctx)
            pred_val = max(float(pred_val), 1.0)
            preds[est.name] = round(pred_val, 4)
            qe, sqe = compute_qerror(pred_val, actual)
            qerrs[est.name] = round(float(qe), 4) if qe is not None else None
            shifted_qerrs[est.name] = round(float(sqe), 4)
            sles[est.name] = round(signed_log_error(pred_val, actual), 6)
            dirs[est.name] = error_direction(pred_val, actual)
            for tk, tv in est_t.items():
                rec_timings[tk] = tv
                timing_lists.setdefault(tk, []).append(float(tv))

        rec = {
            "query_id": q["query_id"],
            "raw_sql": sql,
            "canonical_query": cq.canonical_sql,
            "canonical_hash": cq.query_hash,
            "workload": workload_name,
            "train_seed": seed_map,
            "sample_seed": sample_store.seed,
            "actual": actual,
            "predictions": preds,
            "qerrors": qerrs,
            "shifted_qerrors": shifted_qerrs,
            "signed_log_errors": sles,
            "error_directions": dirs,
            "num_joins": parsed.num_joins,
            "num_tables": len(parsed.tables),
            "num_predicates": parsed.num_predicates,
            "matching_samples": matching_samples,
            "empty_bitmap_tables": empty_tables,
            "any_empty_bitmap": any_empty,
            "timings_ms": rec_timings,
            "ground_truth_method": q.get("ground_truth_method", "benchmark_csv"),
            "timed_out": bool(q.get("direct_timed_out", False)),
            "in_train_90k": in_tr,
            "in_val_10k": in_va,
            "in_train_or_val": in_tr or in_va,
        }
        records.append(rec)

    # Flush PG caches if present
    for est in estimators:
        if est.metadata and callable(est.metadata.get("flush_cache")):
            est.metadata["flush_cache"]()

    if jsonl_path is not None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    filtered_records = [r for r in records if not r["in_train_or_val"]]
    leaked_records = [r for r in records if r["in_train_or_val"]]

    report = {
        "workload": workload_name,
        "eval_wall_seconds": round(time.time() - t_start, 2),
        "total_queries": len(records),
        "overlap_train_90k": sum(1 for r in records if r["in_train_90k"]),
        "overlap_val_10k": sum(1 for r in records if r["in_val_10k"]),
        "overlap_train_or_val": len(leaked_records),
        "leakage_free_queries": len(filtered_records),
        "original": summarize_per_query_records(records, est_names),
        "leakage_filtered": summarize_per_query_records(filtered_records, est_names),
        "leaked_only": summarize_per_query_records(leaked_records, est_names) if leaked_records else None,
        "timings": {k: timing_metrics(v) for k, v in timing_lists.items()},
    }
    return report, records


def read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return records


def paired_compare_from_records(
    records: Sequence[dict[str, Any]],
    model_est: str,
    baseline_est: str,
    *,
    leakage_filtered: bool = False,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired bootstrap + permutation comparison between two estimators on shared per-query records."""
    subset = [
        r for r in records
        if int(r["actual"]) >= 1
        and (not leakage_filtered or not r.get("in_train_or_val", False))
        and r["qerrors"].get(model_est) is not None
        and r["qerrors"].get(baseline_est) is not None
    ]
    q_m = [float(r["qerrors"][model_est]) for r in subset]
    q_b = [float(r["qerrors"][baseline_est]) for r in subset]
    return paired_bootstrap_comparison(
        q_m, q_b, n_bootstrap=n_bootstrap, n_permutations=n_permutations, seed=seed
    )


def write_experiment_manifest(
    out_path: Path,
    *,
    branch_id: str,
    description: str,
    sample_store: SampleStore,
    estimators: Sequence[EstimatorSpec],
    workloads: Sequence[str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a reproducible experiment manifest with Git, sample, and frozen workload fingerprints."""
    wl_manifest_path = MANIFESTS_DIR / "workloads_manifest.json"
    wl_fps = {}
    if wl_manifest_path.exists():
        wm = json.loads(wl_manifest_path.read_text(encoding="utf-8"))
        wl_fps = {k: v["fingerprint"] for k, v in wm.get("workloads", {}).items()}

    payload = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "branch_id": branch_id,
        "description": description,
        "git": git_metadata(),
        "sample_seed": sample_store.seed,
        "sample_fingerprint": sample_store.fingerprint,
        "frozen_workload_fingerprints": wl_fps,
        "workloads_evaluated": list(workloads),
        "estimators": [
            {
                "name": e.name,
                "train_seed": e.train_seed,
                "params": e.params,
                "metadata": {k: v for k, v in (e.metadata or {}).items() if not callable(v)},
            }
            for e in estimators
        ],
    }
    if extra:
        payload["extra"] = extra
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
