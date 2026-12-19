"""Branch 06: Relational self-attention bias and hard connectivity masking training, evaluation, and visualization."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lca.config import ROOT, load_experiment
from lca.data import Schema, _build_schema, _encode, _pad, _read_bitmaps, _read_csv
from lca.db import DEFAULT_DATASETS_DIR, DEFAULT_SAMPLES_DIR, PGConfig, add_pg_args, connect_pg, pg_config_from_args
from lca.db.bitmaps import encode_parsed_queries, generate_bitmaps_for_parsed, unnormalize_cardinality
from lca.db.dataset import SampleFingerprintMismatchError, load_checkpoint_model, schema_from_dict, schema_to_dict
from lca.db.parser import parse_sql
from lca.db.samples import SampleStore
from lca.evaluate import geo_mean, qerrors, stats
from lca.research import (
    RESEARCH_MODELS_DIR,
    RESEARCH_RESULTS_DIR,
    RESEARCH_RUNS_DIR,
    TRAIN_SPLIT_SIZE,
)
from lca.research.canonicalize import canonicalize_parsed, load_train_val_signatures
from lca.research.metrics import (
    aggregate_seed_dicts,
    compute_qerror,
    error_direction,
    paired_bootstrap_comparison,
    signed_log_error,
    summarize_per_query_records,
)
from lca.research.relational_attention import (
    NUM_RELATIONS,
    RELATION_NAMES,
    RelationalAttentionMSCN,
    build_relation_batch,
)
from lca.research.runner import (
    git_metadata,
    make_postgres_estimator,
    predict_tensors,
    train_model_fast,
)
from lca.research.workloads import load_workload_queries, verify_frozen_workloads

BRANCH_ID = "06-relational-attention"

EVAL_WORKLOADS: tuple[str, ...] = (
    "synthetic",
    "scale",
    "job-light",
    "independent_dev",
    "independent_dev_zero",
)


def load_relational_checkpoint(
    ckpt_path: Path,
    sample_store: SampleStore,
    device: torch.device,
) -> tuple[RelationalAttentionMSCN, Schema, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("sample_fingerprint") != sample_store.fingerprint:
        raise SampleFingerprintMismatchError(f"Fingerprint mismatch for {ckpt_path}.")
    schema = schema_from_dict(ckpt["schema"])
    model = RelationalAttentionMSCN(*schema.feats, **ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, schema, meta


def train_relational_experiment(
    exp_name: str,
    rel_mode: str,
    *,
    seeds: Sequence[int] = (1, 2, 3),
    overrides: Sequence[str] = (),
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    models_dir: Path | None = None,
    force: bool = False,
    precomputed: tuple | None = None,
) -> list[Path]:
    store = SampleStore.load(samples_dir)
    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    out_dir = models_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = [int(s) for s in seeds if force or not (out_dir / f"seed{s}.pt").exists()]
    if not pending:
        print(f"Skipping {exp_name}: seeds {list(seeds)} already trained in {out_dir}.", flush=True)
        return [out_dir / f"seed{s}.pt" for s in seeds]

    cfg = load_experiment("attn-stable", overrides)
    cfg["rel_mode"] = rel_mode
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if precomputed is not None:
        schema, train_tensors, val_tensors, y_val = precomputed
    else:
        tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
        schema = _build_schema(tables, joins, predicates, labels)
        bitmaps = _read_bitmaps(datasets_dir / "train", tables, no_bitmaps=cfg["no_bitmaps"])
        s_enc, p_enc, j_enc = _encode(tables, bitmaps, predicates, joins, schema)
        cards = np.asarray(labels, dtype=np.float64)
        y_norm = np.clip((np.log(cards) - schema.min_val) / (schema.max_val - schema.min_val), 0.0, 1.0).astype(np.float32)

        n_train = int(cfg["queries"] * 0.9)
        tr = slice(0, n_train)
        val = slice(TRAIN_SPLIT_SIZE, None) if cfg["queries"] >= 10000 else slice(n_train, cfg["queries"])
        max_j = max(max(len(x) for x in j_enc[tr]), max(len(x) for x in j_enc[val]))
        max_p = max(max(len(x) for x in p_enc[tr]), max(len(x) for x in p_enc[val]))
        max_t = max_j + 1

        tr_s, tr_sm = _pad(s_enc[tr], max_t)
        tr_p, tr_pm = _pad(p_enc[tr], max_p)
        tr_j, tr_jm = _pad(j_enc[tr], max_j)
        tr_rel = build_relation_batch(tables[tr], predicates[tr], joins[tr], max_t, max_p, max_j)

        va_s, va_sm = _pad(s_enc[val], max_t)
        va_p, va_pm = _pad(p_enc[val], max_p)
        va_j, va_jm = _pad(j_enc[val], max_j)
        va_rel = build_relation_batch(tables[val], predicates[val], joins[val], max_t, max_p, max_j)

        train_tensors = (tr_s, tr_p, tr_j, tr_sm, tr_pm, tr_jm, tr_rel, torch.from_numpy(y_norm[tr]))
        val_tensors = (va_s, va_p, va_j, va_sm, va_pm, va_jm, va_rel, torch.from_numpy(y_norm[val]))
        y_val = cards[val]

    for seed in pending:
        print(f"\n=== Training {exp_name} (rel_mode={rel_mode}) | seed {seed} | device={dev} ===", flush=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = RelationalAttentionMSCN(*schema.feats, **cfg).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        losses, val_curve, best_epoch, train_sec = train_model_fast(
            model, train_tensors, val_tensors, y_val, cfg, dev, schema, seed=seed,
        )
        val_pred = predict_tensors(model, val_tensors[:-1], cfg["batch"], dev)
        val_q = qerrors(val_pred, y_val, schema.min_val, schema.max_val)
        val_stats = stats(val_q)

        ckpt_path = out_dir / f"seed{seed}.pt"
        json_path = out_dir / f"seed{seed}.json"
        torch.save(
            {
                "format_version": 2,
                "model_family": "relational_attn",
                "experiment": exp_name,
                "rel_mode": rel_mode,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg,
                "feats": schema.feats,
                "params": n_params,
                "min_val": schema.min_val,
                "max_val": schema.max_val,
                "schema": schema_to_dict(schema),
                "sample_fingerprint": store.fingerprint,
                "sample_seed": store.seed,
                "seed": seed,
                "best_epoch": best_epoch,
                "train_seconds": round(train_sec, 2),
                "learned_biases": [b.tolist() for b in model.get_learned_biases()],
                "git": git_metadata(),
            },
            ckpt_path,
        )
        meta = {
            "experiment": exp_name,
            "rel_mode": rel_mode,
            "seed": seed,
            "params": n_params,
            "train_seconds": round(train_sec, 2),
            "best_epoch": best_epoch,
            "validation_overall": val_stats,
            "val_geo_qerror": val_curve,
            "loss": losses,
            "learned_biases": [b.tolist() for b in model.get_learned_biases()],
            "git": git_metadata(),
        }
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"  Done {exp_name} seed={seed} ({n_params:,} params, {train_sec:.1f}s) | "
            f"val med={val_stats['median']:.2f} p95={val_stats['p95']:.2f} gmean={geo_mean(val_q):.3f}",
            flush=True,
        )

    return [out_dir / f"seed{s}.pt" for s in seeds]


def _plot_attention_visualizations(
    models_root: Path,
    store: SampleStore,
    out_dir: Path,
) -> list[Path]:
    """Generate learned relational bias heatmap + attention weight comparison on JOB-light #59 and scale #171."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 10, "axes.titleweight": "bold",
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    cpu = torch.device("cpu")

    m_base, sc, _ = load_checkpoint_model(models_root / "attn-stable" / "seed1.pt", store, cpu)
    m_bias, _, _ = load_relational_checkpoint(models_root / "attn-relbias" / "seed1.pt", store, cpu)
    m_mask, _, _ = load_relational_checkpoint(models_root / "attn-relmask" / "seed1.pt", store, cpu)

    # 1. Learned Relational Bias Matrix [heads x 11 relations]
    biases = m_bias.get_learned_biases()[0]  # [4, 11]
    fig, ax = plt.subplots(figsize=(10.5, 3.3))
    vmax = max(abs(biases.min()), abs(biases.max()), 0.5)
    im = ax.imshow(biases, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks(range(biases.shape[0]), [f"Head {h}" for h in range(biases.shape[0])])
    ax.set_xticks(range(NUM_RELATIONS), RELATION_NAMES, rotation=32, ha="right")
    for r in range(biases.shape[0]):
        for c in range(NUM_RELATIONS):
            ax.text(c, r, f"{biases[r, c]:+.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(biases[r, c]) > 0.55 * vmax else "black")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Learned logit bias B[h, rel]")
    ax.set_title("Learned Per-Head Relational Attention Biases (attn-relbias, seed 1)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig_06_learned_relational_biases.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)

    # 2. Attention Heatmaps on JOB-light #59 (4-join failure case) and scale #171 (4-join)
    jl_qs = load_workload_queries("job-light")
    sc_qs = load_workload_queries("scale")
    rep_queries = [
        ("job_light_q59", jl_qs[58]["raw_sql"], jl_qs[58]["actual"], "JOB-light #59 (4 joins, actual=191,935)"),
        ("scale_q171", sc_qs[171]["raw_sql"], sc_qs[171]["actual"], f"scale #171 (4 joins, actual={sc_qs[171]['actual']:,})"),
    ]

    for stem, sql, actual, title_prefix in rep_queries:
        pq = parse_sql(sql)
        bm = generate_bitmaps_for_parsed(pq, store)
        t6 = encode_parsed_queries([pq], [bm], sc)
        rel = build_relation_batch([pq.tables], [pq.predicates], [pq.joins_for_encoding()], len(pq.tables), max(1, len(pq.predicates)), max(1, len(pq.joins)))
        tok_labels = (
            [f"T:{t.split()[1]}" for t in pq.tables]
            + [f"P:{p.column}{p.op}{p.raw_value}" for p in pq.predicates]
            + [f"J:{j}" for j in pq.joins_for_encoding()]
        )

        w_base = m_base.extract_attention(*t6)[0][0].mean(0).numpy()  # head-averaged [L, L]
        w_bias = m_bias.extract_attention(*t6, rel)[0][0].mean(0).numpy()
        w_mask = m_mask.extract_attention(*t6, rel)[0][0].mean(0).numpy()

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
        for ax, mat, sub_t in zip(
            axes,
            (w_base, w_bias, w_mask),
            ("Unrestricted AttentionMSCN", "Relational Bias (attn-relbias)", "Hard Connectivity Mask (attn-relmask)"),
        ):
            im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=max(0.5, float(mat.max())))
            ax.set_xticks(range(len(tok_labels)), tok_labels, rotation=55, ha="right", fontsize=7)
            ax.set_yticks(range(len(tok_labels)), tok_labels, fontsize=7)
            ax.set_title(sub_t)
        fig.suptitle(f"Head-Averaged Self-Attention Maps — {title_prefix}", fontsize=11, fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = out_dir / f"fig_06_attn_{stem}.{ext}"
            fig.savefig(p)
            saved.append(p)
        plt.close(fig)

    return saved


def _benchmark_cpu_latency(models_root: Path, store: SampleStore) -> dict[str, Any]:
    """Measure warm single-query CPU inference latency for unrestricted vs relational attention."""
    cpu = torch.device("cpu")
    m_base, sc, _ = load_checkpoint_model(models_root / "attn-stable" / "seed1.pt", store, cpu)
    m_bias, _, _ = load_relational_checkpoint(models_root / "attn-relbias" / "seed1.pt", store, cpu)
    m_mask, _, _ = load_relational_checkpoint(models_root / "attn-relmask" / "seed1.pt", store, cpu)

    dev_qs = load_workload_queries("independent_dev")
    parsed = [parse_sql(q["raw_sql"]) for q in dev_qs]
    bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]

    # Warmup
    t0_w = encode_parsed_queries([parsed[0]], [bms[0]], sc)
    r0_w = build_relation_batch([parsed[0].tables], [parsed[0].predicates], [parsed[0].joins_for_encoding()], len(parsed[0].tables), max(1, len(parsed[0].predicates)), max(1, len(parsed[0].joins)))
    with torch.no_grad():
        for _ in range(5):
            _ = m_base(*t0_w)
            _ = m_bias(*t0_w, r0_w)
            _ = m_mask(*t0_w, r0_w)

    lat: dict[str, list[float]] = {"attn-stable_nn": [], "rel_matrix_build": [], "attn-relbias_nn": [], "attn-relmask_nn": []}
    with torch.no_grad():
        for pq, bm in zip(parsed, bms):
            t6 = encode_parsed_queries([pq], [bm], sc)
            ts0 = time.perf_counter()
            _ = m_base(*t6)
            lat["attn-stable_nn"].append((time.perf_counter() - ts0) * 1000.0)

            tr0 = time.perf_counter()
            rel = build_relation_batch([pq.tables], [pq.predicates], [pq.joins_for_encoding()], len(pq.tables), max(1, len(pq.predicates)), max(1, len(pq.joins)))
            lat["rel_matrix_build"].append((time.perf_counter() - tr0) * 1000.0)

            tb0 = time.perf_counter()
            _ = m_bias(*t6, rel)
            lat["attn-relbias_nn"].append((time.perf_counter() - tb0) * 1000.0)

            tm0 = time.perf_counter()
            _ = m_mask(*t6, rel)
            lat["attn-relmask_nn"].append((time.perf_counter() - tm0) * 1000.0)

    return {
        k: {
            "median_ms": round(float(np.percentile(v, 50)), 4),
            "mean_ms": round(float(np.mean(v)), 4),
            "p95_ms": round(float(np.percentile(v, 95)), 4),
        }
        for k, v in lat.items()
    }


def run_branch06(cfg: PGConfig, *, seeds: list[int] = [1, 2, 3], smoke: bool = False, force_train: bool = False) -> dict[str, Any]:
    verify_frozen_workloads()
    store = SampleStore.load(DEFAULT_SAMPLES_DIR)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if smoke:
        print("=== Branch 06 Smoke Test (3k queries, 2 epochs) ===", flush=True)
        for nm, rm in (("_smoke_relbias", "bias"), ("_smoke_relmask", "hard_mask")):
            train_relational_experiment(nm, rm, seeds=[1], overrides=["queries=3000", "epochs=2"], force=True)
        print("Branch 06 smoke test passed!", flush=True)
        return {"smoke": True}

    # Precompute training & validation tensors (including relation matrices) once!
    tables, joins, predicates, labels = _read_csv(ROOT / "data" / "train")
    schema = _build_schema(tables, joins, predicates, labels)
    bitmaps = _read_bitmaps(DEFAULT_DATASETS_DIR / "train", tables, no_bitmaps=False)
    s_enc, p_enc, j_enc = _encode(tables, bitmaps, predicates, joins, schema)
    cards = np.asarray(labels, dtype=np.float64)
    y_norm = np.clip((np.log(cards) - schema.min_val) / (schema.max_val - schema.min_val), 0.0, 1.0).astype(np.float32)

    tr, val = slice(0, TRAIN_SPLIT_SIZE), slice(TRAIN_SPLIT_SIZE, None)
    max_j = max(max(len(x) for x in j_enc[tr]), max(len(x) for x in j_enc[val]))
    max_p = max(max(len(x) for x in p_enc[tr]), max(len(x) for x in p_enc[val]))
    max_t = max_j + 1
    tr_s, tr_sm = _pad(s_enc[tr], max_t)
    tr_p, tr_pm = _pad(p_enc[tr], max_p)
    tr_j, tr_jm = _pad(j_enc[tr], max_j)
    tr_rel = build_relation_batch(tables[tr], predicates[tr], joins[tr], max_t, max_p, max_j)

    va_s, va_sm = _pad(s_enc[val], max_t)
    va_p, va_pm = _pad(p_enc[val], max_p)
    va_j, va_jm = _pad(j_enc[val], max_j)
    va_rel = build_relation_batch(tables[val], predicates[val], joins[val], max_t, max_p, max_j)

    precomp = (
        schema,
        (tr_s, tr_p, tr_j, tr_sm, tr_pm, tr_jm, tr_rel, torch.from_numpy(y_norm[tr])),
        (va_s, va_p, va_j, va_sm, va_pm, va_jm, va_rel, torch.from_numpy(y_norm[val])),
        cards[val],
    )

    models_root = RESEARCH_MODELS_DIR / f"seed{store.seed}"
    train_relational_experiment("attn-relbias", "bias", seeds=seeds, models_dir=models_root, force=force_train, precomputed=precomp)
    train_relational_experiment("attn-relmask", "hard_mask", seeds=seeds, models_dir=models_root, force=force_train, precomputed=precomp)

    # Full 3-seed evaluation
    estimators = ("postgres", "mscn-matched", "attn-stable", "attn-relbias", "attn-relmask")
    train_sigs, val_sigs = load_train_val_signatures()
    pg_cache_dir = RESEARCH_RUNS_DIR / "pg_cache"
    run_dir = RESEARCH_RUNS_DIR / BRANCH_ID
    res_dir = RESEARCH_RESULTS_DIR / BRANCH_ID
    res_dir.mkdir(parents=True, exist_ok=True)

    per_seed_reports: dict[int, dict[str, Any]] = {s: {} for s in seeds}
    per_seed_records: dict[int, dict[str, list[dict[str, Any]]]] = {s: {} for s in seeds}
    model_meta: dict[str, dict[str, Any]] = {"postgres": {"params": 0}}

    with connect_pg(cfg, readonly=True, timeout_ms=30_000) as conn:
        for w in EVAL_WORKLOADS:
            queries = load_workload_queries(w)
            parsed = [parse_sql(q["raw_sql"]) for q in queries]
            canons = [canonicalize_parsed(pq) for pq in parsed]
            bms = [generate_bitmaps_for_parsed(pq, store) for pq in parsed]

            pg_est = make_postgres_estimator(conn, name="postgres", cache_path=pg_cache_dir / f"{w}.json")
            pg_preds = np.array(
                [max(float(pg_est.predict_single(pq, bm, {"query_id": q["query_id"]})[0]), 1.0)
                 for q, pq, bm in zip(queries, parsed, bms)],
                dtype=np.float64,
            )
            if pg_est.metadata and callable(pg_est.metadata.get("flush_cache")):
                pg_est.metadata["flush_cache"]()

            base_t = encode_parsed_queries(parsed, bms, schema)
            rel_t = build_relation_batch(
                [pq.tables for pq in parsed],
                [pq.predicates for pq in parsed],
                [pq.joins_for_encoding() for pq in parsed],
                base_t[0].shape[1],
                base_t[1].shape[1],
                base_t[2].shape[1],
            )
            rel_inputs = (*base_t, rel_t)

            for s in seeds:
                preds_map = {"postgres": pg_preds}
                for en in ("mscn-matched", "attn-stable"):
                    m, sc, meta = load_checkpoint_model(models_root / en / f"seed{s}.pt", store, dev)
                    preds_map[en] = unnormalize_cardinality(predict_tensors(m, base_t, 512, dev), sc.min_val, sc.max_val)
                    model_meta.setdefault(en, {"params": sum(p.numel() for p in m.parameters()), "train_seconds_by_seed": {}})
                    model_meta[en]["train_seconds_by_seed"][str(s)] = meta.get("train_seconds")

                for en in ("attn-relbias", "attn-relmask"):
                    m, sc, meta = load_relational_checkpoint(models_root / en / f"seed{s}.pt", store, dev)
                    preds_map[en] = unnormalize_cardinality(predict_tensors(m, rel_inputs, 512, dev), sc.min_val, sc.max_val)
                    model_meta.setdefault(en, {"params": sum(p.numel() for p in m.parameters()), "train_seconds_by_seed": {}})
                    model_meta[en]["train_seconds_by_seed"][str(s)] = meta.get("train_seconds")

                recs = []
                for i, (q, pq, cq, bm) in enumerate(zip(queries, parsed, canons, bms)):
                    actual = int(q["actual"])
                    in_tr = cq.signature in train_sigs
                    in_va = cq.signature in val_sigs
                    matching = {tbl: int(bm[t_idx].sum()) for t_idx, tbl in enumerate(pq.tables)}
                    empty_tbls = [tbl for tbl, cnt in matching.items() if cnt == 0]
                    preds_i, qerrs_i, sqerrs_i, sles_i, dirs_i = {}, {}, {}, {}, {}
                    for en in estimators:
                        pv = float(preds_map[en][i])
                        preds_i[en] = round(pv, 4)
                        qe, sqe = compute_qerror(pv, actual)
                        qerrs_i[en] = round(float(qe), 4) if qe is not None else None
                        sqerrs_i[en] = round(float(sqe), 4)
                        sles_i[en] = round(signed_log_error(pv, actual), 6)
                        dirs_i[en] = error_direction(pv, actual)
                    recs.append({
                        "query_id": q["query_id"], "raw_sql": q["raw_sql"], "canonical_query": cq.canonical_sql,
                        "canonical_hash": cq.query_hash, "workload": w,
                        "train_seed": {en: (None if en == "postgres" else s) for en in estimators},
                        "sample_seed": store.seed, "actual": actual,
                        "predictions": preds_i, "qerrors": qerrs_i, "shifted_qerrors": sqerrs_i,
                        "signed_log_errors": sles_i, "error_directions": dirs_i,
                        "num_joins": pq.num_joins, "num_tables": len(pq.tables), "num_predicates": pq.num_predicates,
                        "matching_samples": matching, "empty_bitmap_tables": empty_tbls,
                        "any_empty_bitmap": len(empty_tbls) > 0, "timings_ms": {},
                        "ground_truth_method": q.get("ground_truth_method", "benchmark_csv"),
                        "timed_out": bool(q.get("direct_timed_out", False)),
                        "in_train_90k": in_tr, "in_val_10k": in_va, "in_train_or_val": in_tr or in_va,
                    })

                jp = run_dir / f"seed{s}" / f"{w}.jsonl"
                jp.parent.mkdir(parents=True, exist_ok=True)
                with open(jp, "w", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                clean_recs = [r for r in recs if not r["in_train_or_val"]]
                per_seed_reports[s][w] = {
                    "original": summarize_per_query_records(recs, estimators),
                    "leakage_filtered": summarize_per_query_records(clean_recs, estimators),
                }
                per_seed_records[s][w] = recs

    agg_workloads: dict[str, Any] = {}
    for w in EVAL_WORKLOADS:
        w_out = {}
        for mode in ("original", "leakage_filtered"):
            m_out: dict[str, Any] = {}
            m_out["overall"] = {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["overall"][en] for s in seeds]) for en in estimators}
            jkeys = list(per_seed_reports[seeds[0]][w][mode]["by_joins"].keys())
            m_out["by_joins"] = {jk: {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_joins"][jk][en] for s in seeds]) for en in estimators} for jk in jkeys}
            m_out["by_train_range"] = {rk: {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_train_range"][rk][en] for s in seeds]) for en in estimators} for rk in ("within_train_max", "beyond_train_max")}
            m_out["by_bitmap"] = {bk: {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["by_bitmap"][bk][en] for s in seeds]) for en in estimators} for bk in ("empty_bitmap", "non_empty_bitmap")}
            z0 = per_seed_reports[seeds[0]][w][mode]["zero_cardinality"]
            if z0["n"] > 0:
                m_out["zero_cardinality"] = {"n": z0["n"], "shifted_qerror": {en: aggregate_seed_dicts([per_seed_reports[s][w][mode]["zero_cardinality"]["shifted_qerror"][en] for s in seeds]) for en in estimators}}
            w_out[mode] = m_out
        agg_workloads[w] = w_out

    paired = {}
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        paired[w] = {}
        clean_idx = [i for i, r in enumerate(per_seed_records[seeds[0]][w]) if r["actual"] >= 1 and not r["in_train_or_val"]]
        for a, b in (("attn-relbias", "attn-stable"), ("attn-relmask", "attn-stable"), ("attn-relbias", "attn-relmask")):
            qa = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][a]) for s in seeds]))) for i in clean_idx]
            qb = [float(np.exp(np.mean([np.log(per_seed_records[s][w][i]["qerrors"][b]) for s in seeds]))) for i in clean_idx]
            paired[w][f"{a}__vs__{b}"] = paired_bootstrap_comparison(qa, qb, n_bootstrap=2000, seed=42)

    cpu_latency = _benchmark_cpu_latency(models_root, store)
    _plot_attention_visualizations(models_root, store, res_dir / "figures")

    # Save learned biases across all 3 seeds for attn-relbias
    learned_biases_all = {}
    for s in seeds:
        ck = torch.load(models_root / "attn-relbias" / f"seed{s}.pt", map_location="cpu", weights_only=False)
        learned_biases_all[f"seed{s}"] = ck.get("learned_biases")

    summary = {
        "branch_id": BRANCH_ID,
        "seeds": seeds,
        "relation_names": list(RELATION_NAMES),
        "models": model_meta,
        "cpu_latency_ind_dev": cpu_latency,
        "learned_biases_relbias": learned_biases_all,
        "job_light_q59_seed1": per_seed_records[seeds[0]]["job-light"][58],
        "workloads": agg_workloads,
        "paired_comparisons_clean": paired,
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_rows = [["workload", "mode", "estimator", "params", "med_mean", "geo_mean", "p95_mean", "p95_std", "p99_mean"]]
    for w in ("synthetic", "scale", "job-light", "independent_dev"):
        for mode in ("original", "leakage_filtered"):
            for en in estimators:
                o = agg_workloads[w][mode]["overall"][en]
                csv_rows.append([w, mode, en, model_meta[en]["params"], o["median"]["mean"], o["geo_mean"]["mean"], o["p95"]["mean"], o["p95"]["std"], o["p99"]["mean"]])
    with open(res_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)

    print("\n=== Branch 06 Relational Attention Summary (3 seeds, leakage-filtered P95) ===", flush=True)
    for en in estimators:
        def _p(w):
            d = agg_workloads[w]["leakage_filtered"]["overall"][en]["p95"]
            return f"{d['mean']:.2f}±{d['std']:.2f}"
        print(f"  {en:16s} ({model_meta[en]['params']:9,d}) | synth={_p('synthetic'):>12s} | scale(c)={_p('scale'):>14s} | jl(c)={_p('job-light'):>14s} | ind_dev={_p('independent_dev'):>14s}", flush=True)
    print("\nCPU Latency (ind_dev):", cpu_latency, flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-train", action="store_true")
    add_pg_args(ap)
    args = ap.parse_args(argv)
    run_branch06(pg_config_from_args(args), seeds=args.seeds, smoke=args.smoke, force_train=args.force_train)


if __name__ == "__main__":
    main()
