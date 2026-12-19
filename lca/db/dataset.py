"""Training/workload bitmap regeneration and model retraining (Phase 5).

Reads the original data/train.csv and workloads/{synthetic,scale,job-light}.csv
(never overwriting them), regenerates .bitmaps using our fixed materialized samples,
stores all new artifacts under db_artifacts/, and retrains mscn-stable and attn-stable
with their exact configs from experiments/experiments.toml.

Usage:
    uv run python -m lca.db.dataset regenerate --seed 42
    uv run python -m lca.db.dataset train --experiments mscn-stable attn-stable --seeds 1 --set queries=3000 epochs=2 --as _smoke
    uv run python -m lca.db.dataset train --experiments mscn-stable attn-stable --seeds 1
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lca.config import N_SAMPLES, ROOT, WORKLOADS, load_experiment
from lca.data import (
    Schema,
    _build_schema,
    _encode,
    _make_dataset,
    _norm_labels,
    _onehot,
    _read_bitmaps,
    _read_csv,
)
from lca.db import (
    DB_ARTIFACTS_DIR,
    DEFAULT_DATASETS_DIR,
    DEFAULT_MODELS_DIR,
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLES_DIR,
    DEFAULT_VALIDATION_DIR,
)
from lca.db.bitmaps import generate_bitmaps_batch, write_bitmaps
from lca.db.samples import SampleStore
from lca.evaluate import qerrors, stats
from lca.models import build_model
from lca.run import predict as eval_predict
from lca.run import train_model


class SampleFingerprintMismatchError(ValueError):
    """Raised when a model checkpoint was trained with different materialized samples."""


def schema_to_dict(schema: Schema) -> dict:
    """Serialize lca.data.Schema dictionaries and normalization stats for checkpoints."""
    table2vec, col2vec, op2vec, join2vec = schema.dicts
    return {
        "tables": list(table2vec.keys()),
        "cols": list(col2vec.keys()),
        "ops": list(op2vec.keys()),
        "joins": list(join2vec.keys()),
        "col_mm": {k: [float(v[0]), float(v[1])] for k, v in schema.col_mm.items()},
        "min_val": float(schema.min_val),
        "max_val": float(schema.max_val),
        "feats": [int(x) for x in schema.feats],
    }


def schema_from_dict(d: dict) -> Schema:
    """Reconstruct exact lca.data.Schema from a saved checkpoint dict."""
    dicts = (
        _onehot(d["tables"]),
        _onehot(d["cols"]),
        _onehot(d["ops"]),
        _onehot(d["joins"]),
    )
    col_mm = {k: (float(v[0]), float(v[1])) for k, v in d["col_mm"].items()}
    feats = tuple(int(x) for x in d["feats"])
    return Schema(dicts=dicts, col_mm=col_mm, min_val=float(d["min_val"]), max_val=float(d["max_val"]), feats=feats)


def load_checkpoint_model(
    ckpt_path: Path,
    sample_store: SampleStore,
    device: torch.device,
) -> tuple[torch.nn.Module, Schema, dict]:
    """Load a retrained model checkpoint and enforce sample fingerprint compatibility."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    ckpt_fp = ckpt.get("sample_fingerprint")
    if not ckpt_fp:
        raise SampleFingerprintMismatchError(
            f"Checkpoint {ckpt_path} does not contain a `sample_fingerprint`."
        )
    if ckpt_fp != sample_store.fingerprint:
        raise SampleFingerprintMismatchError(
            f"Sample fingerprint mismatch for {ckpt_path}!\n"
            f"  Checkpoint fingerprint : {ckpt_fp}\n"
            f"  Loaded sample store    : {sample_store.fingerprint}\n"
            f"Refusing to run inference with incompatible materialized samples."
        )

    schema = schema_from_dict(ckpt["schema"])
    model = build_model(schema.feats, ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, schema, meta


def regenerate_datasets(
    *,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    out_dir: Path | None = None,
    validation_path: Path = DEFAULT_VALIDATION_DIR / "db_validation.json",
    allow_unverified: bool = False,
) -> dict:
    """Regenerate .bitmaps for train, synthetic, scale, and job-light using our fixed samples."""
    store = SampleStore.load(samples_dir)
    if out_dir is None:
        out_dir = DB_ARTIFACTS_DIR / "datasets" / f"seed{store.seed}"

    db_compatible: bool | None = None
    if validation_path.exists():
        val_report = json.loads(validation_path.read_text(encoding="utf-8"))
        db_compatible = bool(val_report.get("compatible_with_existing_labels", False))
        if not db_compatible and not allow_unverified:
            raise RuntimeError(
                f"Database validation at {validation_path} reported incompatible labels. "
                f"Investigate discrepancies before reusing labels (or pass --allow-unverified)."
            )
    elif not allow_unverified:
        raise RuntimeError(
            f"Database validation report not found at {validation_path}. "
            f"Run `uv run python -m lca.db.setup verify` first to confirm label compatibility "
            f"(or pass --allow-unverified)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    sources: list[tuple[str, Path]] = [
        ("train", ROOT / "data" / "train"),
        *((w, ROOT / "workloads" / w) for w in WORKLOADS),
    ]

    ds_stats: dict[str, dict] = {}
    for name, prefix in sources:
        t0 = time.perf_counter()
        tables, joins, predicates, labels = _read_csv(prefix)
        bitmaps = generate_bitmaps_batch(tables, predicates, store)
        bm_path = out_dir / f"{name}.bitmaps"
        write_bitmaps(bm_path, bitmaps)
        elapsed = time.perf_counter() - t0

        # Verify byte-for-byte readback via lca.data._read_bitmaps.
        loaded = _read_bitmaps(out_dir / name, tables, no_bitmaps=False)
        assert len(loaded) == len(bitmaps)
        for a, b in zip(bitmaps[:100], loaded[:100]):
            assert np.array_equal(a, b), f"Bitmap roundtrip mismatch on {name}"

        any_zero_match = sum(1 for bm in bitmaps if any(row.sum() == 0 for row in bm))
        mean_match = float(np.mean([row.sum() for bm in bitmaps for row in bm]))
        ds_stats[name] = {
            "num_queries": len(tables),
            "source_csv": str(prefix.relative_to(ROOT)) + ".csv",
            "bitmaps_file": str(bm_path.relative_to(ROOT)),
            "bytes": bm_path.stat().st_size,
            "queries_with_zero_sample_match": any_zero_match,
            "mean_matching_samples_per_table": round(mean_match, 2),
            "generation_seconds": round(elapsed, 3),
        }
        print(
            f"Regenerated {name:10s}: {len(tables):6d} queries, "
            f"{bm_path.stat().st_size / (1024 * 1024):5.2f} MiB, "
            f"zero-match queries={any_zero_match:5d}, "
            f"time={elapsed:.2f}s",
            flush=True,
        )

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sample_seed": store.seed,
        "n_samples": store.n_samples,
        "sample_fingerprint": store.fingerprint,
        "samples_dir": str(samples_dir.relative_to(ROOT)) if samples_dir.is_relative_to(ROOT) else str(samples_dir),
        "db_validation_compatible": db_compatible,
        "datasets": ds_stats,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved regenerated dataset metadata to {meta_path}", flush=True)
    return metadata


def load_regenerated_train_data(
    datasets_dir: Path,
    num_queries: int,
    no_bitmaps: bool = False,
):
    """Load data/train.csv paired with regenerated train.bitmaps (same split logic as lca.data)."""
    csv_prefix = ROOT / "data" / "train"
    tables, joins, predicates, labels = _read_csv(csv_prefix)
    schema = _build_schema(tables, joins, predicates, labels)
    samples = _read_bitmaps(datasets_dir / "train", tables, no_bitmaps=no_bitmaps)

    s_enc, p_enc, j_enc = _encode(tables, samples, predicates, joins, schema)
    y_norm = _norm_labels(labels, schema)
    cards = np.asarray(labels, dtype=np.float64)

    n_train = int(num_queries * 0.9)
    tr = slice(0, n_train)
    val = slice(90000, None) if num_queries >= 10000 else slice(n_train, num_queries)

    max_j = max(max(len(x) for x in j_enc[tr]), max(len(x) for x in j_enc[val]))
    max_p = max(max(len(x) for x in p_enc[tr]), max(len(x) for x in p_enc[val]))

    train_ds = _make_dataset(s_enc[tr], p_enc[tr], j_enc[tr], y_norm[tr], max_j, max_p)
    val_ds = _make_dataset(s_enc[val], p_enc[val], j_enc[val], y_norm[val], max_j, max_p)
    return schema, train_ds, val_ds, cards[tr], cards[val]


def load_regenerated_workload(
    datasets_dir: Path,
    name: str,
    schema: Schema,
    no_bitmaps: bool = False,
):
    """Load workloads/<name>.csv paired with regenerated <name>.bitmaps."""
    csv_prefix = ROOT / "workloads" / name
    tables, joins, predicates, labels = _read_csv(csv_prefix)
    samples = _read_bitmaps(datasets_dir / name, tables, no_bitmaps=no_bitmaps)
    s_enc, p_enc, j_enc = _encode(tables, samples, predicates, joins, schema)
    y_norm = _norm_labels(labels, schema)
    ds = _make_dataset(s_enc, p_enc, j_enc, y_norm, max(len(x) for x in j_enc), max(len(x) for x in p_enc))
    return ds, (tables, predicates, joins, labels)


def train_retrained_experiment(
    experiment: str,
    *,
    seeds: list[int] = [1],
    overrides: list[str] = [],
    save_as: str | None = None,
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    force: bool = False,
) -> list[Path]:
    """Train one experiment on the regenerated dataset and save checkpoints + fingerprints."""
    store = SampleStore.load(samples_dir)
    ds_meta = json.loads((datasets_dir / "metadata.json").read_text(encoding="utf-8"))
    if ds_meta["sample_fingerprint"] != store.fingerprint:
        raise SampleFingerprintMismatchError(
            f"Regenerated dataset fingerprint ({ds_meta['sample_fingerprint']}) does not match "
            f"sample store ({store.fingerprint})."
        )

    cfg = load_experiment(experiment, overrides)
    # Always save checkpoint for database-integrated models.
    cfg["save_ckpt"] = True
    exp_name = save_as or experiment
    out_dir = models_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = [s for s in seeds if force or not (out_dir / f"seed{s}.pt").exists()]
    if not pending:
        print(f"Skipping {exp_name}: all requested seeds already trained in {out_dir}.", flush=True)
        return [out_dir / f"seed{s}.pt" for s in seeds]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schema, train_ds, val_ds, y_train, y_val = load_regenerated_train_data(
        datasets_dir, cfg["queries"], cfg["no_bitmaps"]
    )
    workloads = {}
    for w in WORKLOADS:
        ds, (_, _, joins, labels) = load_regenerated_workload(datasets_dir, w, schema, cfg["no_bitmaps"])
        workloads[w] = (ds, joins, labels)

    saved_ckpts: list[Path] = []
    for seed in pending:
        print(f"\n=== Retraining {exp_name} (config={experiment}) | seed {seed} | device={dev} ===", flush=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = build_model(schema.feats, cfg).to(dev)
        gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch"], shuffle=cfg["shuffle"], generator=gen)
        val_loader = DataLoader(val_ds, batch_size=cfg["batch"])

        losses, val_curve, best_epoch, train_sec = train_model(
            model, train_loader, val_loader, y_val, cfg, dev, schema
        )

        min_v, max_v = schema.min_val, schema.max_val
        res = {
            "experiment": exp_name,
            "base_experiment": experiment,
            "seed": seed,
            "sample_seed": store.seed,
            "sample_fingerprint": store.fingerprint,
            "config": cfg,
            "params": sum(p.numel() for p in model.parameters()),
            "train_seconds": round(train_sec, 1),
            "device": str(dev),
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "loss": losses,
            "best_epoch": best_epoch,
            "workloads": {},
        }
        if val_curve:
            res["val_geo_qerror"] = val_curve

        for split, ds, cards in (("train", train_ds, y_train), ("validation", val_ds, y_val)):
            pred = eval_predict(model, DataLoader(ds, batch_size=cfg["batch"]), dev)
            res["workloads"][split] = {"overall": stats(qerrors(pred, cards, min_v, max_v))}

        for w, (ds, joins, labels) in workloads.items():
            loader = DataLoader(ds, batch_size=cfg["batch"])
            pred = eval_predict(model, loader, dev)
            q = qerrors(pred, labels, min_v, max_v)
            n_joins = np.array([0 if jl == [""] else len(jl) for jl in joins])
            entry = {
                "overall": stats(q),
                "by_joins": {str(k): stats(q[n_joins == k]) for k in sorted(set(n_joins.tolist()))},
                "num_joins": n_joins.tolist(),
                "qerror": [round(float(x), 4) for x in q],
                "pred_log": [round(float(x * (max_v - min_v) + min_v), 5) for x in pred],
                "true": [int(x) for x in labels],
            }
            res["workloads"][w] = entry
            o = entry["overall"]
            print(
                f"  {w:10s} median {o['median']:7.2f}  p90 {o['p90']:7.2f}  "
                f"p95 {o['p95']:9.2f}  p99 {o['p99']:9.2f}  max {o['max']:10.1f}  mean {o['mean']:7.2f}",
                flush=True,
            )

        json_path = out_dir / f"seed{seed}.json"
        ckpt_path = out_dir / f"seed{seed}.pt"
        json_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        torch.save(
            {
                "format_version": 1,
                "experiment": exp_name,
                "base_experiment": experiment,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg,
                "feats": schema.feats,
                "min_val": min_v,
                "max_val": max_v,
                "schema": schema_to_dict(schema),
                "sample_fingerprint": store.fingerprint,
                "sample_seed": store.seed,
                "n_samples": store.n_samples,
                "seed": seed,
                "best_epoch": best_epoch,
                "dataset_metadata": ds_meta,
            },
            ckpt_path,
        )
        print(f"Saved {ckpt_path} and {json_path} ({train_sec / 60:.1f} min)", flush=True)
        saved_ckpts.append(ckpt_path)

    return saved_ckpts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_reg = sub.add_parser("regenerate", help="Regenerate .bitmaps for train + workloads from fixed samples.")
    p_reg.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    p_reg.add_argument("--out-dir", type=Path, default=None)
    p_reg.add_argument("--validation-path", type=Path, default=DEFAULT_VALIDATION_DIR / "db_validation.json")
    p_reg.add_argument("--allow-unverified", action="store_true")

    p_tr = sub.add_parser("train", help="Retrain mscn-stable / attn-stable on regenerated bitmaps.")
    p_tr.add_argument("--experiments", nargs="+", default=["mscn-stable", "attn-stable"])
    p_tr.add_argument("--seeds", type=int, nargs="+", default=[1])
    p_tr.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    p_tr.add_argument("--as-suffix", default="", help="Optional suffix appended to experiment save directory.")
    p_tr.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    p_tr.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    p_tr.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_tr.add_argument("--force", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "regenerate":
        regenerate_datasets(
            samples_dir=args.samples_dir,
            out_dir=args.out_dir,
            validation_path=args.validation_path,
            allow_unverified=args.allow_unverified,
        )
    elif args.cmd == "train":
        for exp in args.experiments:
            save_as = f"{exp}{args.as_suffix}" if args.as_suffix else None
            train_retrained_experiment(
                exp,
                seeds=args.seeds,
                overrides=args.set,
                save_as=save_as,
                datasets_dir=args.datasets_dir,
                samples_dir=args.samples_dir,
                models_dir=args.models_dir,
                force=args.force,
            )


if __name__ == "__main__":
    main()
