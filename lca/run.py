"""Train and evaluate one experiment from experiments/experiments.toml.

    uv run python -m lca.run --list
    uv run python -m lca.run attn-stable --seeds 1 2 3
    uv run python -m lca.run attn-stable --seeds 1 --set queries=3000 epochs=2 --as _test
"""
import argparse
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lca.config import RESULTS, WORKLOADS, list_experiments, load_experiment
from lca.data import load_train_data, load_workload
from lca.evaluate import geo_mean, mc_dropout_report, qerrors, stats
from lca.losses import compute_loss
from lca.models import build_model


def epoch_lr(epoch, cfg):
    lr, warmup, epochs = cfg["lr"], cfg["warmup"], cfg["epochs"]
    if warmup and epoch < warmup:
        return lr * (epoch + 1) / warmup
    if cfg["lr_schedule"] == "cosine":
        progress = min(1.0, (epoch - warmup) / max(1, epochs - 1 - warmup))
        return lr * (0.01 + 0.495 * (1.0 + math.cos(math.pi * progress)))
    return lr


@torch.no_grad()
def predict(model, loader, dev, dropout_on=False):
    model.train(dropout_on)
    return torch.cat([model(*(x.to(dev) for x in b[:-1])).view(-1).cpu() for b in loader]).numpy()


def train_model(model, train_loader, val_loader, val_cards, cfg, dev, schema):
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scale = schema.max_val - schema.min_val
    losses, val_curve = [], []
    best_score, best_epoch, best_state = float("inf"), cfg["epochs"] - 1, None
    t0 = time.time()

    for epoch in range(cfg["epochs"]):
        lr = epoch_lr(epoch, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        total = 0.0
        for batch in train_loader:
            *inputs, y = (x.to(dev) for x in batch)
            opt.zero_grad()
            loss = compute_loss(cfg, model(*inputs), y, scale)
            loss.backward()
            if cfg["clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            total += loss.item()
        losses.append(round(total / len(train_loader), 5))

        if cfg["best_val"]:
            val_score = geo_mean(qerrors(predict(model, val_loader, dev), val_cards, schema.min_val, schema.max_val))
            val_curve.append(round(val_score, 5))
            if val_score < best_score:
                best_score, best_epoch = val_score, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"Epoch {epoch:3d}  loss {losses[-1]:.4f}  val_gmean {val_score:.4f}  lr {lr:.2e}  ({time.time() - t0:.0f}s)", flush=True)
        else:
            print(f"Epoch {epoch:3d}  loss {losses[-1]:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Restored best checkpoint from epoch {best_epoch} (val_gmean {best_score:.4f})", flush=True)

    return losses, val_curve, best_epoch, time.time() - t0


def run_one(name, cfg, seed, data, dev):
    schema, train_ds, val_ds, y_train, y_val, workloads = data
    print(f"=== {name} | seed {seed} ===", flush=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = build_model(schema.feats, cfg).to(dev)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch"], shuffle=cfg["shuffle"], generator=gen)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch"])

    losses, val_curve, best_epoch, train_sec = train_model(
        model, train_loader, val_loader, y_val, cfg, dev, schema
    )

    min_v, max_v = schema.min_val, schema.max_val
    res = {
        "experiment": name, "seed": seed, "config": cfg,
        "params": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(train_sec, 1), "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "loss": losses, "best_epoch": best_epoch, "workloads": {},
    }
    if val_curve:
        res["val_geo_qerror"] = val_curve

    for split, ds, cards in (("train", train_ds, y_train), ("validation", val_ds, y_val)):
        pred = predict(model, DataLoader(ds, batch_size=cfg["batch"]), dev)
        res["workloads"][split] = {"overall": stats(qerrors(pred, cards, min_v, max_v))}

    for w, (ds, joins, labels) in workloads.items():
        loader = DataLoader(ds, batch_size=cfg["batch"])
        pred = predict(model, loader, dev)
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
        if cfg["mc_samples"]:
            runs = np.stack([predict(model, loader, dev, dropout_on=True) for _ in range(cfg["mc_samples"])])
            entry["uncertainty"] = mc_dropout_report(runs, labels, min_v, max_v)
        res["workloads"][w] = entry
        o = entry["overall"]
        print(f"{w:10s} median {o['median']:7.2f}  95th {o['p95']:9.2f}  99th {o['p99']:9.2f}  max {o['max']:10.1f}", flush=True)

    out_dir = RESULTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"seed{seed}.json"
    path.write_text(json.dumps(res))
    if cfg["save_ckpt"]:
        torch.save({
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": cfg, "feats": schema.feats, "min_val": min_v, "max_val": max_v,
            "seed": seed, "best_epoch": best_epoch,
        }, out_dir / f"seed{seed}.pt")
    print(f"Saved {path} ({train_sec / 60:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--as", dest="save_as")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list or not a.experiment:
        list_experiments()
        return

    name = a.save_as or a.experiment
    pending = []
    for seed in a.seeds:
        p = RESULTS / name / f"seed{seed}.json"
        if p.exists() and not a.force:
            print(f"Skipping (already done): {p}")
        else:
            pending.append(seed)
    if not pending:
        return

    cfg = load_experiment(a.experiment, a.set)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schema, train_ds, val_ds, y_train, y_val = load_train_data(cfg["queries"], cfg["no_bitmaps"])
    workloads = {}
    for w in WORKLOADS:
        ds, (_, _, joins, labels) = load_workload(w, schema, cfg["no_bitmaps"])
        workloads[w] = (ds, joins, labels)
    data = (schema, train_ds, val_ds, y_train, y_val, workloads)

    for seed in pending:
        run_one(name, cfg, seed, data, dev)


if __name__ == "__main__":
    main()
