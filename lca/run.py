"""Run one named experiment from experiments/experiments.toml for one or more seeds.

    uv run python -m lca.run --list                      # show all experiments
    uv run python -m lca.run attn-stable --seeds 1 2 3 --cuda
    uv run python -m lca.run attn-stable --seeds 1 --set epochs=5 --as trial-quick   # ad-hoc trial

Each run trains once, then scores the model on the training set, the validation set and the
three test workloads (synthetic, scale, job-light), overall and per number of joins.
Results go to results/<experiment>/seed<N>.json. A finished run is skipped unless --force.
"""
import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lca.config import load_experiment, list_experiments, MODEL_KEYS
from lca.data import get_train_datasets, load_data, make_dataset
from lca.evaluate import qerrors, geo_mean, stats, mc_dropout_report
from lca.losses import make_loss
from lca.models import build_model
from lca.util import encode_samples, encode_data, normalize_labels

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Where result JSON files go. Default: results/ in the repository. On Colab, point it at Google Drive
# so finished runs survive a disconnect:  LCA_RESULTS=/content/drive/MyDrive/lca-results
RESULTS = os.path.abspath(os.environ.get("LCA_RESULTS", os.path.join(ROOT, "results")))
WORKLOADS = ["synthetic", "scale", "job-light"]
N_SAMPLES = 1000  # materialized sample rows per table, fixed by the shipped bitmaps


def to_dev(batch, dev):
    return [x.to(dev) for x in batch]


def mask_bitmaps(s, cfg, n_tables):
    if cfg["no_bitmaps"]:
        s = s.clone()
        s[:, :, n_tables:] = 0
    return s


def predict(model, loader, dev, cfg, n_tables, dropout_on=False):
    model.train() if dropout_on else model.eval()
    out = []
    with torch.no_grad():
        for b in loader:
            s, p, j, _, sm, pm, jm = to_dev(b, dev)
            out.append(model(mask_bitmaps(s, cfg, n_tables), p, j, sm, pm, jm).view(-1).cpu())
    return torch.cat(out).numpy()


def epoch_lr(epoch, epochs, base_lr, warmup, schedule):
    if warmup and epoch < warmup:
        return base_lr * (epoch + 1) / warmup
    if schedule == "cosine":
        decay_steps = max(1, epochs - 1 - warmup)
        progress = min(1.0, (epoch - warmup) / decay_steps)
        min_lr = base_lr * 0.01
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    if schedule != "none":
        raise ValueError("Unknown lr_schedule '{}'. Known: none, cosine".format(schedule))
    return base_lr


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "lca", "experiments"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def run_one(name, cfg, seed, use_cuda, force):
    path = os.path.join(RESULTS, name, "seed{}.json".format(seed))
    if os.path.exists(path) and not force:
        print("Skipping (already done): {}".format(path))
        return
    print("=== {} | seed {} ===".format(name, seed), flush=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
    if use_cuda and dev.type == "cpu":
        print("WARNING: --cuda given but CUDA is not available, running on CPU", flush=True)

    os.chdir(ROOT)
    dicts, col_mm, min_val, max_val, labels_train, labels_val, _, _, train_ds, val_ds = get_train_datasets(
        cfg["queries"], N_SAMPLES)
    table2vec, column2vec, op2vec, join2vec = dicts
    n_tables = len(table2vec)
    feats = (n_tables + N_SAMPLES, len(column2vec) + len(op2vec) + 1, len(join2vec))

    model = build_model(cfg["model"], *feats, hid=cfg["hid"],
                        **{k: cfg[k] for k in MODEL_KEYS if k in cfg}).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = make_loss(cfg["loss"], tail_frac=cfg["tail_frac"], tail_weight=cfg["tail_weight"])

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch"], shuffle=cfg["shuffle"], generator=gen)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch"])

    def cards(labels_norm):
        return np.round(np.exp(np.asarray(labels_norm, dtype=np.float64) * (max_val - min_val) + min_val))

    val_cards = cards(labels_val)
    best_val_score = float("inf")
    best_epoch = cfg["epochs"] - 1
    best_state = None
    val_curve = []

    t0 = time.time()
    losses = []
    for epoch in range(cfg["epochs"]):
        lr = epoch_lr(epoch, cfg["epochs"], cfg["lr"], cfg["warmup"], cfg["lr_schedule"])
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        total = 0.0
        for b in train_loader:
            s, p, j, y, sm, pm, jm = to_dev(b, dev)
            opt.zero_grad()
            loss = loss_fn(model(mask_bitmaps(s, cfg, n_tables), p, j, sm, pm, jm), y.float(), min_val, max_val)
            loss.backward()
            if cfg["clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            total += loss.item()
        losses.append(round(total / len(train_loader), 5))
        if cfg["best_val"]:
            val_q = qerrors(predict(model, val_loader, dev, cfg, n_tables), val_cards, min_val, max_val)
            val_score = geo_mean(val_q)
            val_curve.append(round(val_score, 5))
            if val_score < best_val_score:
                best_val_score = val_score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print("Epoch {:3d}  loss {:.4f}  val_gmean {:.4f}  lr {:.2e}  ({:.0f}s)".format(
                epoch, losses[-1], val_score, lr, time.time() - t0), flush=True)
        else:
            print("Epoch {:3d}  loss {:.4f}  ({:.0f}s)".format(epoch, losses[-1], time.time() - t0), flush=True)
    train_sec = time.time() - t0

    if best_state is not None:
        model.load_state_dict(best_state)
        print("Restored best validation checkpoint from epoch {} (val_gmean {:.4f})".format(
            best_epoch, best_val_score), flush=True)

    res = {
        "experiment": name, "seed": seed, "config": cfg, "params": n_params,
        "train_seconds": round(train_sec, 1), "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "torch": torch.__version__, "python": platform.python_version(), "commit": git_commit(),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "loss": losses,
        "best_epoch": best_epoch, "workloads": {},
    }
    if val_curve:
        res["val_geo_qerror"] = val_curve

    for split, ds, labels in (("train", train_ds, labels_train), ("validation", val_ds, labels_val)):
        loader = DataLoader(ds, batch_size=cfg["batch"])
        q = qerrors(predict(model, loader, dev, cfg, n_tables), cards(labels), min_val, max_val)
        res["workloads"][split] = {"overall": stats(q)}

    for w in WORKLOADS:
        joins, predicates, tables, samples, label = load_data("workloads/" + w, N_SAMPLES)
        s_enc = encode_samples(tables, samples, table2vec)
        p_enc, j_enc = encode_data(predicates, joins, col_mm, column2vec, op2vec, join2vec)
        y, _, _ = normalize_labels(label, min_val, max_val)
        ds = make_dataset(s_enc, p_enc, j_enc, y, max(len(x) for x in j_enc), max(len(x) for x in p_enc))
        loader = DataLoader(ds, batch_size=cfg["batch"])
        pred = predict(model, loader, dev, cfg, n_tables)
        q = qerrors(pred, label, min_val, max_val)
        n_joins = np.array([0 if jl == [""] else len(jl) for jl in joins])
        entry = {
            "overall": stats(q),
            "by_joins": {str(k): stats(q[n_joins == k]) for k in sorted(set(n_joins.tolist()))},
            "num_joins": n_joins.tolist(),
            "qerror": [round(float(x), 4) for x in q],
            "pred_log": [round(float(x * (max_val - min_val) + min_val), 5) for x in pred],
            "true": [int(x) for x in label],
        }
        if cfg["mc_samples"]:
            runs = np.stack([predict(model, loader, dev, cfg, n_tables, dropout_on=True)
                             for _ in range(cfg["mc_samples"])])
            entry["uncertainty"] = mc_dropout_report(runs, label, min_val, max_val)
        res["workloads"][w] = entry
        o = entry["overall"]
        print("{:10s} median {:7.2f}  95th {:9.2f}  99th {:9.2f}  max {:10.1f}".format(
            w, o["median"], o["p95"], o["p99"], o["max"]), flush=True)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f)
    if cfg["save_ckpt"]:
        ckpt_path = os.path.join(RESULTS, name, "seed{}.pt".format(seed))
        torch.save({
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": cfg, "feats": feats, "min_val": float(min_val), "max_val": float(max_val),
            "seed": seed, "best_epoch": best_epoch,
        }, ckpt_path)
        print("Saved checkpoint {}".format(ckpt_path), flush=True)
    print("Saved {} (training {:.1f} min)".format(path, train_sec / 60), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?", help="experiment name from experiments/experiments.toml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                    help="override config values for a quick trial (requires --as)")
    ap.add_argument("--as", dest="save_as", help="save under this name instead of the experiment name")
    ap.add_argument("--force", action="store_true", help="rerun even if the result file exists")
    ap.add_argument("--list", action="store_true", help="list experiments and exit")
    a = ap.parse_args()

    if a.list or not a.experiment:
        list_experiments()
        return
    if a.set and not a.save_as:
        sys.exit("--set changes the config, so give the trial its own name with --as NAME")
    cfg = load_experiment(a.experiment, a.set)
    for seed in a.seeds:
        run_one(a.save_as or a.experiment, cfg, seed, a.cuda, a.force)


if __name__ == "__main__":
    main()
