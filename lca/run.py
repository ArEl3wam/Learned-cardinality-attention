"""Run a statistical ablation, inspect a network, or explicitly train/evaluate one checkpoint."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch

from lca.config import EXPERIMENTS, FINAL, NAME, ROOT, WORKLOADS
from lca.data import (FINGERPRINT, build_schema, encode, load_samples, normalize,
                      read_bitmaps, read_queries, sample_bitmaps, statistics_batch)
from lca.models.mscn import MSCN
from lca.report import metrics, qerror
from lca.statistics import base_cardinality
from lca.train import predict, train


def build_model(cfg, schema):
    tables, columns, operators, joins = schema
    return MSCN(len(tables) + 1000, len(columns) + len(operators) + 1, len(joins), cfg)


def bitmaps_for(path, queries, seed42):
    if not seed42:
        return read_bitmaps(path.with_suffix(".bitmaps"), queries)
    samples = load_samples()
    return [sample_bitmaps(query, samples) for query in queries]


def evaluate(path, name, checkpoint=None, row=None):
    queries, labels = read_queries(path)
    seed42 = name == "simple_stat" or bool(checkpoint and checkpoint.get("sample_fingerprint"))
    if seed42 and checkpoint and checkpoint.get("sample_fingerprint") != FINGERPRINT:
        raise ValueError("Unexpected sample fingerprint")
    bitmaps = bitmaps_for(path, queries, seed42)
    if row is not None:
        if not 1 <= row <= len(queries):
            raise ValueError("Query number outside workload")
        queries, bitmaps, labels = [queries[row-1]], [bitmaps[row-1]], labels[row-1:row]
    log_base = None
    if name in ("simple_stat", FINAL):
        log_base, context = statistics_batch(queries, bitmaps)
    if name == "simple_stat":
        predictions = [base_cardinality(b) for b in log_base]
    else:
        schema = build_schema(read_queries(ROOT / "data/train.csv")[0])
        model = build_model(EXPERIMENTS[name], schema)
        model.load_state_dict(checkpoint["model_state"])
        inputs = encode(queries, bitmaps, schema)
        if name == FINAL:
            inputs += (normalize(context, checkpoint["stat_context_normalizer"]),)
        predictions = predict(model, inputs, log_base, seed42)

    if len(queries) == 1:
        print("Tables and hits", dict(zip(queries[0][0], bitmaps[0].sum(1).tolist())))
        if log_base is not None:
            print("log base", log_base[0], "  context", context[0])
    scores = []
    for i, (p, actual) in enumerate(zip(predictions, labels), 1):
        if np.isnan(actual) or len(queries) == 1:
            print(f"Row {row or i}  prediction {p:,.4f}")
        if np.isfinite(actual):
            scores.append((actual == 0, qerror(p, actual)))
    for zero in (False, True):
        values = [q for empty, q in scores if empty == zero]
        if values:
            print("Shifted zero score" if zero else "Positive Q-error", "n =", len(values))
            if len(values) == 1:
                print(values[0])
            else:
                print("Median %.4f  Geo %.4f  P95 %.4f  P99 %.4f  Max %.4f" % metrics(values))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*EXPERIMENTS, "simple_stat"), nargs="?", default=FINAL)
    parser.add_argument("--list", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--train", type=Path, help="Output path for one new training run")
    action.add_argument("--checkpoint", type=Path, help="Trusted saved weights for inference")
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--seed42", action="store_true", help="Train attn-stable on Branch 16 samples")
    parser.add_argument("--workload", choices=WORKLOADS)
    parser.add_argument("--queries", type=Path, help="Custom three-field CSV for seed-42 inference")
    parser.add_argument("--row", type=int, help="One-based query number")
    args = parser.parse_args()
    name = args.model
    if args.list:
        for key, cfg in EXPERIMENTS.items():
            print(f"{key:22}", cfg)
        print("simple_stat            Statistical base only")
        return
    if args.seed42 and (name != "attn-stable" or not args.train):
        parser.error("--seed42 is only for training the Branch 16 attn-stable comparator.")
    if name == "simple_stat" and (args.train or args.checkpoint):
        parser.error("simple_stat uses no weights.")
    if args.workload and args.queries:
        parser.error("Select one workload or a custom query file.")
    if (args.queries or args.workload or args.row is not None) and not (args.checkpoint or name == "simple_stat"):
        parser.error("Select simple_stat or supply a trained checkpoint to evaluate queries.")
    if args.checkpoint or name == "simple_stat":
        ckpt = None
        seed42 = True
        if args.checkpoint:
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            seed42 = bool(ckpt.get("sample_fingerprint"))
            # Older main checkpoints saved the config but omitted the experiment key.
            archived_name = ckpt.get("experiment")
            if archived_name is None and not seed42:
                c, cfg = ckpt["config"], EXPERIMENTS[name]
                if (c["model"] == ("attn" if cfg.attention else "mscn") and c["hid"] == cfg.width
                        and c["loss"] == cfg.loss and (c.get("output_act", "sigmoid") == "sigmoid") == cfg.bounded
                        and c.get("shuffle", False) == cfg.stable):
                    archived_name = name
            if archived_name != name or (name == FINAL and not seed42):
                parser.error("Wrong model or missing experiment metadata for this checkpoint.")
        workload = args.workload or ("independent_dev" if seed42 else "scale")
        if not seed42 and (workload.startswith("independent") or args.queries):
            parser.error("main checkpoints require a matching packed workload.")
        path = args.queries or ROOT / "workloads" / (workload + ".csv")
        print(name, path.name, "|", "seed-42 samples" if seed42 else "main bitmaps", "| unfiltered workload")
        evaluate(path, name, ckpt, args.row)
        return

    cfg = EXPERIMENTS[name]
    path = ROOT / "data/train.csv"
    queries, cards = read_queries(path)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    schema = build_schema(queries)
    model = build_model(cfg, schema)
    print(NAME if cfg.correction else name, f"{sum(p.numel() for p in model.parameters()):,} parameters")
    if not args.train:
        print("Architecture only. Use --checkpoint for neural inference.")
        print(model)
        return
    if args.train.exists():
        parser.error("Choose a new checkpoint file.")
    seed42 = cfg.correction or args.seed42
    bitmaps = bitmaps_for(path, queries, seed42)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    result = train(model, cfg, queries, bitmaps, schema, cards, seed42, args.seed)
    with args.train.open("xb") as stream:
        torch.save(dict(experiment=name, sample_fingerprint=FINGERPRINT if seed42 else None, **result), stream)


if __name__ == "__main__":
    main()
