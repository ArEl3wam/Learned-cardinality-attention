"""Train one model and save it under artifacts/."""
import argparse
import json
import math
import random
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common.config import (BATCH, MODELS, TRAIN_FILE, TRAIN_MAX, TRAIN_SIZE,
                           ModelConfig, artifact_dir, uses_fixed_sample)
from common.data import (Bitmap, Cards, Normalizer, Query, QueryEncoder, Schema,
                         bitmaps_for, fit_normalizer, normalize, read_queries, statistics_batch)
from common.statistics import StatisticalEstimator, catalog
from evaluation.metrics import qerror
from inference.predict import predict_tensors
from models.factory import build_model
from models.mscn import MSCN
from training.losses import compute_loss, targets

EPOCHS = 100
History = list[dict[str, float]]


def epoch_lr(epoch: int, stable: bool) -> float:
    if not stable:
        return 0.001
    if epoch < 5:
        return 0.001 * (epoch + 1) / 5
    progress = (epoch - 5) / (EPOCHS - 1 - 5)
    return 0.001 * (0.01 + 0.495 * (1.0 + math.cos(math.pi * progress)))


def train(model: MSCN, cfg: ModelConfig, schema: Schema, queries: list[Query], bitmaps: list[Bitmap],
          cards: Cards, fixed_sample: bool, seed: int) -> tuple[Normalizer | None, int, History]:
    inputs = QueryEncoder(schema).encode(queries, bitmaps)
    norm, log_base = None, None
    if cfg.correction:
        log_base, context = statistics_batch(queries, bitmaps, StatisticalEstimator(catalog()[0]))
        norm = fit_normalizer(context[:TRAIN_SIZE])
        inputs += (normalize(context, norm),)

    training = tuple(x[:TRAIN_SIZE] for x in (*inputs, targets(cards, log_base)))
    validation = tuple(x[TRAIN_SIZE:] for x in inputs)
    val_base = None if log_base is None else log_base[TRAIN_SIZE:]
    val_cards = cards[TRAIN_SIZE:]
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*training), batch_size=BATCH, shuffle=cfg.stable, generator=generator)
    history: History = []
    best_score, best_epoch, best = math.inf, EPOCHS - 1, None
    for epoch in range(EPOCHS):
        model.train()
        lr = epoch_lr(epoch, cfg.stable)
        optimizer.param_groups[0]["lr"] = lr
        if fixed_sample:
            # The two families of runs drew their shuffle order in different ways. Both are kept.
            order = torch.randperm(TRAIN_SIZE, generator=generator)
            batches = (tuple(t.index_select(0, idx) for t in training) for idx in order.split(BATCH))
        else:
            batches = loader
        total_loss = 0.0
        for batch in batches:
            *x, target = (t.to(device) for t in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = compute_loss(model(*x).flatten(), target, cfg.loss)
            loss.backward()
            if cfg.stable:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        record = {"epoch": epoch, "lr": lr, "loss": total_loss / len(loader)}
        if cfg.stable:
            # Keep the epoch with the lowest geometric mean Q-error on the validation queries.
            errors = qerror(predict_tensors(model, validation, val_base, fixed_sample), val_cards)
            score = float(np.exp(np.log(errors).mean()))
            record["validation_qerror"] = score
            if score < best_score:
                best_score, best_epoch = score, epoch
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(record)
        print("  ".join(f"{k} {v:.6g}" for k, v in record.items()), flush=True)
    if best is not None:
        model.load_state_dict(best)
    return norm, best_epoch, history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, default=1, help="Training seed")
    parser.add_argument("--fixed-sample", action="store_true",
                        help="Train on data/samples.npz (always on for correction models)")
    parser.add_argument("--describe", action="store_true", help="Print the layers without training")
    args = parser.parse_args()
    cfg = MODELS[args.model]
    fixed_sample = uses_fixed_sample(args.model, args.fixed_sample)
    folder = artifact_dir(args.model, args.seed, fixed_sample)
    if folder.exists() and not args.describe:
        parser.error(f"{folder} already exists. Delete it to train again")
    queries, cards = read_queries(TRAIN_FILE)
    if len(cards) != 100_000 or cards[:TRAIN_SIZE].max() != TRAIN_MAX:
        parser.error("The training file changed")
    schema = Schema.fit(queries[:TRAIN_SIZE])
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_model(cfg, schema)
    print(f"{args.model}  {sum(p.numel() for p in model.parameters()):,} parameters  seed {args.seed}")
    if args.describe:
        print(model)
        return
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    print("Training on", next(model.parameters()).device)
    bitmaps = bitmaps_for(TRAIN_FILE, queries, fixed_sample)
    norm, best_epoch, history = train(model, cfg, schema, queries, bitmaps, cards, fixed_sample, args.seed)

    folder.mkdir(parents=True)
    torch.save({"name": args.model, "seed": args.seed, "best_epoch": best_epoch, "fixed_sample": fixed_sample,
                "model_state": model.cpu().state_dict(), "schema": asdict(schema),
                "table_sizes": catalog()[0], "normalizer": norm}, folder / "model.pt")
    (folder / "training_history.json").write_text(json.dumps(history, indent=2))
    print("Saved", folder)


if __name__ == "__main__":
    main()
