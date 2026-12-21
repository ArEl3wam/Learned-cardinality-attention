"""Train a single retained neural configuration, or inspect it with --describe."""
import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common.config import (BATCH, FINAL, FINGERPRINT, MODELS, NAME, TRAIN_FILE,
                           TRAIN_MAX, TRAIN_SIZE, artifact_dir)
from common.data import (Bitmap, Cards, Normalizer, Query, QueryEncoder, Schema,
                         bitmaps_for, fit_normalizer, normalize, read_queries, statistics_batch)
from common.statistics import StatisticalEstimator, catalog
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


def train(model: MSCN, name: str, schema: Schema, queries: list[Query], bitmaps: list[Bitmap],
          cards: Cards, seed42: bool, seed: int) -> tuple[Normalizer | None, int, History]:
    cfg = MODELS[name]
    inputs = QueryEncoder(schema).encode(queries, bitmaps)
    norm, log_base = None, None
    if cfg.correction:
        log_base, context = statistics_batch(queries, bitmaps, StatisticalEstimator(catalog()[0]))
        norm = fit_normalizer(context[:TRAIN_SIZE])
        inputs += (normalize(context, norm),)

    y = targets(cards, log_base)
    training = tuple(x[:TRAIN_SIZE] for x in (*inputs, y))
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
        if seed42:
            # The research runner samples one permutation directly, main uses a DataLoader.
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
            pred = predict_tensors(model, validation, val_base, seed42, BATCH)
            q = np.maximum(pred / val_cards, val_cards / pred)
            score = float(np.exp(np.log(q).mean()))
            record["validation_geo_q"] = score
            if score < best_score:
                best_score, best_epoch = score, epoch
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(record)
        print(record, flush=True)
    if cfg.stable:
        if best is None:
            raise ValueError("No finite validation score")
        model.load_state_dict(best)
    return norm, best_epoch, history


def save_artifacts(folder: Path, model: MSCN, name: str, schema: Schema, seed: int, seed42: bool,
                   norm: Normalizer | None, best_epoch: int, history: History) -> None:
    config = asdict(MODELS[name])
    config["loss"] = MODELS[name].loss.value  # Keep checkpoints loadable with weights_only=True.
    metadata = dict(experiment=name, config=config, seed=seed, best_epoch=best_epoch,
                    sample_fingerprint=FINGERPRINT if seed42 else None)
    folder.mkdir(parents=True, exist_ok=False)
    torch.save(dict(**metadata, format_version=3, model_state=model.cpu().state_dict(),
                    schema=asdict(schema), table_sizes=catalog()[0], stat_context_normalizer=norm),
               folder / "model.pt")
    (folder / "training_history.json").write_text(json.dumps(dict(**metadata, history=history), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--seed42", action="store_true", help="Select research samples for attn-stable")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--describe", action="store_true", help="Print architecture without training")
    args = parser.parse_args()
    if args.list:
        for key, cfg in MODELS.items():
            print(f"{key:22}", cfg)
        return
    if not args.model:
        parser.error("Select --model or --list")
    if args.seed42 and args.model != "attn-stable":
        parser.error("--seed42 only selects the research attn-stable comparator")
    name, seed = args.model, args.seed
    seed42 = args.seed42 or name == FINAL
    folder = artifact_dir(name, seed, seed42)
    if folder.exists() and not args.describe:
        parser.error(f"Artifacts already exist in {folder}")
    queries, cards = read_queries(TRAIN_FILE)
    if len(cards) != 100_000 or cards[:TRAIN_SIZE].max() != TRAIN_MAX or not np.all(cards >= 1):
        parser.error("Expected the original 100,000 positive training and validation rows")
    schema = Schema.fit(queries[:TRAIN_SIZE])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(MODELS[name], schema)
    print(NAME if name == FINAL else name, f"{sum(p.numel() for p in model.parameters()):,} parameters")
    if args.describe:
        print(model)
        return
    bitmaps = bitmaps_for(TRAIN_FILE, queries, seed42)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    run = train(model, name, schema, queries, bitmaps, cards, seed42, seed)
    save_artifacts(folder, model, name, schema, seed, seed42, *run)
    print("Saved", folder)


if __name__ == "__main__":
    main()
