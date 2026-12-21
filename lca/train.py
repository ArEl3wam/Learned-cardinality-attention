"""Direct prediction learns a normalized log count. Correction learns a log ratio."""
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from lca.config import TRAIN_MAX, TRAIN_SIZE
from lca.data import encode, statistics_batch, fit_normalizer, normalize

LOG_MAX = math.log(TRAIN_MAX)  # minimum training label is 1, so log_min = 0
BATCH = 1024


def targets(cards, log_base=None):
    log_actual = np.log(np.maximum(cards, 1))
    if log_base is None:
        y = np.clip(log_actual / LOG_MAX, 0, 1)
    else:
        y = log_actual - np.maximum(log_base, 0)
    return torch.tensor(y, dtype=torch.float32)


def compute_loss(prediction, target, objective):
    if objective == "huber":
        return F.huber_loss(prediction, target, delta=1.0)
    if objective == "logmse":
        return F.mse_loss(prediction, target)
    log_q = (prediction - target).abs() * LOG_MAX
    return log_q.clamp(max=30).exp().mean()


def decode(raw, log_base=None):
    raw = np.asarray(raw, dtype=np.float64)
    if log_base is None:
        log_prediction = (raw * LOG_MAX).clip(-50, 50)
    else:
        # Adding the log correction multiplies the estimate by exp(raw).
        log_prediction = (np.maximum(log_base, 0) + raw).clip(0, 40)
    return np.exp(log_prediction).round().clip(min=1)


def epoch_lr(epoch, stable):
    if not stable:
        return 0.001
    if epoch < 5:
        return 0.001 * (epoch + 1) / 5
    progress = (epoch - 5) / 94
    return 0.001 * (0.01 + 0.495 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def predict(model, inputs, log_base, seed42, batch_size=512):
    model.eval()
    device = next(model.parameters()).device
    if seed42:
        batches = zip(*(x.split(batch_size) for x in inputs))
    else:
        batches = DataLoader(TensorDataset(*inputs), batch_size=BATCH)
    outputs = [model(*(x.to(device) for x in batch)).flatten().cpu() for batch in batches]
    return decode(torch.cat(outputs).numpy(), log_base)


def train(model, cfg, queries, bitmaps, schema, cards, seed42, seed):
    inputs = encode(queries, bitmaps, schema)
    norm, log_base = None, None
    if cfg.correction:
        log_base, raw_context = statistics_batch(queries, bitmaps)
        norm = fit_normalizer(raw_context[:TRAIN_SIZE])
        inputs += (normalize(raw_context, norm),)

    y = targets(cards, log_base)
    training = tuple(x[:TRAIN_SIZE] for x in (*inputs, y))
    validation = tuple(x[TRAIN_SIZE:] for x in inputs)
    val_base = None if log_base is None else log_base[TRAIN_SIZE:]
    val_cards = cards[TRAIN_SIZE:]
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*training), batch_size=BATCH, shuffle=cfg.stable, generator=generator)
    best_score = math.inf
    for epoch in range(100):
        model.train()
        optimizer.param_groups[0]["lr"] = epoch_lr(epoch, cfg.stable)
        if seed42:
            # The research runner uses randperm directly. main uses a seeded DataLoader.
            order = torch.randperm(TRAIN_SIZE, generator=generator)
            batches = (tuple(t.index_select(0, idx) for t in training) for idx in order.split(BATCH))
        else:
            batches = loader
        for batch in batches:
            *x, target = (t.to(device) for t in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = compute_loss(model(*x).flatten(), target, cfg.loss)
            loss.backward()
            if cfg.stable:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if cfg.stable:
            pred = predict(model, validation, val_base, seed42, BATCH)
            q = np.maximum(pred / val_cards, val_cards / pred)
            score = np.exp(np.log(q).mean())
            print(f"Epoch {epoch:2d}  validation geometric mean {score:.5f}")
            if score < best_score:
                best_score, best_epoch = score, epoch
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"Epoch {epoch:2d}  last batch loss {loss.item():.5f}")
    if cfg.stable:
        model.load_state_dict(best)
    return dict(model_state=model.cpu().state_dict(), stat_context_normalizer=norm,
                seed=seed, best_epoch=best_epoch if cfg.stable else 99)
