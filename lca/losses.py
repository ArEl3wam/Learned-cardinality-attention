"""Training losses in normalized log-cardinality space."""
import torch


def compute_loss(cfg, preds, targets, scale):
    diff = (preds.view(-1) - targets.view(-1)).abs()
    if cfg["loss"] == "logmse":
        return (diff ** 2).mean()
    log_q = diff * scale
    if cfg["loss"] == "qerror":
        return torch.exp(log_q.clamp(max=30.0)).mean()
    k = max(1, int(len(log_q) * cfg["tail_frac"]))
    return log_q.mean() + cfg["tail_weight"] * log_q.topk(k).values.mean()
