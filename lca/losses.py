"""Training losses. Predictions and targets are normalized log cardinalities in [0, 1].

  qerror  mean q-error, as in MSCN (default)
  logmse  mean squared error in normalized log space (a smoother, more standard regression loss)
  tail    mean q-error + tail_weight * mean of the worst tail_frac q-errors in the batch
          (side idea: train directly for the tail percentiles that the paper reports)
"""
import torch


def unnormalize(vals, min_val, max_val):
    return torch.exp(vals * (max_val - min_val) + min_val)


def batch_qerror(preds, targets, min_val, max_val):
    p = unnormalize(preds.view(-1), min_val, max_val)
    t = unnormalize(targets.view(-1), min_val, max_val)
    return torch.max(p / t, t / p)


def make_loss(name="qerror", tail_frac=0.1, tail_weight=1.0, **_):
    def qerror(preds, targets, min_val, max_val):
        return batch_qerror(preds, targets, min_val, max_val).mean()

    def logmse(preds, targets, min_val, max_val):
        return ((preds.view(-1) - targets.view(-1)) ** 2).mean()

    def tail(preds, targets, min_val, max_val):
        q = batch_qerror(preds, targets, min_val, max_val)
        k = max(1, int(len(q) * tail_frac))
        return q.mean() + tail_weight * torch.topk(q, k).values.mean()

    losses = {"qerror": qerror, "logmse": logmse, "tail": tail}
    if name not in losses:
        raise ValueError("Unknown loss '{}'. Known: {}".format(name, ", ".join(losses)))
    return losses[name]
