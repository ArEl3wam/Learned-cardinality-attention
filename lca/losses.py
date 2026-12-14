"""Training losses. Predictions and targets are normalized log cardinalities (in [0, 1] with sigmoid).

  qerror  mean q-error, as in MSCN (default)
  logmse  mean squared error in normalized log space (a smoother, standard regression loss)
  tail    CVaR tail loss in log-q-error space: mean(|log p - log t|) + tail_weight * mean of the
          worst tail_frac log q-errors in the batch (convex, well-conditioned surrogate for tail
          percentiles without exponential gradient explosion)
"""
import torch


def batch_log_qerror(preds, targets, min_val, max_val):
    return torch.abs(preds.view(-1) - targets.view(-1)) * (max_val - min_val)


def batch_qerror(preds, targets, min_val, max_val):
    # Exact identity: max(p/t, t/p) = exp(|log p - log t|), avoiding exp overflow on large targets.
    return torch.exp(batch_log_qerror(preds, targets, min_val, max_val).clamp(max=30.0))


def make_loss(name="qerror", tail_frac=0.1, tail_weight=1.0, **_):
    def qerror(preds, targets, min_val, max_val):
        return batch_qerror(preds, targets, min_val, max_val).mean()

    def logmse(preds, targets, min_val, max_val):
        return ((preds.view(-1) - targets.view(-1)) ** 2).mean()

    def tail(preds, targets, min_val, max_val):
        log_q = batch_log_qerror(preds, targets, min_val, max_val)
        k = max(1, int(len(log_q) * tail_frac))
        return log_q.mean() + tail_weight * torch.topk(log_q, k).values.mean()

    losses = {"qerror": qerror, "logmse": logmse, "tail": tail}
    if name not in losses:
        raise ValueError("Unknown loss '{}'. Known: {}".format(name, ", ".join(losses)))
    return losses[name]
