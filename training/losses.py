"""Training targets and the three loss functions."""
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from common.config import LOG_MAX, LossType
from common.data import Cards


def targets(cards: Cards, log_base: Cards | None = None) -> Tensor:
    log_actual = np.log(np.maximum(cards, 1))
    if log_base is None:
        y = np.clip(log_actual / LOG_MAX, 0, 1)
    else:
        y = log_actual - np.maximum(log_base, 0)
    return torch.tensor(y, dtype=torch.float32)


def compute_loss(prediction: Tensor, target: Tensor, objective: LossType) -> Tensor:
    if objective == LossType.HUBER:
        return F.huber_loss(prediction, target, delta=1.0)
    if objective == LossType.LOG_MSE:
        return F.mse_loss(prediction, target)
    log_q = (prediction - target).abs() * LOG_MAX
    return log_q.clamp(max=30).exp().mean()
