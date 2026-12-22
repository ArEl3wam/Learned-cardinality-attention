"""Learn the correction of a simple formula, with or without attention."""
import torch
from torch import Tensor, nn

from common.config import ModelConfig
from models.attention_mscn import AttentionMSCN
from models.mscn import MSCN


class Correction:
    """Adds the five statistical inputs and predicts the natural log of a factor."""

    def __init__(self, widths: tuple[int, int, int], config: ModelConfig) -> None:
        super().__init__(widths, config)
        nn.init.zeros_(self.out[-1].bias)

    def build_context(self, width: int) -> int:
        pooled_width = super().build_context(width)
        self.stat_mlp = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        return pooled_width + 32

    def forward(self, samples: Tensor, predicates: Tensor, joins: Tensor,
                sample_mask: Tensor, predicate_mask: Tensor, join_mask: Tensor, stats: Tensor) -> Tensor:
        tokens = self.encode_tokens(samples, predicates, joins)
        pooled = self.pool_tokens(tokens, (sample_mask, predicate_mask, join_mask))
        # Three pooled vectors plus 32 statistical features enter the output head.
        return self.out(torch.cat((pooled, self.stat_mlp(stats)), dim=1))


class CorrectionMSCN(Correction, MSCN):
    """MSCN + correction. Width 368 gives the equal-sized version."""


class AttentionCorrectionMSCN(Correction, AttentionMSCN):
    """Attention + correction."""
