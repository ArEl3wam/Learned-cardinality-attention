"""Attention-Based Cardinality Correction MSCN predicts a natural-log multiplier."""
import torch
from torch import Tensor, nn

from common.config import ModelConfig
from models.attention_mscn import AttentionMSCN


class CardinalityCorrectionMSCN(AttentionMSCN):
    def __init__(self, widths: tuple[int, int, int], config: ModelConfig) -> None:
        super().__init__(widths, config)
        nn.init.zeros_(self.out[-1].bias)

    def build_context(self, width: int) -> int:
        pooled_width = super().build_context(width)
        self.stat_mlp = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        return pooled_width + 32

    def forward(self, samples: Tensor, predicates: Tensor, joins: Tensor,
                sample_mask: Tensor, predicate_mask: Tensor, join_mask: Tensor,
                stats: Tensor | None = None) -> Tensor:
        if stats is None:
            raise ValueError("Correction needs five normalized statistical features")
        tokens = self.encode_tokens(samples, predicates, joins)
        pooled = self.pool_tokens(tokens, (sample_mask, predicate_mask, join_mask))
        # 3 x 256 pooled values plus 32 statistical features give 800 head inputs.
        return self.out(torch.cat((pooled, self.stat_mlp(stats)), dim=1))
