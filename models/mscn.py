"""Original MSCN with independent table, predicate and join encoders."""
import torch
from torch import Tensor, nn

from common.config import ModelConfig

TokenSets = tuple[Tensor, Tensor, Tensor]


def mlp(inputs: int, width: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width),
                         nn.ReLU(), nn.Dropout(dropout))


def masked_mean(tokens: Tensor, mask: Tensor) -> Tensor:
    return (tokens * mask).sum(1) / mask.sum(1).clamp(min=1)


class MSCN(nn.Module):
    def __init__(self, widths: tuple[int, int, int], config: ModelConfig) -> None:
        super().__init__()
        h = config.width
        self.bounded = config.bounded
        dropout = 0.1 if config.stable and not config.attention else 0.0
        self.sample_mlp = mlp(widths[0], h, dropout)
        self.predicate_mlp = mlp(widths[1], h, dropout)
        self.join_mlp = mlp(widths[2], h, dropout)

        # Build optional layers before the single output head, in the original RNG order.
        head_width = self.build_context(h)
        self.out = nn.Sequential(nn.Linear(head_width, h), nn.ReLU(),
                                 nn.Dropout(0.1 if config.stable else 0.0), nn.Linear(h, 1))

    def build_context(self, width: int) -> int:
        return 3 * width

    def encode_tokens(self, samples: Tensor, predicates: Tensor, joins: Tensor) -> TokenSets:
        return self.sample_mlp(samples), self.predicate_mlp(predicates), self.join_mlp(joins)

    def pool_tokens(self, tokens: TokenSets, masks: TokenSets) -> Tensor:
        return torch.cat([masked_mean(t, m) for t, m in zip(tokens, masks)], dim=1)

    def forward(self, samples: Tensor, predicates: Tensor, joins: Tensor,
                sample_mask: Tensor, predicate_mask: Tensor, join_mask: Tensor) -> Tensor:
        tokens = self.encode_tokens(samples, predicates, joins)
        pooled = self.pool_tokens(tokens, (sample_mask, predicate_mask, join_mask))
        raw = self.out(pooled)
        return torch.sigmoid(raw) if self.bounded else raw
