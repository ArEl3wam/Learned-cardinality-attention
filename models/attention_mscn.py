"""Let all real tokens interact before the three original masked means."""
import torch
from torch import Tensor, nn

from models.mscn import MSCN, TokenSets


class AttentionMSCN(MSCN):
    def build_context(self, width: int) -> int:
        self.type_emb = nn.Embedding(3, width)
        layer = nn.TransformerEncoderLayer(width, 4, dim_feedforward=2 * width,
                                           dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        return super().build_context(width)

    def pool_tokens(self, tokens: TokenSets, masks: TokenSets) -> Tensor:
        tagged = [t + self.type_emb.weight[i] for i, t in enumerate(tokens)]
        padding = torch.cat(masks, dim=1).squeeze(-1) == 0
        hidden = self.encoder(torch.cat(tagged, dim=1), src_key_padding_mask=padding)
        # Restore the table, predicate and join sets after attention.
        t, p, j = hidden.split([x.size(1) for x in tokens], dim=1)
        return super().pool_tokens((t, p, j), masks)
