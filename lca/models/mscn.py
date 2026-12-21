"""Shared MSCN. The final variant learns a log correction with self-attention."""
import torch
from torch import nn


def mlp(inp, hid, dropout=0.0):
    return nn.Sequential(nn.Linear(inp, hid), nn.ReLU(), nn.Linear(hid, hid),
                         nn.ReLU(), nn.Dropout(dropout))


def masked_mean(h, mask):
    return (h * mask).sum(1) / mask.sum(1).clamp(min=1)


class MSCN(nn.Module):
    def __init__(self, sample_feats, predicate_feats, join_feats, cfg):
        super().__init__()
        hid = cfg.width
        self.bounded = cfg.bounded
        dropout = 0.1 if cfg.stable and not cfg.attention else 0.0
        self.sample_mlp = mlp(sample_feats, hid, dropout)
        self.predicate_mlp = mlp(predicate_feats, hid, dropout)
        self.join_mlp = mlp(join_feats, hid, dropout)

        self.encoder = None
        if cfg.attention:
            self.type_emb = nn.Embedding(3, hid)
            layer = nn.TransformerEncoderLayer(hid, 4, dim_feedforward=2 * hid,
                                               dropout=0.1, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)

        self.stat_mlp = None
        out_in = 3 * hid
        if cfg.correction:
            self.stat_mlp = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
            out_in += 32
        self.out = nn.Sequential(nn.Linear(out_in, hid), nn.ReLU(), nn.Dropout(0.1 if cfg.stable else 0.0),
                                 nn.Linear(hid, 1))
        if cfg.correction:
            nn.init.zeros_(self.out[-1].bias)

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask, stats=None):
        tokens = [self.sample_mlp(samples), self.predicate_mlp(predicates), self.join_mlp(joins)]
        masks = [sample_mask, predicate_mask, join_mask]
        if self.encoder is not None:
            # Self-attention across all real tokens, then return to the three original sets.
            tagged = [h + self.type_emb.weight[i] for i, h in enumerate(tokens)]
            padding = torch.cat(masks, 1).squeeze(-1) == 0
            hidden = self.encoder(torch.cat(tagged, 1), src_key_padding_mask=padding)
            tokens = hidden.split([h.size(1) for h in tokens], dim=1)

        pooled = [masked_mean(h, m) for h, m in zip(tokens, masks)]
        if self.stat_mlp is not None:
            pooled.append(self.stat_mlp(stats))
        raw = self.out(torch.cat(pooled, 1))
        return torch.sigmoid(raw) if self.bounded else raw
