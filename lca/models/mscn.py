"""MSCN baseline (Kipf et al., CIDR 2019)."""
import torch
import torch.nn as nn


def mlp(inp, hid, dropout=0.0):
    return nn.Sequential(nn.Linear(inp, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(dropout))


def masked_mean(h, mask):
    return (h * mask).sum(1) / mask.sum(1).clamp(min=1)


class MSCN(nn.Module):
    def __init__(self, sample_feats, predicate_feats, join_feats, hid=256, dropout=0.0,
                 output_act="sigmoid", **_):
        super().__init__()
        self.output_act = output_act
        self.sample_mlp = mlp(sample_feats, hid, dropout)
        self.predicate_mlp = mlp(predicate_feats, hid, dropout)
        self.join_mlp = mlp(join_feats, hid, dropout)
        self.out = nn.Sequential(nn.Linear(hid * 3, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        hid = torch.cat((
            masked_mean(self.sample_mlp(samples), sample_mask),
            masked_mean(self.predicate_mlp(predicates), predicate_mask),
            masked_mean(self.join_mlp(joins), join_mask),
        ), 1)
        out = self.out(hid)
        return torch.sigmoid(out) if self.output_act == "sigmoid" else out
