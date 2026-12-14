"""MSCN baseline (Kipf et al., CIDR 2019).

Same architecture as SetConv in the original repository: a 2-layer MLP per set element,
masked mean pooling per set, then an output MLP on the normalized log cardinality.

Additions over the original SetConv (all off by default so `mscn` reproduces the paper exactly):
  dropout     optional dropout applied after each set MLP and before the final layer (default 0.0)
  output_act  "sigmoid" (default, clamps to [min_val, max_val]) or "none" (unbounded log-space)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(h, mask):
    return (h * mask).sum(1) / mask.sum(1).clamp(min=1)


class MSCN(nn.Module):
    def __init__(self, sample_feats, predicate_feats, join_feats, hid=256, dropout=0.0,
                 output_act="sigmoid", **_):
        super().__init__()
        if output_act not in ("sigmoid", "none"):
            raise ValueError("output_act must be 'sigmoid' or 'none'")
        self.output_act = output_act
        self.sample_mlp1 = nn.Linear(sample_feats, hid)
        self.sample_mlp2 = nn.Linear(hid, hid)
        self.predicate_mlp1 = nn.Linear(predicate_feats, hid)
        self.predicate_mlp2 = nn.Linear(hid, hid)
        self.join_mlp1 = nn.Linear(join_feats, hid)
        self.join_mlp2 = nn.Linear(hid, hid)
        self.out_mlp1 = nn.Linear(hid * 3, hid)
        self.out_mlp2 = nn.Linear(hid, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        hs = self.dropout(F.relu(self.sample_mlp2(F.relu(self.sample_mlp1(samples)))))
        hp = self.dropout(F.relu(self.predicate_mlp2(F.relu(self.predicate_mlp1(predicates)))))
        hj = self.dropout(F.relu(self.join_mlp2(F.relu(self.join_mlp1(joins)))))
        hid = torch.cat((masked_mean(hs, sample_mask), masked_mean(hp, predicate_mask),
                         masked_mean(hj, join_mask)), 1)
        hid = self.dropout(F.relu(self.out_mlp1(hid)))
        out = self.out_mlp2(hid)
        return torch.sigmoid(out) if self.output_act == "sigmoid" else out
