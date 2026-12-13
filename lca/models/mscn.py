"""MSCN baseline (Kipf et al., CIDR 2019).

Same architecture as SetConv in the original repository: a 2-layer MLP per set element,
masked mean pooling per set, then an output MLP with a sigmoid on the normalized log cardinality.
The only addition is an optional dropout before the last layer (default 0 = original model),
which the MC-dropout uncertainty experiments need.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(h, mask):
    return (h * mask).sum(1) / mask.sum(1).clamp(min=1)


class MSCN(nn.Module):
    def __init__(self, sample_feats, predicate_feats, join_feats, hid=256, dropout=0.0, **_):
        super().__init__()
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
        hs = F.relu(self.sample_mlp2(F.relu(self.sample_mlp1(samples))))
        hp = F.relu(self.predicate_mlp2(F.relu(self.predicate_mlp1(predicates))))
        hj = F.relu(self.join_mlp2(F.relu(self.join_mlp1(joins))))
        hid = torch.cat((masked_mean(hs, sample_mask), masked_mean(hp, predicate_mask),
                         masked_mean(hj, join_mask)), 1)
        hid = self.dropout(F.relu(self.out_mlp1(hid)))
        return torch.sigmoid(self.out_mlp2(hid))
