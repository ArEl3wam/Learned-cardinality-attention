"""Our contribution: MSCN with self-attention across the query's elements before pooling.

Every table (with its sample bitmap), predicate and join of one query becomes a token.
A learned type embedding marks which set a token came from. A Transformer encoder lets
the tokens attend to each other, so a predicate can take the joins and tables into account.
Pooling is then the same masked mean per set as in MSCN, followed by the same output MLP.
Inputs, outputs and training are identical to MSCN, so any difference comes from attention.

Options (set them in experiments/experiments.toml):
  layers   number of Transformer encoder layers (default 1)
  heads    attention heads (default 4; must divide hid)
  dropout  dropout inside the encoder and before the last layer (default 0.1)
  scope    "all" = attention over all tokens of a query (default)
           "predicates" = attention only among predicates; tables and joins are pooled as in MSCN
"""
import torch
import torch.nn as nn

from lca.models.mscn import masked_mean


def mlp(inp, hid):
    return nn.Sequential(nn.Linear(inp, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())


class AttentionMSCN(nn.Module):
    def __init__(self, sample_feats, predicate_feats, join_feats, hid=256, layers=1, heads=4,
                 dropout=0.1, scope="all", **_):
        super().__init__()
        if scope not in ("all", "predicates"):
            raise ValueError("scope must be 'all' or 'predicates'")
        self.scope = scope
        self.sample_mlp = mlp(sample_feats, hid)
        self.predicate_mlp = mlp(predicate_feats, hid)
        self.join_mlp = mlp(join_feats, hid)
        self.type_emb = nn.Embedding(3, hid)  # 0 table, 1 predicate, 2 join
        layer = nn.TransformerEncoderLayer(hid, heads, dim_feedforward=hid * 2, dropout=dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.Linear(hid * 3, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        hs = self.sample_mlp(samples) + self.type_emb.weight[0]
        hp = self.predicate_mlp(predicates) + self.type_emb.weight[1]
        hj = self.join_mlp(joins) + self.type_emb.weight[2]

        if self.scope == "predicates":
            hp = self.encoder(hp, src_key_padding_mask=(predicate_mask.squeeze(-1) == 0))
        else:
            h = torch.cat((hs, hp, hj), 1)
            mask = torch.cat((sample_mask, predicate_mask, join_mask), 1)  # [B, L, 1], 1 = real token
            h = self.encoder(h, src_key_padding_mask=(mask.squeeze(-1) == 0))
            ns, np_ = hs.shape[1], hp.shape[1]
            hs, hp, hj = h[:, :ns], h[:, ns:ns + np_], h[:, ns + np_:]

        hid = torch.cat((masked_mean(hs, sample_mask), masked_mean(hp, predicate_mask),
                         masked_mean(hj, join_mask)), 1)
        return torch.sigmoid(self.out(hid))
