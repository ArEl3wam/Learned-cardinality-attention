"""Our contribution: MSCN with self-attention across the query's elements before pooling.

Every table (with its sample bitmap), predicate and join of one query becomes a token.
A learned type embedding marks which set a token came from. A Pre-LN Transformer encoder lets
the tokens attend to each other, so a predicate can take the joins and tables into account.
Tokens are then pooled per set — either with MSCN's masked mean (`pool="mean"`) or with
learned per-set attention pooling (`pool="attn"`), followed by the same output MLP.

Options (set them in experiments/experiments.toml):
  layers      number of Transformer encoder layers (default 1)
  heads       attention heads (default 4; must divide hid)
  dropout     dropout inside the encoder and before the last layer (default 0.1)
  scope       "all" = attention over all tokens of a query (default)
              "predicates" = attention only among predicates; tables and joins bypass attention
  norm_first  Pre-LN Transformer when True (default True; more stable for deeper encoders)
  pool        "mean" = masked mean per set as in MSCN (default)
              "attn" = learned attention pooling (PMA) per set, replacing mean pooling
  output_act  "sigmoid" (default, clamps to [min_val, max_val]) or "none" (unbounded log-space)
"""
import torch
import torch.nn as nn

from lca.models.mscn import masked_mean


def mlp(inp, hid):
    return nn.Sequential(nn.Linear(inp, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())


class AttentionPool(nn.Module):
    """Single-seed multi-head attention pooling (PMA) over a masked set of tokens."""

    def __init__(self, hid, heads, dropout=0.0):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, hid) * (hid ** -0.5))
        self.norm = nn.LayerNorm(hid)
        self.attn = nn.MultiheadAttention(hid, heads, dropout=dropout, batch_first=True)

    def forward(self, x, mask):
        q = self.seed.expand(x.size(0), -1, -1)
        key_padding_mask = (mask.squeeze(-1) == 0)
        out, _ = self.attn(q, self.norm(x), x, key_padding_mask=key_padding_mask, need_weights=False)
        return out.squeeze(1)


class AttentionMSCN(nn.Module):
    def __init__(self, sample_feats, predicate_feats, join_feats, hid=256, layers=1, heads=4,
                 dropout=0.1, scope="all", norm_first=True, pool="mean", output_act="sigmoid", **_):
        super().__init__()
        if scope not in ("all", "predicates"):
            raise ValueError("scope must be 'all' or 'predicates'")
        if pool not in ("mean", "attn"):
            raise ValueError("pool must be 'mean' or 'attn'")
        if output_act not in ("sigmoid", "none"):
            raise ValueError("output_act must be 'sigmoid' or 'none'")
        self.scope = scope
        self.pool = pool
        self.output_act = output_act
        self.sample_mlp = mlp(sample_feats, hid)
        self.predicate_mlp = mlp(predicate_feats, hid)
        self.join_mlp = mlp(join_feats, hid)
        self.type_emb = nn.Embedding(3, hid)  # 0 table, 1 predicate, 2 join
        layer = nn.TransformerEncoderLayer(hid, heads, dim_feedforward=hid * 2, dropout=dropout,
                                           batch_first=True, norm_first=norm_first)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        if pool == "attn":
            self.sample_pool = AttentionPool(hid, heads, dropout=dropout)
            self.predicate_pool = AttentionPool(hid, heads, dropout=dropout)
            self.join_pool = AttentionPool(hid, heads, dropout=dropout)
        self.out = nn.Sequential(nn.Linear(hid * 3, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))

    def _embed(self, samples, predicates, joins):
        hs = self.sample_mlp(samples) + self.type_emb.weight[0]
        hp = self.predicate_mlp(predicates) + self.type_emb.weight[1]
        hj = self.join_mlp(joins) + self.type_emb.weight[2]
        return hs, hp, hj

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        hs, hp, hj = self._embed(samples, predicates, joins)

        if self.scope == "predicates":
            hp = self.encoder(hp, src_key_padding_mask=(predicate_mask.squeeze(-1) == 0))
        else:
            h = torch.cat((hs, hp, hj), 1)
            mask = torch.cat((sample_mask, predicate_mask, join_mask), 1)  # [B, L, 1], 1 = real token
            h = self.encoder(h, src_key_padding_mask=(mask.squeeze(-1) == 0))
            ns, np_ = hs.shape[1], hp.shape[1]
            hs, hp, hj = h[:, :ns], h[:, ns:ns + np_], h[:, ns + np_:]

        if self.pool == "attn":
            ps = self.sample_pool(hs, sample_mask)
            pp = self.predicate_pool(hp, predicate_mask)
            pj = self.join_pool(hj, join_mask)
        else:
            ps = masked_mean(hs, sample_mask)
            pp = masked_mean(hp, predicate_mask)
            pj = masked_mean(hj, join_mask)

        hid = torch.cat((ps, pp, pj), 1)
        out = self.out(hid)
        return torch.sigmoid(out) if self.output_act == "sigmoid" else out

    @torch.no_grad()
    def extract_attention(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        """Return per-layer attention weight tensors [B, heads, L, L] for qualitative analysis."""
        hs, hp, hj = self._embed(samples, predicates, joins)
        if self.scope == "predicates":
            x = hp
            key_padding_mask = (predicate_mask.squeeze(-1) == 0)
        else:
            x = torch.cat((hs, hp, hj), 1)
            mask = torch.cat((sample_mask, predicate_mask, join_mask), 1)
            key_padding_mask = (mask.squeeze(-1) == 0)

        weights = []
        for layer in self.encoder.layers:
            if layer.norm_first:
                q = layer.norm1(x)
                attn_out, w = layer.self_attn(q, q, q, key_padding_mask=key_padding_mask,
                                              need_weights=True, average_attn_weights=False)
                x = x + layer.dropout1(attn_out)
                x = x + layer._ff_block(layer.norm2(x))
            else:
                attn_out, w = layer.self_attn(x, x, x, key_padding_mask=key_padding_mask,
                                              need_weights=True, average_attn_weights=False)
                x = layer.norm1(x + layer.dropout1(attn_out))
                x = layer.norm2(x + layer._ff_block(x))
            weights.append(w.cpu())
        return weights
