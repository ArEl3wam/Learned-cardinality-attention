"""MSCN with cross-element Transformer self-attention before per-set pooling."""
import torch
import torch.nn as nn

from lca.models.mscn import masked_mean, mlp


class AttentionPool(nn.Module):
    """Single-seed multi-head attention pooling (PMA) over a masked set."""

    def __init__(self, hid, heads, dropout=0.0):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, hid) * (hid ** -0.5))
        self.norm = nn.LayerNorm(hid)
        self.attn = nn.MultiheadAttention(hid, heads, dropout=dropout, batch_first=True)

    def forward(self, x, mask):
        q = self.seed.expand(x.size(0), -1, -1)
        out, _ = self.attn(q, self.norm(x), x, key_padding_mask=(mask.squeeze(-1) == 0), need_weights=False)
        return out.squeeze(1)


class AttentionMSCN(nn.Module):
    def __init__(self, sample_feats, predicate_feats, join_feats, hid=256, layers=1, heads=4,
                 dropout=0.1, scope="all", pool="mean", output_act="sigmoid", **_):
        super().__init__()
        self.scope = scope
        self.pool = pool
        self.output_act = output_act
        self.sample_mlp = mlp(sample_feats, hid)
        self.predicate_mlp = mlp(predicate_feats, hid)
        self.join_mlp = mlp(join_feats, hid)
        self.type_emb = nn.Embedding(3, hid)  # 0: table, 1: predicate, 2: join
        layer = nn.TransformerEncoderLayer(hid, heads, dim_feedforward=hid * 2, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        if pool == "attn":
            self.sample_pool = AttentionPool(hid, heads, dropout)
            self.predicate_pool = AttentionPool(hid, heads, dropout)
            self.join_pool = AttentionPool(hid, heads, dropout)
        self.out = nn.Sequential(nn.Linear(hid * 3, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))

    def _encode_tokens(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        hs = self.sample_mlp(samples) + self.type_emb.weight[0]
        hp = self.predicate_mlp(predicates) + self.type_emb.weight[1]
        hj = self.join_mlp(joins) + self.type_emb.weight[2]
        if self.scope == "predicates":
            return (hs, hp, hj), hp, (predicate_mask.squeeze(-1) == 0)
        x = torch.cat((hs, hp, hj), 1)
        mask = torch.cat((sample_mask, predicate_mask, join_mask), 1)
        return (hs, hp, hj), x, (mask.squeeze(-1) == 0)

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        (hs, hp, hj), x, pad_mask = self._encode_tokens(
            samples, predicates, joins, sample_mask, predicate_mask, join_mask
        )
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        if self.scope == "predicates":
            hp = x
        else:
            ns, np_ = hs.shape[1], hp.shape[1]
            hs, hp, hj = x[:, :ns], x[:, ns:ns + np_], x[:, ns + np_:]

        pools = (self.sample_pool, self.predicate_pool, self.join_pool) if self.pool == "attn" else (masked_mean,) * 3
        pooled = [fn(h, m) for fn, h, m in zip(pools, (hs, hp, hj), (sample_mask, predicate_mask, join_mask))]
        out = self.out(torch.cat(pooled, 1))
        return torch.sigmoid(out) if self.output_act == "sigmoid" else out

    @torch.no_grad()
    def extract_attention(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        """Return per-layer attention weights [B, heads, L, L]."""
        _, x, pad_mask = self._encode_tokens(samples, predicates, joins, sample_mask, predicate_mask, join_mask)
        weights = []
        for layer in self.encoder.layers:
            q = layer.norm1(x)
            attn_out, w = layer.self_attn(q, q, q, key_padding_mask=pad_mask,
                                          need_weights=True, average_attn_weights=False)
            x = x + layer.dropout1(attn_out)
            x = x + layer._ff_block(layer.norm2(x))
            weights.append(w.cpu())
        return weights
