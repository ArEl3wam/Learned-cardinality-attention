"""Model registry. To add a model: write a module in this folder, then add it to MODELS."""
from lca.models.attention import AttentionMSCN
from lca.models.mscn import MSCN

MODELS = {
    "mscn": MSCN,
    "attn": AttentionMSCN,
}


def build_model(name, sample_feats, predicate_feats, join_feats, **options):
    if name not in MODELS:
        raise ValueError("Unknown model '{}'. Known: {}".format(name, ", ".join(MODELS)))
    return MODELS[name](sample_feats, predicate_feats, join_feats, **options)
