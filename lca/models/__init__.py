"""Model registry."""
from lca.models.attention import AttentionMSCN
from lca.models.mscn import MSCN

MODELS = {"mscn": MSCN, "attn": AttentionMSCN}


def build_model(feats, cfg):
    return MODELS[cfg["model"]](*feats, **cfg)
