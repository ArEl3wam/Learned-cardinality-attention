"""Pick the model class for a configuration."""
from common.config import ModelConfig
from common.data import Schema
from models.attention_mscn import AttentionMSCN
from models.cardinality_correction_mscn import AttentionCorrectionMSCN, CorrectionMSCN
from models.mscn import MSCN


def build_model(config: ModelConfig, schema: Schema) -> MSCN:
    if config.correction:
        model = AttentionCorrectionMSCN if config.attention else CorrectionMSCN
    else:
        model = AttentionMSCN if config.attention else MSCN
    return model(schema.widths, config)
