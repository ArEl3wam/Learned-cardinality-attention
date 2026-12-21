"""Map the research configurations to their three architectures."""
from common.config import ModelConfig
from common.data import Schema
from models.attention_mscn import AttentionMSCN
from models.cardinality_correction_mscn import CardinalityCorrectionMSCN
from models.mscn import MSCN


def build_model(config: ModelConfig, schema: Schema) -> MSCN:
    if config.correction:
        return CardinalityCorrectionMSCN(schema.widths, config)
    if config.attention:
        return AttentionMSCN(schema.widths, config)
    return MSCN(schema.widths, config)
