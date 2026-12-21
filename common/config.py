"""One source of truth for the six neural experiments and their data."""
import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN_FILE = DATA / "training_data/train_100000.csv"
EVALUATION = DATA / "evaluation_data"
DATASETS = {
    "synthetic": "synthetic_in_distribution_5000",
    "scale": "scale_join_generalization_500",
    "job-light": "job_light_70",
    "independent_dev": "independent_dev_250",
    "independent_dev_zero": "independent_dev_zero_25",
}
PACKED = ("synthetic", "scale", "job-light")
TRAIN_SIZE = 90_000
TRAIN_MAX = 460_456_073
LOG_MAX = math.log(TRAIN_MAX)  # Minimum count is 1, so log_min is zero.
BATCH = 1024
FINAL = "attn-simple-residual"
NAME = "Attention-Based Cardinality Correction MSCN"
FINGERPRINT = "21221a1d017099d2fe8b800c86f1449f61b860ebc31d3ce045af484fe423b668"


class LossType(StrEnum):
    QERROR = "qerror"
    LOG_MSE = "logmse"
    HUBER = "huber"


@dataclass(frozen=True)
class ModelConfig:
    width: int = 256
    attention: bool = False
    bounded: bool = True
    loss: LossType = LossType.QERROR
    stable: bool = True
    correction: bool = False


MODELS = {
    "mscn": ModelConfig(stable=False),
    "mscn-matched": ModelConfig(width=368),
    "attn-stable": ModelConfig(attention=True),
    "mscn-unbounded": ModelConfig(bounded=False, loss=LossType.LOG_MSE),
    "attn-unbounded": ModelConfig(attention=True, bounded=False, loss=LossType.LOG_MSE),
    FINAL: ModelConfig(attention=True, bounded=False, loss=LossType.HUBER, correction=True),
}


def artifact_dir(name: str, seed: int, seed42: bool) -> Path:
    """The two attention baselines use different samples even at the same training seed."""
    family = "seed42" if seed42 else "packed"
    return ROOT / "artifacts" / name / family / f"seed_{seed}"
