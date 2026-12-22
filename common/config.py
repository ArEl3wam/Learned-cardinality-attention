"""All models, datasets and paths of the project."""
import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN_FILE = DATA / "training_data/train_100000.csv"
EVALUATION = DATA / "evaluation_data"
DATASETS = {
    "synthetic": "synthetic_5000",
    "scale": "scale_319",
    "job-light": "job_light_60",
}
TRAIN_SIZE = 90_000  # The last 10,000 rows of the training file are the validation set.
TRAIN_MAX = 460_456_073
LOG_MAX = math.log(TRAIN_MAX)  # Minimum count is 1, so log_min is zero.
BATCH = 1024


class LossType(StrEnum):
    QERROR = "qerror" # original MSCN loss
    HUBER = "huber" # used for correction estimation


@dataclass(frozen=True)
class ModelConfig:
    width: int
    attention: bool
    bounded: bool      # True: sigmoid output. False: linear output.
    loss: LossType
    stable: bool       # False only for the original MSCN training recipe.
    correction: bool  # Predict the log factor on top of the statistical formula.


MODELS = {
    "mscn": ModelConfig(width= 256, attention = False, bounded=True, loss=LossType.QERROR, stable=False, correction=False),
    "mscn-stable": ModelConfig(width=256, attention=False, bounded=True, loss=LossType.QERROR, stable=True, correction=False),
    "mscn-matched": ModelConfig(width=368, attention=False, bounded=True, loss=LossType.QERROR, stable=False, correction=False),
    "attn-stable": ModelConfig(width=256, attention=True, bounded=True, loss=LossType.QERROR, stable=True, correction=False),
    "mscn-unbounded": ModelConfig(width=256, attention=False, bounded=False, loss=LossType.QERROR, stable=False, correction=False),
    "attn-unbounded": ModelConfig(width=256, attention=True, bounded=False, loss=LossType.QERROR, stable=False, correction=False),
    "attn-correction": ModelConfig(width=256, attention=True, bounded=False, loss=LossType.HUBER, stable=False, correction=True),
    "mscn-correction": ModelConfig(width=256, attention=False, bounded=False, loss=LossType.HUBER, stable=False, correction=True),
    "mscn-matched-correction": ModelConfig(width=368, attention=False, bounded=False, loss=LossType.HUBER, stable=False, correction=True),
}

def artifact_dir(name: str, seed: int) -> Path:
    return ROOT / "artifacts" / name / f"seed_{seed}"
