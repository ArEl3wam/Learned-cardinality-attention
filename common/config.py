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
    "synthetic": "synthetic_in_distribution_5000",
    "scale": "scale_join_generalization_319",
    "job-light": "job_light_60",
}
TRAIN_SIZE = 90_000  # The last 10,000 rows of the training file are the validation set.
TRAIN_MAX = 460_456_073
LOG_MAX = math.log(TRAIN_MAX)  # Minimum count is 1, so log_min is zero.
BATCH = 1024


class LossType(StrEnum):
    QERROR = "qerror"
    LOG_MSE = "logmse"
    HUBER = "huber"


@dataclass(frozen=True)
class ModelConfig:
    width: int = 256
    attention: bool = False
    bounded: bool = True      # True: sigmoid output. False: linear output.
    loss: LossType = LossType.QERROR
    stable: bool = True       # False only for the original MSCN training recipe.
    correction: bool = False  # Predict the log factor on top of the statistical formula.


MODELS = {
    # Predict the row count.
    "mscn": ModelConfig(stable=False),
    "mscn-stable": ModelConfig(),
    "mscn-matched": ModelConfig(width=368),
    "attn-stable": ModelConfig(attention=True),
    "mscn-unbounded": ModelConfig(bounded=False, loss=LossType.LOG_MSE),
    "attn-unbounded": ModelConfig(attention=True, bounded=False, loss=LossType.LOG_MSE),
    # Learn the correction.
    "attn-simple-residual": ModelConfig(attention=True, bounded=False, loss=LossType.HUBER, correction=True),
    "mscn-simple-residual": ModelConfig(bounded=False, loss=LossType.HUBER, correction=True),
    "mscn-matched-simple-residual": ModelConfig(width=368, bounded=False, loss=LossType.HUBER, correction=True),
}


def uses_fixed_sample(name: str, requested: bool = False) -> bool:
    """Correction models always read data/samples.npz. Other models read it only on request."""
    return requested or name == "simple_stat" or MODELS[name].correction


def artifact_dir(name: str, seed: int, fixed_sample: bool) -> Path:
    return ROOT / "artifacts" / name / ("fixed_sample" if fixed_sample else "original_sample") / f"seed_{seed}"
