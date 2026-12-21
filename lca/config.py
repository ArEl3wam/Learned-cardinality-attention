"""Repository experiment IDs are stable, even when the paper uses a shorter label."""
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SIZE = 90_000
TRAIN_MAX = 460_456_073
FINAL = "attn-simple-residual"
NAME = "Attention-Based Cardinality Correction MSCN"
WORKLOADS = ("synthetic", "scale", "job-light", "independent_dev", "independent_dev_zero")


class Experiment(NamedTuple):
    width: int
    attention: bool
    loss: str
    bounded: bool
    stable: bool = True

    @property
    def correction(self):
        return self.loss == "huber"


EXPERIMENTS = {
    "mscn":            Experiment(256, False, "qerror", True, stable=False),
    "mscn-matched":    Experiment(368, False, "qerror", True),
    "attn-stable":     Experiment(256, True,  "qerror", True),
    "mscn-unbounded":  Experiment(256, False, "logmse", False),
    "attn-unbounded":  Experiment(256, True,  "logmse", False),
    FINAL:             Experiment(256, True,  "huber",  False),
    # Matched-loss controls for the sigmoid question.
    "mscn-logmse":     Experiment(256, False, "logmse", True),
    "attn-logmse":     Experiment(256, True,  "logmse", True),
}
