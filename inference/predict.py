"""Load a trained model and predict row counts."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from common.config import BATCH, DATASETS, EVALUATION, LOG_MAX, MODELS, artifact_dir, uses_fixed_sample
from common.data import (Bitmap, Cards, Normalizer, Query, QueryEncoder, Schema,
                         bitmaps_for, normalize, read_queries, statistics_batch)
from common.statistics import StatisticalEstimator, catalog
from models.factory import build_model
from models.mscn import MSCN


def decode(raw: np.ndarray, log_base: Cards | None = None) -> Cards:
    """Turn the network output into a row count."""
    raw = np.asarray(raw, dtype=np.float64)
    if log_base is None:
        log_prediction = (raw * LOG_MAX).clip(-50, 50)
    else:
        # Adding the log correction multiplies the formula's guess by exp(raw).
        log_prediction = (log_base + raw).clip(0, 40)
    return np.exp(log_prediction).round().clip(min=1)


@torch.no_grad()
def predict_tensors(model: MSCN, inputs: tuple[Tensor, ...], log_base: Cards | None,
                    fixed_sample: bool) -> Cards:
    model.eval()
    device = next(model.parameters()).device
    if fixed_sample:
        batches = zip(*(x.split(BATCH) for x in inputs))
    else:
        # Keep the DataLoader of the original runs. It also consumes random numbers.
        batches = DataLoader(TensorDataset(*inputs), batch_size=BATCH)
    outputs = [model(*(x.to(device) for x in batch)).flatten().cpu() for batch in batches]
    return decode(torch.cat(outputs).numpy(), log_base)


@dataclass
class Predictor:
    """The statistical formula alone, or a trained network with its preprocessing."""
    fixed_sample: bool
    estimator: StatisticalEstimator
    model: MSCN | None = None
    encoder: QueryEncoder | None = None
    normalizer: Normalizer | None = None  # Only correction models have one.

    @classmethod
    def from_checkpoint(cls, path: Path) -> "Predictor":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        schema = Schema(**saved["schema"])
        model = build_model(MODELS[saved["name"]], schema)
        model.load_state_dict(saved["model_state"])
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        return cls(saved["fixed_sample"], StatisticalEstimator(saved["table_sizes"]), model,
                   QueryEncoder(schema), saved["normalizer"])

    def predict_batch(self, queries: list[Query], bitmaps: list[Bitmap]) -> Cards:
        if self.model is None:
            return np.exp(statistics_batch(queries, bitmaps, self.estimator)[0])
        inputs, log_base = self.encoder.encode(queries, bitmaps), None
        if self.normalizer:
            log_base, context = statistics_batch(queries, bitmaps, self.estimator)
            inputs += (normalize(context, self.normalizer),)
        return predict_tensors(self.model, inputs, log_base, self.fixed_sample)


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", choices=(*MODELS, "simple_stat"), required=True)
    parser.add_argument("--seed", type=int, default=1, help="Training seed")
    parser.add_argument("--fixed-sample", action="store_true",
                        help="Load the version trained on data/samples.npz (always on for correction models)")


def load_predictor(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Predictor:
    if args.model == "simple_stat":
        return Predictor(True, StatisticalEstimator(catalog()[0]))
    path = artifact_dir(args.model, args.seed, uses_fixed_sample(args.model, args.fixed_sample)) / "model.pt"
    if not path.exists():
        parser.error(f"{path} does not exist. Train the model first with training.train")
    return Predictor.from_checkpoint(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--row", type=int, help="Show only this query (first query is 1)")
    args = parser.parse_args()
    predictor = load_predictor(parser, args)
    path = EVALUATION / (DATASETS[args.dataset] + ".csv")
    queries, actual = read_queries(path)
    predicted = predictor.predict_batch(queries, bitmaps_for(path, queries, predictor.fixed_sample))
    if args.row is not None and not 1 <= args.row <= len(queries):
        parser.error(f"--row must be between 1 and {len(queries)}")
    for i in range(len(queries)) if args.row is None else [args.row - 1]:
        print(f"query {i + 1:5}   predicted {predicted[i]:20,.0f}   actual {actual[i]:20,.0f}")


if __name__ == "__main__":
    main()
