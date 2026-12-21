"""Predict counts with a trusted checkpoint or the deterministic statistical base."""
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from common.config import (BATCH, DATA, DATASETS, EVALUATION, FINAL, FINGERPRINT,
                           LOG_MAX, MODELS, PACKED, artifact_dir)
from common.data import (Bitmap, Cards, Normalizer, Query, QueryEncoder, Schema,
                         bitmaps_for, normalize, read_queries, statistics_batch)
from common.statistics import StatisticalEstimator, catalog
from models.factory import build_model
from models.mscn import MSCN


def decode(raw: np.ndarray, log_base: Cards | None = None) -> Cards:
    raw = np.asarray(raw, dtype=np.float64)
    if log_base is None:
        log_prediction = (raw * LOG_MAX).clip(-50, 50)
    else:
        # Adding the log correction multiplies the base by exp(raw).
        log_prediction = (np.maximum(log_base, 0) + raw).clip(0, 40)
    return np.exp(log_prediction).round().clip(min=1)


@torch.no_grad()
def predict_tensors(model: MSCN, inputs: tuple[Tensor, ...], log_base: Cards | None,
                    seed42: bool, batch_size: int = 512) -> Cards:
    model.eval()
    device = next(model.parameters()).device
    if seed42:
        batches = zip(*(x.split(batch_size) for x in inputs))
    else:
        # Match main's validation DataLoader, including its RNG consumption.
        batches = DataLoader(TensorDataset(*inputs), batch_size=BATCH)
    outputs = [model(*(x.to(device) for x in batch)).flatten().cpu() for batch in batches]
    return decode(torch.cat(outputs).numpy(), log_base)


@dataclass
class Predictor:
    name: str
    seed: int | None
    seed42: bool
    estimator: StatisticalEstimator
    model: MSCN | None = None
    encoder: QueryEncoder | None = None
    normalizer: Normalizer | None = None

    @classmethod
    def statistical(cls) -> "Predictor":
        return cls("simple_stat", None, True, StatisticalEstimator(catalog()[0]))

    @classmethod
    def from_checkpoint(cls, path: Path) -> "Predictor":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        name = ckpt.get("experiment")
        if name is None:  # Original main saved settings but no experiment ID.
            c = ckpt["config"]
            name = next((n for n, m in MODELS.items() if not m.correction
                         and c["model"] == ("attn" if m.attention else "mscn")
                         and c["hid"] == m.width and c["loss"] == m.loss
                         and c.get("shuffle", False) == m.stable
                         and (c.get("output_act", "sigmoid") == "sigmoid") == m.bounded), None)
        if name not in MODELS:
            raise ValueError("Unsupported checkpoint configuration")
        fingerprint = ckpt.get("sample_fingerprint")
        if fingerprint not in (None, FINGERPRINT) or (name == FINAL and not fingerprint):
            raise ValueError("Missing or incompatible sample fingerprint")
        if fingerprint and name not in (FINAL, "attn-stable"):
            raise ValueError("This model requires packed bitmaps")
        if ckpt.get("format_version") == 3 and ckpt["config"] != asdict(MODELS[name]):
            raise ValueError("Model settings do not match the selected experiment")
        # Older compact checkpoints can use the frozen training vocabulary.
        saved = ckpt.get("schema") or json.loads((DATA / "schema.json").read_text())
        schema = Schema(**{k: saved[k] for k in ("tables", "cols", "ops", "joins", "col_mm")})
        model = build_model(MODELS[name], schema)
        model.load_state_dict(ckpt["model_state"], strict=True)
        estimator = StatisticalEstimator(ckpt.get("table_sizes") or catalog()[0])
        return cls(name, ckpt.get("seed"), bool(fingerprint), estimator, model.eval(),
                   QueryEncoder(schema), ckpt.get("stat_context_normalizer"))

    def predict(self, query: Query, bitmap: Bitmap) -> float:
        return float(self.predict_batch([query], [bitmap])[0])

    def predict_batch(self, queries: list[Query], bitmaps: list[Bitmap]) -> Cards:
        if self.name == "simple_stat":
            return np.array([self.estimator.estimate(q.tables, b.sum(1).tolist()).cardinality
                             for q, b in zip(queries, bitmaps, strict=True)])
        if self.model is None or self.encoder is None:
            raise ValueError("Neural inference needs a checkpoint")
        inputs = self.encoder.encode(queries, bitmaps)
        log_base = None
        if self.name == FINAL:
            if self.normalizer is None:
                raise ValueError("Missing training normalization statistics")
            log_base, context = statistics_batch(queries, bitmaps, self.estimator)
            inputs += (normalize(context, self.normalizer),)
        return predict_tensors(self.model, inputs, log_base, self.seed42)


def add_model_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", choices=(*MODELS, "simple_stat"))
    group.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3))
    parser.add_argument("--seed42", action="store_true", help="Use the seed-42 attn-stable baseline")


def load_predictor(args: argparse.Namespace) -> Predictor:
    if args.seed42 and args.model != "attn-stable":
        raise ValueError("--seed42 only selects the research attn-stable baseline")
    if args.seed is not None and (args.checkpoint or args.model == "simple_stat"):
        raise ValueError("--seed selects a trained artifact by model name")
    if args.checkpoint:
        return Predictor.from_checkpoint(args.checkpoint)
    if args.model == "simple_stat":
        return Predictor.statistical()
    seed42 = args.seed42 or args.model == FINAL
    path = artifact_dir(args.model, args.seed or 1, seed42) / "model.pt"
    predictor = Predictor.from_checkpoint(path)
    if (predictor.name, predictor.seed, predictor.seed42) != (args.model, args.seed or 1, seed42):
        raise ValueError("Checkpoint metadata disagrees with the selected model or sample family")
    return predictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--queries", type=Path, help="Tokenized queries with optional labels")
    source.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--row", type=int, help="One-based row number")
    args = parser.parse_args()
    try:
        predictor = load_predictor(args)
        if not predictor.seed42 and args.dataset not in PACKED:
            parser.error("Packed models need a matching built-in dataset")
        path = args.queries or EVALUATION / (DATASETS[args.dataset] + ".csv")
        queries, _ = read_queries(path)
        bitmaps = bitmaps_for(path, queries, predictor.seed42)
        if args.row is not None:
            if not 1 <= args.row <= len(queries):
                parser.error("Row outside dataset")
            i = args.row - 1
            print("Table hits", dict(zip(queries[i].tables, bitmaps[i].sum(1).tolist())))
            print(f"Row {args.row}  prediction {predictor.predict(queries[i], bitmaps[i]):,.4f}")
        else:
            for i, value in enumerate(predictor.predict_batch(queries, bitmaps), 1):
                print(f"Row {i}  prediction {value:,.4f}")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
