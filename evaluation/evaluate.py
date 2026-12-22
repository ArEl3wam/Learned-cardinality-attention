"""Load a trained model, predict the evaluation queries and print the Q-error."""
import argparse

from common.config import DATASETS, EVALUATION
from common.data import bitmaps_for, read_queries
from evaluation.metrics import qerror, summarize
from inference.predict import Predictor, add_model_args, load_predictor


def evaluate(predictor: Predictor, dataset: str) -> tuple[int, dict[str, float]]:
    path = EVALUATION / (DATASETS[dataset] + ".csv")
    queries, actual = read_queries(path)
    bitmaps = bitmaps_for(path, queries, predictor.fixed_sample)
    predicted = predictor.predict_batch(queries, bitmaps)
    return len(queries), summarize(qerror(predicted, actual))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, "simple_stat"), required=True)
    parser.add_argument("--seed", type=int, default=1, help="Training seed")
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    predictor = load_predictor(parser, args)
    print(f"{args.model}  seed {args.seed}  Q-error, lower is better")
    print(f"{'dataset':10}{'queries':>8}" + "".join(f"{m:>12}" for m in ("mean", "median", "p90", "p95", "p99", "max")))
    for dataset in DATASETS if args.dataset == "all" else (args.dataset,):
        count, result = evaluate(predictor, dataset)
        print(f"{dataset:10}{count:8}" + "".join(f"{v:12,.2f}" for v in result.values()))


if __name__ == "__main__":
    main()
