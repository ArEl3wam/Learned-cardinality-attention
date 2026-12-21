"""Run live predictions on labeled data and save the per-query and aggregate results."""
import argparse
import csv
import gzip
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common.config import DATASETS, EVALUATION, PACKED, ROOT
from common.data import bitmaps_for, read_queries
from evaluation.metrics import EvaluationMetrics, metrics, qerror
from inference.predict import Predictor, add_model_args, load_predictor


def query_index(dataset: str, path: Path) -> list[tuple[str, int]]:
    """Keep canonical IDs and the audited overlap flags attached to the correct queries."""
    with gzip.open(EVALUATION / "query_index.csv.gz", "rt") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == dataset]
    for row, line in zip(rows, path.read_bytes().splitlines(), strict=True):
        if row["row_hash"] != hashlib.sha256(line).hexdigest()[:16]:
            raise ValueError(f"Query order or contents changed in {path.name}")
    return [(r["query_id"], int(r["overlap"])) for r in rows]


def evaluate(predictor: Predictor, dataset: str, folder: Path) -> dict[str, EvaluationMetrics]:
    path = EVALUATION / (DATASETS[dataset] + ".csv")
    index = query_index(dataset, path)
    queries, labels = read_queries(path)
    zero = dataset == "independent_dev_zero"
    if not np.all(np.isfinite(labels)) or not np.all(labels == 0 if zero else labels > 0):
        raise ValueError("Expected separate labeled datasets for positive and zero results")
    bitmaps = bitmaps_for(path, queries, predictor.seed42)
    predictions = predictor.predict_batch(queries, bitmaps)
    full, clean = [], []
    with (folder / f"{dataset}.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "actual", "predicted", "shifted_qerror" if zero else "qerror", "overlap"])
        for (qid, overlap), actual, pred in zip(index, labels, predictions, strict=True):
            error = qerror(float(pred), int(actual))
            writer.writerow([qid, int(actual), pred, error, overlap])
            full.append(error)
            if not overlap:
                clean.append(error)
    return {"all": metrics(full), "overlap_excluded": metrics(clean)}


def run(predictor: Predictor, dataset: str, root: Path = ROOT / "results/runs") -> Path:
    compatible = tuple(DATASETS) if predictor.seed42 else PACKED
    if dataset != "all" and dataset not in compatible:
        raise ValueError(f"Compatible datasets are {', '.join(compatible)}")
    family = "seed42" if predictor.seed42 else "packed"
    seed = f"seed_{predictor.seed}" if predictor.seed is not None else "no_seed"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder = root / predictor.name / family / seed / stamp
    folder.mkdir(parents=True, exist_ok=False)
    results = {}
    for key in compatible if dataset == "all" else (dataset,):
        scores = evaluate(predictor, key, folder)
        metric = "shifted_qerror" if key == "independent_dev_zero" else "qerror"
        results[key] = {"metric": metric, **{mode: asdict(m) for mode, m in scores.items()}}
        print(key, metric, "overlap excluded", scores["overlap_excluded"])
    summary = dict(model=predictor.name, seed=predictor.seed, samples=family, datasets=results)
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    args = parser.parse_args()
    try:
        folder = run(load_predictor(args), args.dataset)
        print("Saved", folder)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
