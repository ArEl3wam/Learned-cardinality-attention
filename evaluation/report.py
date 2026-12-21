"""Offline report from the frozen archives or one live evaluation directory."""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import fmean

from common.config import DATASETS, FINAL, MODELS, NAME, PACKED, ROOT, TRAIN_MAX
from common.statistics import StatisticalEstimator, catalog
from evaluation.metrics import EvaluationMetrics, metrics, qerror

COMPARISON = ("attn-stable", "simple_stat", FINAL)
Record = dict[str, str]


def records(name: str) -> Iterator[Record]:
    with gzip.open(ROOT / "results/archived" / (name + ".csv.gz"), "rt") as f:
        yield from csv.DictReader(f)


def branch16() -> Iterator[tuple[Record, list[int], tuple[float, float, float], list[float]]]:
    estimator = StatisticalEstimator(catalog()[0])
    for row in records("branch16"):
        hits = list(map(int, row["hits"].split(",")))
        base = estimator.estimate(row["tables"].split(","), hits).cardinality
        if abs(base - float(row["simple_stat"])) > 0.000051:
            raise ValueError("Statistical estimate mismatch for " + row["query_id"])
        predictions = (float(row["attn-stable"]), base, float(row[FINAL]))
        # The archive rounded individual Q-errors before aggregation.
        errors = [round(qerror(p, int(row["actual"])), 4) for p in predictions]
        yield row, hits, predictions, errors


def main_results(clean_ids: set[str]) -> None:
    groups: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    above: dict[tuple[str, str], int] = defaultdict(int)
    for row in records("main"):
        if row["query_id"] in clean_ids:
            model, dataset = row["model"], row["workload"]
            groups[model, dataset, row["seed"]].append(float(row["qerror"]))
            above[model, dataset] += float(row["pred_log"]) > math.log(TRAIN_MAX)
    print("MAIN | packed bitmaps | mean of three seed P95s, overlaps excluded")
    print("Model                    Synthetic       Scale   JOB-light    predictions above max")
    for name in MODELS:
        if name == FINAL:
            continue
        cells = [fmean(metrics(groups[name, w, s]).p95 for s in ("1", "2", "3")) for w in PACKED]
        print(f"{name:22}", *(f"{v:11.2f}" for v in cells), "   ",
              "/".join(str(above[name, w]) for w in PACKED))


def show(label: str, m: EvaluationMetrics) -> None:
    print(f"{label:23} {m.n:6d} {m.median:10.2f} {m.geo_mean:10.2f}"
          f" {m.p95:11.2f} {m.p99:11.2f} {m.maximum:11.2f}")


def archived_report() -> None:
    clean_ids: set[str] = set()
    groups: dict[str, list[list[float]]] = defaultdict(list)
    crossings: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for row, hits, preds, errors in branch16():
        if int(row["overlap"]):
            continue
        clean_ids.add(row["query_id"])
        w = row["workload"]
        groups[w].append(errors)
        if int(row["actual"]) > TRAIN_MAX:
            crossings[w].append(preds)
        if w == "independent_dev":
            if 0 in hits:
                groups["dev / empty bitmap"].append(errors)
            if int(row["actual"]) > TRAIN_MAX:
                groups["dev / above max"].append(errors)
        if row["query_id"] == "scale_0054":
            print(NAME, "| Scale 54")
            print("Actual", row["actual"], "   Minimum bounded Q", round(int(row["actual"]) / TRAIN_MAX, 3))
            print("Sample hits", hits, "   Base", round(preds[1], 2))
            print("Saved log correction", row["log_residual"], "   Saved prediction", int(preds[2]), "\n")
    main_results(clean_ids)
    print("\nBRANCH 16 | exploratory, train seed 1, sample seed 42 | overlaps excluded")
    for group in (*DATASETS, "dev / empty bitmap", "dev / above max"):
        print("\n", group, "| shifted score" if group == "independent_dev_zero" else "| Q-error")
        print("Model                        n     Median        Geo         P95         P99         Max")
        for model, values in zip(COMPARISON, zip(*groups[group])):
            show(model, metrics(values))
        if group in crossings:
            above = crossings[group]
            counts = [sum(x > TRAIN_MAX for x in col) for col in zip(*above)]
            print(f"Predicted above training max on {len(above)} actuals above it (same model order)", counts)


def live_report(folder: Path) -> None:
    run = json.loads((folder / "metrics.json").read_text())
    print("LIVE EVALUATION |", run["model"], "|", run["samples"], "| training seed", run["seed"])
    for key, data in run["datasets"].items():
        print("\n", key, "|", data["metric"])
        print("Subset                       n     Median        Geo         P95         P99         Max")
        for subset in ("all", "overlap_excluded"):
            show(subset, EvaluationMetrics(**data[subset]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Directory containing a live metrics.json")
    args = parser.parse_args()
    if args.run:
        live_report(args.run)
    else:
        archived_report()
