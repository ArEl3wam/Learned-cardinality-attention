"""Rebuild the presentation tables from saved records. Only standard Python is needed."""
import csv
import gzip
import math
from collections import defaultdict
from statistics import fmean, geometric_mean, median, quantiles

from lca.config import FINAL, NAME, ROOT, TRAIN_MAX, WORKLOADS
from lca.statistics import catalog, statistical_estimate, base_cardinality

MODELS = ("attn-stable", "simple_stat", FINAL)


def qerror(predicted, actual):
    """For true zeros, return the shifted score. Always report those cases separately."""
    p = max(1.0, predicted)
    return max(p / actual, actual / p) if actual else p


def metrics(values):
    if len(values) == 1:
        return (values[0],) * 5
    p = quantiles(values, n=100, method="inclusive")
    return median(values), geometric_mean(values), p[94], p[98], max(values)


def records(name):
    with gzip.open(ROOT / "results" / (name + ".csv.gz"), "rt") as f:
        yield from csv.DictReader(f)


def branch16():
    sizes, _ = catalog()
    for row in records("branch16"):
        tables = row["tables"].split(",")
        hits = list(map(int, row["hits"].split(",")))
        log_base, _ = statistical_estimate(tables, hits, sizes)
        base = base_cardinality(log_base)
        if abs(base - float(row["simple_stat"])) > 0.000051:
            raise ValueError("Statistical estimate mismatch for " + row["query_id"])
        predictions = (float(row["attn-stable"]), base, float(row[FINAL]))
        actual = int(row["actual"])
        # Branch 16 rounded individual errors before aggregation.
        errors = [round(qerror(p, actual), 4) for p in predictions]
        yield row, hits, predictions, errors


def main_results(clean_ids):
    groups = defaultdict(list)
    above = defaultdict(int)
    for row in records("main"):
        key = (row["model"], row["workload"])
        if row["query_id"] in clean_ids:
            groups[key, row["seed"]].append(float(row["qerror"]))
            above[key] += float(row["pred_log"]) > math.log(TRAIN_MAX)
    print("MAIN | original sample bitmaps | mean of three seed P95s, overlaps excluded")
    print("Model                    Synthetic       Scale   JOB-light    predictions above max")
    for name in ("mscn", "mscn-matched", "attn-stable", "mscn-logmse", "mscn-unbounded",
                 "attn-logmse", "attn-unbounded"):
        cells = []
        for w in WORKLOADS[:3]:
            cells.append(fmean(metrics(groups[(name, w), s])[2] for s in ("1", "2", "3")))
        print(f"{name:22}", *(f"{x:11.2f}" for x in cells), "   ",
              "/".join(str(above[name, w]) for w in WORKLOADS[:3]))


def main():
    clean_ids, groups = set(), defaultdict(list)
    crossings = defaultdict(list)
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
    print("Each block compares the same rows. True zeros use a separate shifted score.")
    for group in (*WORKLOADS, "dev / empty bitmap", "dev / above max"):
        rows = groups[group]
        print(f"\n{group} (n={len(rows)})")
        print("Model                      Median        Geo         P95         P99         Max")
        for model, values in zip(MODELS, zip(*rows)):
            print(f"{model:23}", *(f"{v:11.2f}" for v in metrics(values)))
        if group in crossings:
            above = crossings[group]
            counts = [sum(x > TRAIN_MAX for x in col) for col in zip(*above)]
            print(f"Predicted above training max on {len(above)} actuals above it (same model order)", counts)


if __name__ == "__main__":
    main()
