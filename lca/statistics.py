"""Branch 16 independence estimator for the IMDb title-centered star."""
import csv
import math

from lca.config import ROOT

ALIASES = {"t": "title", "mc": "movie_companies", "ci": "cast_info",
           "mi": "movie_info", "mi_idx": "movie_info_idx", "mk": "movie_keyword"}


def catalog():
    sizes, ranges = {}, {}
    with (ROOT / "data/column_min_max_vals.csv").open() as stream:
        for row in csv.DictReader(stream):
            column = row["name"]
            table = ALIASES[column.split(".")[0]]
            sizes[table] = int(row["cardinality"])
            ranges[column] = (float(row["min"]), float(row["max"]))
    return sizes, ranges


def statistical_estimate(tables, matches, sizes):
    """Return log(C_stat) and five raw features. Each count comes from 1,000 bits."""
    names = [table.split()[0] for table in tables]
    n = len(names)
    if not n or len(matches) != n or (n > 1 and "title" not in names):
        raise ValueError("Expected one bitmap per table and a title-centered star")
    # Each equality with title.id contributes a factor 1 / N_title.
    log_join = log_selectivity = 0.0
    for name, count in zip(names, matches):
        log_join += math.log(sizes[name])
        log_selectivity += math.log((count + 0.5) / 1001)
    log_join -= (n - 1) * math.log(sizes["title"])
    log_base = max(0.0, log_join + log_selectivity)
    empty = sum(m == 0 for m in matches)
    context = [empty > 0, empty / n, log_selectivity / n, log_base, log_join]
    return log_base, context


def base_cardinality(log_base):
    return math.exp(min(40.0, log_base))
