"""One IMDb star-join estimator for inference, correction training and offline reporting."""
import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass

from common.config import DATA

ALIASES = {"t": "title", "mc": "movie_companies", "ci": "cast_info",
           "mi": "movie_info", "mi_idx": "movie_info_idx", "mk": "movie_keyword"}


def catalog() -> tuple[dict[str, int], dict[str, tuple[float, float]]]:
    sizes, ranges = {}, {}
    with (DATA / "column_min_max_vals.csv").open() as stream:
        for row in csv.DictReader(stream):
            column = row["name"]
            sizes[ALIASES[column.split(".")[0]]] = int(row["cardinality"])
            ranges[column] = (float(row["min"]), float(row["max"]))
    return sizes, ranges


@dataclass(frozen=True)
class StatisticalEstimate:
    any_empty: bool
    fraction_empty: float
    mean_log_selectivity: float
    log_cardinality: float
    log_join: float

    @property
    def cardinality(self) -> float:
        return math.exp(min(40.0, self.log_cardinality))

    def context(self) -> list[float]:
        # The order matches the five inputs of the Branch 16 statistical MLP.
        return [float(self.any_empty), self.fraction_empty, self.mean_log_selectivity,
                self.log_cardinality, self.log_join]


@dataclass(frozen=True)
class StatisticalEstimator:
    sizes: dict[str, int]

    def estimate(self, tables: Sequence[str], matches: Sequence[int]) -> StatisticalEstimate:
        """One smoothed selectivity per table, including empty and full bitmaps."""
        names = [table.split()[0] for table in tables]
        n = len(names)
        if not n or len(matches) != n or (n > 1 and "title" not in names):
            raise ValueError("Expected one bitmap per table and a title-centered star")
        log_join = log_selectivity = 0.0
        for name, count in zip(names, matches):
            log_join += math.log(self.sizes[name])
            log_selectivity += math.log((count + 0.5) / 1001)
        # Each equality with title.id has probability 1 / N_title under independence.
        log_join -= (n - 1) * math.log(self.sizes["title"])
        log_base = max(0.0, log_join + log_selectivity)
        empty = sum(m == 0 for m in matches)
        return StatisticalEstimate(empty > 0, empty / n, log_selectivity / n, log_base, log_join)
