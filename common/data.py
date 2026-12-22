"""Tokenized IMDb queries and two fixed sample sources, adapted from Kipf et al."""
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from common.config import DATA
from common.statistics import ALIASES, StatisticalEstimator, catalog

Bitmap = NDArray[np.uint8]
Cards = NDArray[np.float64]
Context = NDArray[np.float32]
Normalizer = dict[str, list[float]]
SAMPLE_SHA = "2eae74959b2ee277b055f5bb3cdec2989b9a8e652264b48a0e9adf76d10ee56c"


@dataclass(frozen=True)
class Predicate:
    column: str
    operator: str
    value: float


@dataclass(frozen=True)
class Query:
    tables: tuple[str, ...]
    joins: tuple[str, ...]
    predicates: tuple[Predicate, ...]


def read_queries(path: Path) -> tuple[list[Query], Cards]:
    """The optional fourth field is kept outside the model input."""
    queries, labels = [], []
    with path.open(encoding="utf-8") as stream:
        for tables, joins, filters, *target in csv.reader(stream, delimiter="#"):
            parts = filters.split(",") if filters else []
            if len(parts) % 3 or len(target) > 1:
                raise ValueError("Expected tables#joins#column,operator,value triples[#actual]")
            predicates = tuple(Predicate(parts[i], parts[i+1], float(parts[i+2]))
                               for i in range(0, len(parts), 3))
            queries.append(Query(tuple(tables.split(",")), tuple(joins.split(",")), predicates))
            labels.append(int(target[0]) if target and target[0] else np.nan)
    if not queries:
        raise ValueError("Query file is empty")
    return queries, np.asarray(labels, dtype=np.float64)


def load_samples() -> dict[str, Cards]:
    path = DATA / "samples.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SAMPLE_SHA:
        raise ValueError("data/samples.npz is not the file used for training")
    samples = {}
    with np.load(path, allow_pickle=False) as store:
        for column in catalog()[1]:
            alias, field = column.split(".")
            key = ALIASES[alias] + "__" + field
            samples[column] = np.where(store[key + "__null"], np.nan, store[key + "__val"])
    return samples


def sample_bitmaps(query: Query, samples: dict[str, Cards]) -> Bitmap:
    position = {t.split()[1]: i for i, t in enumerate(query.tables)}
    expected = [f"t.id={a}.movie_id" for a in position if a != "t"] if len(position) > 1 else [""]
    if (len(position) != len(query.tables) or sorted(query.joins) != sorted(expected)
            or any(ALIASES.get(a) != name for name, a in (t.split() for t in query.tables))
            or (len(position) > 1 and "t" not in position)):
        raise ValueError("Use the IMDb table aliases and one title.id join per child")
    masks = np.ones((len(position), 1000), dtype=bool)
    for p in query.predicates:
        compare = {"=": np.equal, ">": np.greater, "<": np.less}[p.operator]
        # Numeric comparisons with NaN reject SQL NULLs. Filters on a table are ANDed.
        masks[position[p.column.split(".")[0]]] &= compare(samples[p.column], p.value)
    return masks.astype(np.uint8)


def bitmaps_for(path: Path, queries: list[Query], correction_mode: bool) -> list[Bitmap]:
    """One row of 1,000 sample bits per table, from data/samples.npz or from the original bitmap files."""
    if correction_mode:
        samples = load_samples()
        return [sample_bitmaps(q, samples) for q in queries]
    result = []
    with path.with_suffix(".bitmaps").open("rb") as stream:
        for q in queries:
            n = int.from_bytes(stream.read(4), "little")
            if n != len(q.tables):
                raise ValueError("The query and bitmap table counts differ")
            packed = np.frombuffer(stream.read(n * 125), dtype=np.uint8)
            result.append(np.unpackbits(packed).reshape(n, 1000))
        if stream.read(1):
            raise ValueError("Unexpected extra bitmaps")
    return result


@dataclass(frozen=True)
class Schema:
    tables: list[str]
    cols: list[str]
    ops: list[str]
    joins: list[str]
    col_mm: dict[str, tuple[float, float]]

    @classmethod
    def fit(cls, queries: list[Query]) -> "Schema":
        return cls(sorted({t for q in queries for t in q.tables}),
                   sorted({p.column for q in queries for p in q.predicates}),
                   sorted({p.operator for q in queries for p in q.predicates}),
                   sorted({j for q in queries for j in q.joins}), catalog()[1])

    @property
    def widths(self) -> tuple[int, int, int]:
        return len(self.tables) + 1000, len(self.cols) + len(self.ops) + 1, len(self.joins)


def one_hot(items: list[str]) -> dict[str, Context]:
    eye = np.eye(len(items), dtype=np.float32)
    return {name: eye[i] for i, name in enumerate(items)}


def pad(sequences: list[list[Context]]) -> tuple[Tensor, Tensor]:
    # [batch, tokens, features] and [batch, tokens, 1] valid-token mask.
    data = np.zeros((len(sequences), max(map(len, sequences)), len(sequences[0][0])), np.float32)
    mask = np.zeros((*data.shape[:2], 1), np.float32)
    for i, seq in enumerate(sequences):
        data[i, :len(seq)] = seq
        mask[i, :len(seq)] = 1
    return torch.from_numpy(data), torch.from_numpy(mask)


class QueryEncoder:
    def __init__(self, schema: Schema) -> None:
        self.schema = schema
        self.tables, self.cols = one_hot(schema.tables), one_hot(schema.cols)
        self.ops, self.joins = one_hot(schema.ops), one_hot(schema.joins)

    def encode_predicate(self, p: Predicate) -> Context:
        lo, hi = self.schema.col_mm[p.column]
        scalar = np.float32((p.value - lo) / (hi - lo))
        return np.hstack((self.cols[p.column], self.ops[p.operator], scalar))

    def encode(self, queries: list[Query], bitmaps: list[Bitmap]) -> tuple[Tensor, ...]:
        tables, filters, joins = [], [], []
        zero = np.zeros(self.schema.widths[1], dtype=np.float32)
        for q, bitmap in zip(queries, bitmaps, strict=True):
            tables.append([np.hstack((self.tables[t], b)) for t, b in zip(q.tables, bitmap, strict=True)])
            # A missing predicate is a valid zero token. The empty join has its own category.
            filters.append([self.encode_predicate(p) for p in q.predicates] or [zero])
            joins.append([self.joins[j] for j in q.joins])
        t, tm = pad(tables)
        p, pm = pad(filters)
        j, jm = pad(joins)
        return t, p, j, tm, pm, jm


def statistics_batch(queries: list[Query], bitmaps: list[Bitmap],
                     estimator: StatisticalEstimator) -> tuple[Cards, Context]:
    estimates = [estimator.estimate(q.tables, b.sum(1).tolist())
                 for q, b in zip(queries, bitmaps, strict=True)]
    return (np.array([e.log_cardinality for e in estimates]),
            np.array([e.context() for e in estimates], dtype=np.float32))


def fit_normalizer(training_context: Context) -> Normalizer:
    return {"mean": training_context.mean(0).tolist(),
            "std": training_context.std(0).clip(min=1e-6).tolist()}


def normalize(context: Context, norm: Normalizer) -> Tensor:
    mean = np.array(norm["mean"], dtype=np.float32)
    std = np.array(norm["std"], dtype=np.float32)
    return torch.from_numpy((context - mean) / std)
