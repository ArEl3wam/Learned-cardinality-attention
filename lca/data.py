"""Original one-hot tokens and fixed 1,000-bit table samples, adapted from Kipf et al."""
import csv
import hashlib

import numpy as np
import torch

from lca.config import ROOT
from lca.statistics import ALIASES, catalog, statistical_estimate

FINGERPRINT = "21221a1d017099d2fe8b800c86f1449f61b860ebc31d3ce045af484fe423b668"


def read_queries(path):
    """Separate labels from inputs immediately. Three fields suffice for inference."""
    queries, labels = [], []
    with path.open(encoding="utf-8") as stream:
        for tables, joins, filters, *target in csv.reader(stream, delimiter="#"):
            parts = filters.split(",")
            predicates = [parts[i:i + 3] for i in range(0, len(parts), 3)]
            queries.append((tables.split(","), joins.split(","), predicates))
            labels.append(int(target[0]) if target and target[0] else np.nan)
    return queries, np.asarray(labels, dtype=np.float64)


def _onehot(items):
    items = sorted(set(items))
    eye = np.eye(len(items), dtype=np.float32)
    return {name: eye[i] for i, name in enumerate(items)}


def build_schema(queries):
    tables, joins, predicates = zip(*queries)
    return (_onehot(t for q in tables for t in q),
            _onehot(p[0] for q in predicates for p in q if len(p) == 3),
            _onehot(p[1] for q in predicates for p in q if len(p) == 3),
            _onehot(j for q in joins for j in q))


def load_samples():
    """Read the original seed-42 columns in their exact saved row order."""
    path = ROOT / "data/samples.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "2eae74959b2ee277b055f5bb3cdec2989b9a8e652264b48a0e9adf76d10ee56c":
        raise ValueError("Expected the bundled seed-42 sample archive")
    samples = {}
    with np.load(path, allow_pickle=False) as store:
        for column in catalog()[1]:
            alias, field = column.split(".")
            key = ALIASES[alias] + "__" + field
            samples[column] = np.where(store[key + "__null"], np.nan, store[key + "__val"])
    return samples


def sample_bitmaps(query, samples):
    tables, joins, predicates = query
    position = {t.split()[1]: i for i, t in enumerate(tables)}
    expected = [f"t.id={a}.movie_id" for a in position if a != "t"] if len(tables) > 1 else [""]
    if (len(position) != len(tables) or sorted(joins) != sorted(expected)
            or any(ALIASES[alias] != name for name, alias in (t.split() for t in tables))
            or (len(tables) > 1 and "t" not in position)):
        raise ValueError("Use the IMDb table aliases and one title.id join per child")
    masks = np.ones((len(tables), 1000), dtype=bool)
    for predicate in predicates:
        if predicate == [""]:
            continue
        column, op, value = predicate
        compare = {"=": np.equal, ">": np.greater, "<": np.less}[op]
        # All supported comparisons reject NaN, which represents SQL NULL here.
        masks[position[column.split(".")[0]]] &= compare(samples[column], float(value))
    return masks.astype(np.uint8)


def read_bitmaps(path, queries):
    """Packed main samples. Their bit positions differ from those of seed 42."""
    result = []
    with path.open("rb") as stream:
        for tables, _, _ in queries:
            n = int.from_bytes(stream.read(4), "little")
            if n != len(tables):
                raise ValueError("The query and bitmap table counts differ")
            packed = np.frombuffer(stream.read(n * 125), dtype=np.uint8)
            result.append(np.unpackbits(packed).reshape(n, 1000))
        if stream.read(1):
            raise ValueError("Unexpected extra bitmaps")
    return result


def _pad(sequences):
    data = np.zeros((len(sequences), max(map(len, sequences)), len(sequences[0][0])), np.float32)
    mask = np.zeros((*data.shape[:2], 1), np.float32)
    for i, seq in enumerate(sequences):
        data[i, :len(seq)] = seq
        mask[i, :len(seq)] = 1
    return torch.from_numpy(data), torch.from_numpy(mask)


def encode(queries, bitmaps, schema):
    table2vec, col2vec, op2vec, join2vec = schema
    _, ranges = catalog()
    tables_out, preds_out, joins_out = [], [], []
    for (tables, joins, predicates), bitmap in zip(queries, bitmaps, strict=True):
        tables_out.append([np.hstack((table2vec[t], b)) for t, b in zip(tables, bitmap, strict=True)])
        filters = []
        for p in predicates:
            if len(p) == 3:
                column, op, value = p
                lo, hi = ranges[column]
                scalar = np.float32((float(value) - lo) / (hi - lo))
                filters.append(np.hstack((col2vec[column], op2vec[op], scalar)))
        # The original encoder uses a zero predicate and the "" join for missing sets.
        preds_out.append(filters or [np.zeros(len(col2vec) + len(op2vec) + 1)])
        joins_out.append([join2vec[j] for j in joins])
    t, tm = _pad(tables_out)
    p, pm = _pad(preds_out)
    j, jm = _pad(joins_out)
    return t, p, j, tm, pm, jm


def statistics_batch(queries, bitmaps):
    sizes, _ = catalog()
    estimates = [statistical_estimate(q[0], b.sum(1).tolist(), sizes)
                 for q, b in zip(queries, bitmaps, strict=True)]
    bases, contexts = zip(*estimates)
    return np.array(bases), np.array(contexts, dtype=np.float32)


def fit_normalizer(training_context):
    return {"mean": training_context.mean(0).tolist(),
            "std": training_context.std(0).clip(min=1e-6).tolist()}


def normalize(context, norm):
    mean = np.array(norm["mean"], dtype=np.float32)
    std = np.array(norm["std"], dtype=np.float32)
    return torch.from_numpy((context - mean) / std)
