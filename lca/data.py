"""Load and encode IMDb queries and sample bitmaps (adapted from Kipf et al., 2019)."""
import csv
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import TensorDataset

from lca.config import N_SAMPLES, ROOT

N_BYTES = N_SAMPLES // 8


class Schema(NamedTuple):
    dicts: tuple
    col_mm: dict
    min_val: float
    max_val: float
    feats: tuple


def _read_csv(prefix):
    tables, joins, predicates, labels = [], [], [], []
    with open(f"{prefix}.csv") as f:
        for row in csv.reader(f, delimiter="#"):
            tables.append(row[0].split(","))
            joins.append(row[1].split(","))
            p = row[2].split(",")
            predicates.append([p[i:i + 3] for i in range(0, len(p), 3)])
            labels.append(row[3])
    return tables, joins, predicates, labels


def _read_bitmaps(prefix, tables, no_bitmaps=False):
    if no_bitmaps:
        return [np.zeros((len(qt), N_SAMPLES), dtype=np.uint8) for qt in tables]
    samples = []
    with open(f"{prefix}.bitmaps", "rb") as f:
        for _ in range(len(tables)):
            n = int.from_bytes(f.read(4), "little")
            bits = np.unpackbits(np.frombuffer(f.read(n * N_BYTES), dtype=np.uint8))
            samples.append(bits.reshape(n, N_SAMPLES))
    return samples


def _onehot(items):
    items = sorted(set(items))
    eye = np.eye(len(items), dtype=np.float32)
    return {x: eye[i] for i, x in enumerate(items)}


def _build_schema(tables, joins, predicates, labels):
    dicts = (
        _onehot(t for q in tables for t in q),
        _onehot(p[0] for q in predicates for p in q if len(p) == 3),
        _onehot(p[1] for q in predicates for p in q if len(p) == 3),
        _onehot(j for q in joins for j in q),
    )
    with open(ROOT / "data" / "column_min_max_vals.csv") as f:
        col_mm = {r[0]: (float(r[1]), float(r[2])) for r in list(csv.reader(f))[1:]}
    log_y = np.log(np.asarray(labels, dtype=np.float64))
    feats = (len(dicts[0]) + N_SAMPLES, len(dicts[1]) + len(dicts[2]) + 1, len(dicts[3]))
    return Schema(dicts, col_mm, float(log_y.min()), float(log_y.max()), feats)


def _norm_labels(labels, schema):
    y = np.log(np.asarray(labels, dtype=np.float64))
    return np.clip((y - schema.min_val) / (schema.max_val - schema.min_val), 0.0, 1.0)


def _encode(tables, samples, predicates, joins, schema):
    table2vec, col2vec, op2vec, join2vec = schema.dicts
    zero_pred = np.zeros(schema.feats[1], dtype=np.float32)

    s_enc = [[np.hstack((table2vec[t], s)) for t, s in zip(qt, qs)] for qt, qs in zip(tables, samples)]
    p_enc = []
    for query in predicates:
        vecs = []
        for p in query:
            if len(p) == 3:
                lo, hi = schema.col_mm[p[0]]
                vecs.append(np.hstack((col2vec[p[0]], op2vec[p[1]], np.float32((float(p[2]) - lo) / (hi - lo)))))
            else:
                vecs.append(zero_pred)
        p_enc.append(vecs)
    j_enc = [[join2vec[j] for j in qj] for qj in joins]
    return s_enc, p_enc, j_enc


def _pad(seqs, max_len):
    data = np.zeros((len(seqs), max_len, seqs[0][0].shape[0]), dtype=np.float32)
    mask = np.zeros((len(seqs), max_len, 1), dtype=np.float32)
    for i, item in enumerate(seqs):
        arr = np.asarray(item, dtype=np.float32)
        data[i, :len(arr)] = arr
        mask[i, :len(arr)] = 1.0
    return torch.from_numpy(data), torch.from_numpy(mask)


def _make_dataset(s_enc, p_enc, j_enc, y_norm, max_joins, max_preds):
    s_t, s_m = _pad(s_enc, max_joins + 1)
    p_t, p_m = _pad(p_enc, max_preds)
    j_t, j_m = _pad(j_enc, max_joins)
    return TensorDataset(s_t, p_t, j_t, s_m, p_m, j_m, torch.tensor(y_norm, dtype=torch.float32))


def load_schema():
    return _build_schema(*_read_csv(ROOT / "data" / "train"))


def load_train_data(num_queries, no_bitmaps=False):
    prefix = ROOT / "data" / "train"
    tables, joins, predicates, labels = _read_csv(prefix)
    schema = _build_schema(tables, joins, predicates, labels)
    samples = _read_bitmaps(prefix, tables, no_bitmaps)

    s_enc, p_enc, j_enc = _encode(tables, samples, predicates, joins, schema)
    y_norm = _norm_labels(labels, schema)
    cards = np.asarray(labels, dtype=np.float64)

    n_train = int(num_queries * 0.9)
    tr = slice(0, n_train)
    val = slice(90000, None) if num_queries >= 10000 else slice(n_train, num_queries)

    max_j = max(max(len(x) for x in j_enc[tr]), max(len(x) for x in j_enc[val]))
    max_p = max(max(len(x) for x in p_enc[tr]), max(len(x) for x in p_enc[val]))

    train_ds = _make_dataset(s_enc[tr], p_enc[tr], j_enc[tr], y_norm[tr], max_j, max_p)
    val_ds = _make_dataset(s_enc[val], p_enc[val], j_enc[val], y_norm[val], max_j, max_p)
    return schema, train_ds, val_ds, cards[tr], cards[val]


def load_workload(name, schema, no_bitmaps=False):
    prefix = ROOT / "workloads" / name
    tables, joins, predicates, labels = _read_csv(prefix)
    samples = _read_bitmaps(prefix, tables, no_bitmaps)
    s_enc, p_enc, j_enc = _encode(tables, samples, predicates, joins, schema)
    y_norm = _norm_labels(labels, schema)
    ds = _make_dataset(s_enc, p_enc, j_enc, y_norm, max(len(x) for x in j_enc), max(len(x) for x in p_enc))
    return ds, (tables, predicates, joins, labels)
