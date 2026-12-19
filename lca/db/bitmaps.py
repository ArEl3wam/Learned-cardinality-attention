"""Dynamic sample bitmap generation, binary I/O, and feature encoding (Phase 4).

Generates one 1,000-bit sample bitmap per participating table by evaluating all local
predicates on that table together with exact SQL NULL semantics. Reuses lca/data.py
encoding and padding logic directly.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from lca.config import N_SAMPLES
from lca.data import N_BYTES, Schema, _encode, _pad
from lca.db.parser import ParsedQuery, Predicate
from lca.db.samples import SampleStore


def _eval_predicate_mask(
    store: SampleStore,
    col: str,
    op: str,
    val: float,
) -> np.ndarray:
    """Evaluate a single local numerical predicate with SQL NULL semantics.

    Returns a boolean array of shape (store.n_samples,). Any NULL row evaluates to False.
    """
    cs = store.get_column(col)
    valid = ~cs.is_null
    if op == "=":
        # Preserve exact integer comparison when val is integer-valued.
        if float(val).is_integer():
            cmp = cs.values == int(val)
        else:
            cmp = cs.values.astype(np.float64) == float(val)
    elif op == "<":
        cmp = cs.values < val
    elif op == ">":
        cmp = cs.values > val
    else:
        raise ValueError(f"Unsupported predicate operator: {op!r}")
    return valid & cmp


def generate_query_bitmaps(
    tables: Sequence[str],
    predicates: Sequence[Predicate | Sequence[str]],
    store: SampleStore,
    *,
    pred_cache: dict[tuple[str, str, float], np.ndarray] | None = None,
) -> np.ndarray:
    """Generate a (len(tables), store.n_samples) uint8 bitmap array for one query.

    - One bitmap per participating table in the order of `tables`.
    - Multiple predicates on the same table are ANDed together.
    - Tables without local predicates receive an all-ones bitmap.
    - Join conditions must not be passed as predicates.
    """
    n_tables = len(tables)
    n_samples = store.n_samples
    masks = np.ones((n_tables, n_samples), dtype=np.bool_)

    # Map canonical table alias -> index in `tables`.
    alias_to_idx: dict[str, int] = {}
    for idx, tbl in enumerate(tables):
        ts = store.get_table(tbl)
        alias_to_idx[ts.alias] = idx

    for pred in predicates:
        if isinstance(pred, Predicate):
            col, op, val = pred.column, pred.op, pred.value
        else:
            if len(pred) != 3:
                continue  # empty-predicate sentinel ['']
            col, op, val = pred[0], pred[1], float(pred[2])
        alias = col.split(".", 1)[0]
        if alias not in alias_to_idx:
            raise ValueError(f"Predicate column `{col}` does not match any participating table in {list(tables)}.")
        key = (col, op, val)
        if pred_cache is not None:
            cond = pred_cache.get(key)
            if cond is None:
                cond = _eval_predicate_mask(store, col, op, val)
                pred_cache[key] = cond
        else:
            cond = _eval_predicate_mask(store, col, op, val)
        masks[alias_to_idx[alias]] &= cond

    return masks.astype(np.uint8)


def generate_bitmaps_for_parsed(parsed: ParsedQuery, store: SampleStore) -> np.ndarray:
    """Generate dynamic bitmaps for a single ParsedQuery."""
    return generate_query_bitmaps(parsed.tables, parsed.predicates, store)


def generate_bitmaps_batch(
    tables_list: Sequence[Sequence[str]],
    predicates_list: Sequence[Sequence[Predicate | Sequence[str]]],
    store: SampleStore,
) -> list[np.ndarray]:
    """Vectorized/cached bitmap generation for a large workload (e.g. 100k train queries)."""
    pred_cache: dict[tuple[str, str, float], np.ndarray] = {}
    return [
        generate_query_bitmaps(qt, qp, store, pred_cache=pred_cache)
        for qt, qp in zip(tables_list, predicates_list)
    ]


def pack_bitmaps(bitmaps: np.ndarray) -> bytes:
    """Pack a (n_tables, N_SAMPLES) uint8 bitmap into Kipf/lca.data binary bytes."""
    arr = np.asarray(bitmaps, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != N_SAMPLES:
        raise ValueError(f"Expected bitmap shape (n_tables, {N_SAMPLES}), got {arr.shape}.")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError("Bitmaps must contain only binary 0/1 values.")
    header = int(arr.shape[0]).to_bytes(4, "little")
    packed = np.packbits(arr, axis=-1, bitorder="big").tobytes()
    assert len(packed) == arr.shape[0] * N_BYTES
    return header + packed


def write_bitmaps(path: Path, bitmaps_list: Sequence[np.ndarray]) -> Path:
    """Serialize a list of per-query bitmaps in exact lca/data.py .bitmaps binary format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for bm in bitmaps_list:
            f.write(pack_bitmaps(bm))
    return path


def read_bitmaps(path: Path, num_queries: int) -> list[np.ndarray]:
    """Read a .bitmaps binary file (byte-for-byte compatible with lca.data._read_bitmaps)."""
    out: list[np.ndarray] = []
    with open(path, "rb") as f:
        for _ in range(num_queries):
            n = int.from_bytes(f.read(4), "little")
            raw = f.read(n * N_BYTES)
            if len(raw) != n * N_BYTES:
                raise EOFError(f"Truncated bitmap file {path}.")
            bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")
            out.append(bits.reshape(n, N_SAMPLES))
    return out


def encode_parsed_queries(
    queries: Sequence[ParsedQuery],
    bitmaps_list: Sequence[np.ndarray],
    schema: Schema,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode parsed queries + dynamic bitmaps into model input tensors via lca.data."""
    tables = [list(q.tables) for q in queries]
    joins = [q.joins_for_encoding() for q in queries]
    preds = [q.predicates_for_encoding() for q in queries]
    s_enc, p_enc, j_enc = _encode(tables, bitmaps_list, preds, joins, schema)

    max_tables = max(len(x) for x in s_enc)
    max_preds = max(len(x) for x in p_enc)
    max_joins = max(len(x) for x in j_enc)

    s_t, s_m = _pad(s_enc, max_tables)
    p_t, p_m = _pad(p_enc, max_preds)
    j_t, j_m = _pad(j_enc, max_joins)
    return s_t, p_t, j_t, s_m, p_m, j_m


def unnormalize_cardinality(pred_norm: float | np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """Convert normalized log-cardinality model output back to estimated row count."""
    pred_log = np.asarray(pred_norm, dtype=np.float64) * (max_val - min_val) + min_val
    return np.maximum(np.round(np.exp(np.clip(pred_log, -50.0, 50.0))), 1.0)
