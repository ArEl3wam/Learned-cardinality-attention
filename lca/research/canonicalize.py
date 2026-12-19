"""Semantic SQL query canonicalization and train/eval leakage auditing.

Normalizes queries in the supported IMDb conjunctive numerical subset into a
unique canonical representation invariant to:
- Table ordering and table aliases
- Join ordering and join operand direction
- Predicate ordering and duplicate predicates
- Redundant numerical inequalities (e.g., x < 6 AND x < 10 -> x < 6)
- Equality predicates implying inequalities (e.g., x = 2 AND x > 1 -> x = 2)
- Equivalent integer intervals (e.g., year > 1991 AND year < 1993 -> year = 1992)
- Contradictory predicates (e.g., x = 2 AND x = 3, or x > 5 AND x < 6 on int)

SQL NULL semantics are strictly preserved:
- Any finite predicate (col = v, col < v, col > v) evaluates to UNKNOWN (False
  in WHERE) when col IS NULL, so any non-empty conjunction on `col` always
  excludes NULL rows.
- Simplifications never eliminate all predicates on a column (which would
  change NULL rows from excluded to included).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from lca.config import ROOT, WORKLOADS
from lca.data import _read_csv
from lca.db import ALIAS_TO_TABLE, CANONICAL_JOINS, CANONICAL_PREDICATE_COLS, CANONICAL_TABLE_STR, TABLE_TO_ALIAS
from lca.db.parser import ParsedQuery, Predicate, parse_sql
from lca.research import TRAIN_SPLIT_SIZE, VAL_SPLIT_START

# All 9 predicate columns in the IMDb JOB schema are SQL `integer`.
INTEGER_PREDICATE_COLS: frozenset[str] = CANONICAL_PREDICATE_COLS

CONTRADICTION_MARKER: tuple[str, str, str] = ("__CONTRADICTION__", "=", "0")


@dataclass(frozen=True)
class CanonicalQuery:
    """Semantically canonicalized representation of a conjunctive SQL query."""

    tables: tuple[str, ...]                     # sorted canonical '<table> <alias>'
    joins: tuple[str, ...]                      # sorted unique canonical joins
    predicates: tuple[tuple[str, str, str], ...]  # canonical simplified predicates
    is_contradictory: bool
    has_redundant_predicates: bool
    raw_predicate_count: int

    @property
    def signature(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[tuple[str, str, str], ...]]:
        return (self.tables, self.joins, self.predicates)

    @property
    def canonical_sql(self) -> str:
        from_part = ", ".join(self.tables)
        clauses = list(self.joins)
        if self.is_contradictory:
            clauses.append("FALSE")
        else:
            clauses.extend(f"{c} {o} {v}" for c, o, v in self.predicates)
        where_part = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return f"SELECT COUNT(*) FROM {from_part}{where_part};"

    @property
    def query_hash(self) -> str:
        payload = json.dumps(
            {"tables": self.tables, "joins": self.joins, "predicates": self.predicates},
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _normalize_table_str(tbl: str) -> str:
    """Normalize 'title t', 'title', or 't' to canonical '<table> <alias>'."""
    s = tbl.strip()
    if " " in s:
        base, _ = s.split(" ", 1)
        base = base.strip().lower()
        if base in CANONICAL_TABLE_STR:
            return CANONICAL_TABLE_STR[base]
        return s.lower()
    low = s.lower()
    if low in CANONICAL_TABLE_STR:
        return CANONICAL_TABLE_STR[low]
    if low in ALIAS_TO_TABLE:
        return CANONICAL_TABLE_STR[ALIAS_TO_TABLE[low]]
    return low


def _normalize_join_str(join_str: str) -> str:
    """Normalize join operand order and spacing (e.g. 'mc.movie_id = t.id' -> 't.id=mc.movie_id')."""
    raw = join_str.strip()
    if not raw:
        return ""
    lhs, rhs = (part.strip().lower() for part in raw.split("=", 1))
    fwd = f"{lhs}={rhs}"
    rev = f"{rhs}={lhs}"
    if fwd in CANONICAL_JOINS:
        return fwd
    if rev in CANONICAL_JOINS:
        return rev
    # General deterministic order for any non-standard join edge.
    return fwd if lhs <= rhs else rev


def _format_num(v: float, *, as_int: bool = False) -> str:
    if as_int or (math.isfinite(v) and float(v).is_integer()):
        return str(int(round(v)))
    return f"{v:.12g}"


def _canonicalize_integer_column(
    col: str,
    constraints: list[tuple[str, float]],
) -> tuple[list[tuple[str, str, str]], bool]:
    """Reduce a conjunction of (=, <, >) predicates on an integer column to tightest bounds.

    Over Z:
      x > v  <=>  x >= floor(v) + 1
      x < v  <=>  x <= ceil(v) - 1
      x = v  <=>  x >= v AND x <= v (contradictory if v is not an integer)

    Because `constraints` is non-empty, the result is either a contradiction or
    1-2 predicates on `col`, preserving SQL NULL exclusion (UNKNOWN -> False).
    """
    lo: int | float = -math.inf
    hi: int | float = math.inf

    for op, val in constraints:
        if op == "=":
            if not float(val).is_integer():
                return [], True
            iv = int(val)
            if iv > lo:
                lo = iv
            if iv < hi:
                hi = iv
        elif op == ">":
            bound = math.floor(val) + 1
            if bound > lo:
                lo = bound
        elif op == "<":
            bound = math.ceil(val) - 1
            if bound < hi:
                hi = bound
        else:
            raise ValueError(f"Unsupported predicate operator: {op!r}")

    if lo > hi:
        return [], True

    if lo == hi and math.isfinite(lo):
        return [(col, "=", str(int(lo)))], False

    out: list[tuple[str, str, str]] = []
    if math.isfinite(lo):
        # x >= lo  <=>  x > (lo - 1) over Z
        out.append((col, ">", str(int(lo) - 1)))
    if math.isfinite(hi):
        # x <= hi  <=>  x < (hi + 1) over Z
        out.append((col, "<", str(int(hi) + 1)))
    return out, False


def _canonicalize_real_column(
    col: str,
    constraints: list[tuple[str, float]],
) -> tuple[list[tuple[str, str, str]], bool]:
    """Reduce a conjunction of (=, <, >) predicates on a real-valued column."""
    eq_val: float | None = None
    lo = -math.inf
    hi = math.inf

    for op, val in constraints:
        fval = float(val)
        if op == "=":
            if eq_val is not None and eq_val != fval:
                return [], True
            eq_val = fval
        elif op == ">":
            if fval > lo:
                lo = fval
        elif op == "<":
            if fval < hi:
                hi = fval
        else:
            raise ValueError(f"Unsupported predicate operator: {op!r}")

    if eq_val is not None:
        if not (lo < eq_val < hi):
            return [], True
        return [(col, "=", _format_num(eq_val))], False

    if lo >= hi:
        return [], True

    out: list[tuple[str, str, str]] = []
    if math.isfinite(lo):
        out.append((col, ">", _format_num(lo)))
    if math.isfinite(hi):
        out.append((col, "<", _format_num(hi)))
    return out, False


def canonicalize_predicates(
    predicates: Sequence[Predicate | Sequence[str]],
    *,
    integer_columns: frozenset[str] = INTEGER_PREDICATE_COLS,
) -> tuple[tuple[tuple[str, str, str], ...], bool, bool, int]:
    """Canonicalize local numerical predicates.

    Returns (canonical_predicates, is_contradictory, has_redundant_predicates, raw_count).
    """
    by_col: dict[str, list[tuple[str, float]]] = {}
    raw_items: list[tuple[str, str, str]] = []

    for pred in predicates:
        if isinstance(pred, Predicate):
            col, op, val, raw_v = pred.column.lower(), pred.op, float(pred.value), pred.raw_value
        else:
            if len(pred) != 3:
                continue
            col, op, raw_v = str(pred[0]).strip().lower(), str(pred[1]).strip(), str(pred[2]).strip()
            val = float(raw_v)
        by_col.setdefault(col, []).append((op, val))
        raw_items.append((col, op, _format_num(val, as_int=(col in integer_columns and val.is_integer()))))

    raw_count = len(raw_items)
    canonical_list: list[tuple[str, str, str]] = []

    for col in sorted(by_col):
        constraints = by_col[col]
        if col in integer_columns:
            col_preds, contra = _canonicalize_integer_column(col, constraints)
        else:
            col_preds, contra = _canonicalize_real_column(col, constraints)
        if contra:
            return (CONTRADICTION_MARKER,), True, True, raw_count
        canonical_list.extend(col_preds)

    canonical_tuple = tuple(sorted(canonical_list, key=lambda x: (x[0], x[1], float(x[2]))))

    # Redundancy check: either count shrank (duplicates, absorbed bounds, collapsed integer interval)
    # or a bound was normalized away from its raw representation (e.g., x > 1991.5 -> x > 1991).
    raw_sorted = tuple(sorted(raw_items, key=lambda x: (x[0], x[1], float(x[2]))))
    has_redundant = len(canonical_tuple) < raw_count or (
        len(canonical_tuple) == raw_count and canonical_tuple != raw_sorted
    )
    return canonical_tuple, False, has_redundant, raw_count


def canonicalize_query(
    tables: Sequence[str],
    joins: Sequence[str],
    predicates: Sequence[Predicate | Sequence[str]],
    *,
    integer_columns: frozenset[str] = INTEGER_PREDICATE_COLS,
) -> CanonicalQuery:
    """Produce a CanonicalQuery from parsed tables, joins, and predicates."""
    norm_tables = tuple(sorted({_normalize_table_str(t) for t in tables if t and t.strip()}))
    norm_joins = tuple(sorted({_normalize_join_str(j) for j in joins if j and j.strip()}))
    norm_preds, is_contra, has_red, raw_cnt = canonicalize_predicates(
        predicates, integer_columns=integer_columns
    )
    return CanonicalQuery(
        tables=norm_tables,
        joins=norm_joins,
        predicates=norm_preds,
        is_contradictory=is_contra,
        has_redundant_predicates=has_red,
        raw_predicate_count=raw_cnt,
    )


def canonicalize_parsed(parsed: ParsedQuery) -> CanonicalQuery:
    """Canonicalize a ParsedQuery returned by lca.db.parser.parse_sql."""
    return canonicalize_query(parsed.tables, parsed.joins, parsed.predicates)


def canonicalize_sql(sql: str) -> CanonicalQuery:
    """Parse raw SQL with SQLGlot and return its semantic CanonicalQuery."""
    return canonicalize_parsed(parse_sql(sql))


def load_train_val_signatures() -> tuple[dict[tuple, list[int]], dict[tuple, list[int]]]:
    """Load canonical signatures for train[:90000] and validation[90000:].

    Returns (train_sig_to_indices, val_sig_to_indices).
    """
    tables, joins, preds, _ = _read_csv(ROOT / "data" / "train")
    train_sigs: dict[tuple, list[int]] = {}
    val_sigs: dict[tuple, list[int]] = {}
    for idx in range(len(tables)):
        cq = canonicalize_query(tables[idx], joins[idx], preds[idx])
        target = train_sigs if idx < TRAIN_SPLIT_SIZE else val_sigs
        target.setdefault(cq.signature, []).append(idx)
    return train_sigs, val_sigs


def load_all_existing_signatures(*, include_old_unseen: bool = True) -> set[tuple]:
    """Return all semantic canonical signatures across train, val, synthetic, scale, job-light (and old unseen)."""
    train_sigs, val_sigs = load_train_val_signatures()
    sigs: set[tuple] = set(train_sigs) | set(val_sigs)
    for w in WORKLOADS:
        wt, wj, wp, _ = _read_csv(ROOT / "workloads" / w)
        for qt, qj, qp in zip(wt, wj, wp):
            sigs.add(canonicalize_query(qt, qj, qp).signature)
    if include_old_unseen:
        old_unseen = ROOT / "db_artifacts" / "results" / "unseen_ground_truth.json"
        if old_unseen.exists():
            rows = json.loads(old_unseen.read_text(encoding="utf-8"))
            for row in rows:
                sigs.add(canonicalize_sql(row["sql"]).signature)
    return sigs


def audit_overlap_for_records(
    workload_name: str,
    canon_queries: Sequence[CanonicalQuery],
    train_sigs: dict[tuple, list[int]],
    val_sigs: dict[tuple, list[int]],
    *,
    num_joins_list: Sequence[int] | None = None,
) -> dict:
    """Audit semantic overlap of a workload against training and validation splits."""
    in_train_indices: list[int] = []
    in_val_indices: list[int] = []
    in_either_indices: list[int] = []
    redundant_indices: list[int] = []
    contradictory_indices: list[int] = []
    seen_sigs: set[tuple] = set()
    internal_duplicate_indices: list[int] = []
    by_joins: dict[str, dict[str, int]] = {}

    for i, cq in enumerate(canon_queries):
        sig = cq.signature
        nj = len(cq.joins) if num_joins_list is None else int(num_joins_list[i])
        jk = str(nj)
        if jk not in by_joins:
            by_joins[jk] = {"total": 0, "train_overlap": 0, "val_overlap": 0, "any_overlap": 0}
        by_joins[jk]["total"] += 1

        in_tr = sig in train_sigs
        in_va = sig in val_sigs
        if in_tr:
            in_train_indices.append(i)
            by_joins[jk]["train_overlap"] += 1
        if in_va:
            in_val_indices.append(i)
            by_joins[jk]["val_overlap"] += 1
        if in_tr or in_va:
            in_either_indices.append(i)
            by_joins[jk]["any_overlap"] += 1
        if cq.has_redundant_predicates:
            redundant_indices.append(i)
        if cq.is_contradictory:
            contradictory_indices.append(i)
        if sig in seen_sigs:
            internal_duplicate_indices.append(i)
        seen_sigs.add(sig)

    return {
        "workload": workload_name,
        "total_queries": len(canon_queries),
        "unique_canonical_queries": len(seen_sigs),
        "internal_semantic_duplicates": len(internal_duplicate_indices),
        "redundant_predicate_queries": len(redundant_indices),
        "contradictory_queries": len(contradictory_indices),
        "overlap_train_90k": len(in_train_indices),
        "overlap_val_10k": len(in_val_indices),
        "overlap_train_or_val": len(in_either_indices),
        "leakage_free_count": len(canon_queries) - len(in_either_indices),
        "by_joins": dict(sorted(by_joins.items(), key=lambda kv: int(kv[0]))),
        "train_overlap_indices": in_train_indices,
        "val_overlap_indices": in_val_indices,
        "any_overlap_indices": in_either_indices,
    }


def audit_all_standard_workloads(out_path: Path | None = None) -> dict:
    """Run full semantic overlap audit on train, val, synthetic, scale, job-light, and old unseen."""
    train_sigs, val_sigs = load_train_val_signatures()
    train_val_overlap = sorted(set(train_sigs) & set(val_sigs))

    workloads_audit: dict[str, dict] = {}
    for w in WORKLOADS:
        wt, wj, wp, _ = _read_csv(ROOT / "workloads" / w)
        cqs = [canonicalize_query(a, b, c) for a, b, c in zip(wt, wj, wp)]
        workloads_audit[w] = audit_overlap_for_records(w, cqs, train_sigs, val_sigs)

    old_unseen_path = ROOT / "db_artifacts" / "results" / "unseen_ground_truth.json"
    if old_unseen_path.exists():
        rows = json.loads(old_unseen_path.read_text(encoding="utf-8"))
        pos_rows = [r for r in rows if int(r["actual"]) >= 1]
        cqs = [canonicalize_sql(r["sql"]) for r in pos_rows]
        workloads_audit["legacy_unseen_positive"] = audit_overlap_for_records(
            "legacy_unseen_positive", cqs, train_sigs, val_sigs
        )

    report = {
        "train_split_size": TRAIN_SPLIT_SIZE,
        "val_split_start": VAL_SPLIT_START,
        "train_unique_canonical": len(train_sigs),
        "val_unique_canonical": len(val_sigs),
        "train_val_overlap": len(train_val_overlap),
        "workloads": workloads_audit,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
