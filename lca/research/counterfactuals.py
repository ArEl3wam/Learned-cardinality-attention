"""Programmatic SQL decomposition and predicate-removal counterfactuals.

Generates single-table queries, incremental star-join chains, and leave-one-out
predicate/table counterfactuals directly from a parsed SQL query (`ParsedQuery`),
with strict assertions preventing silent predicate substitution or drift.
"""
from __future__ import annotations

from typing import Any, Sequence

from lca.db.parser import ParsedQuery, Predicate, parse_sql
from lca.research.canonicalize import CanonicalQuery, canonicalize_parsed, canonicalize_query


def _format_sql(
    tables: Sequence[str],
    joins: Sequence[str],
    predicates: Sequence[Predicate],
) -> str:
    """Format canonical tables, joins, and predicates into a valid SELECT COUNT(*) SQL string."""
    from_part = ", ".join(tables)
    clauses: list[str] = list(joins)
    clauses.extend(f"{p.column}{p.op}{p.raw_value}" for p in predicates)
    where_part = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    return f"SELECT COUNT(*) FROM {from_part}{where_part};"


def _table_alias(table_str: str) -> str:
    return table_str.split(" ", 1)[1]


def _table_base(table_str: str) -> str:
    return table_str.split(" ", 1)[0]


def _join_aliases(join_str: str) -> tuple[str, str]:
    lhs, rhs = join_str.split("=", 1)
    return lhs.split(".", 1)[0], rhs.split(".", 1)[0]


def build_single_table_queries(pq: ParsedQuery) -> dict[str, dict[str, Any]]:
    """Build exact unfiltered and locally-filtered SQL for every table in `pq`.

    Every filter predicate comes directly from `pq.predicates` (never hardcoded).
    """
    preds_by_alias: dict[str, list[Predicate]] = {}
    for p in pq.predicates:
        preds_by_alias.setdefault(p.alias, []).append(p)

    out: dict[str, dict[str, Any]] = {}
    for tbl_str in pq.tables:
        base = _table_base(tbl_str)
        alias = _table_alias(tbl_str)
        local_preds = tuple(preds_by_alias.get(alias, ()))
        unfiltered_sql = _format_sql([tbl_str], [], [])
        filtered_sql = _format_sql([tbl_str], [], local_preds)
        out[base] = {
            "table": tbl_str,
            "alias": alias,
            "predicates": [p.as_triplet() for p in local_preds],
            "unfiltered_sql": unfiltered_sql,
            "filtered_sql": filtered_sql,
        }
    return out


def build_unfiltered_join_sql(pq: ParsedQuery) -> str:
    """Build the exact unfiltered join SQL preserving `pq.tables` and `pq.joins`."""
    return _format_sql(pq.tables, pq.joins, [])


def build_incremental_join_chain(
    pq: ParsedQuery,
    child_order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build an incremental star-join chain rooted at `title` directly from `pq`.

    At each step k = 1..len(children), includes `title` plus the first k child tables,
    all joins connecting them from `pq.joins`, and ALL predicates from `pq.predicates`
    belonging to the active tables — preserving every predicate verbatim.
    """
    tbl_by_alias = {_table_alias(t): t for t in pq.tables}
    tbl_by_base = {_table_base(t): t for t in pq.tables}
    if "t" not in tbl_by_alias:
        raise ValueError(f"Incremental star-join chain requires 'title t', got {pq.tables}.")

    if child_order is None:
        ordered_children = [t for t in pq.tables if _table_alias(t) != "t"]
    else:
        ordered_children = []
        for item in child_order:
            if item in pq.tables:
                ordered_children.append(item)
            elif item in tbl_by_alias:
                ordered_children.append(tbl_by_alias[item])
            elif item in tbl_by_base:
                ordered_children.append(tbl_by_base[item])
            else:
                raise ValueError(f"Table/alias {item!r} not in parsed query tables {pq.tables}.")
        expected = {t for t in pq.tables if _table_alias(t) != "t"}
        if set(ordered_children) != expected:
            raise ValueError(f"child_order {child_order!r} does not match child tables {sorted(expected)}.")

    steps: list[dict[str, Any]] = []
    active_tables = [tbl_by_alias["t"]]
    active_aliases = {"t"}

    for child in ordered_children:
        active_tables.append(child)
        active_aliases.add(_table_alias(child))
        step_joins = [
            j for j in pq.joins
            if _join_aliases(j)[0] in active_aliases and _join_aliases(j)[1] in active_aliases
        ]
        step_preds = [p for p in pq.predicates if p.alias in active_aliases]
        sql = _format_sql(active_tables, step_joins, step_preds)
        parsed_step = parse_sql(sql)

        # Verify exact predicate preservation for every active table.
        expected_step_cq = canonicalize_query(active_tables, step_joins, step_preds)
        actual_step_cq = canonicalize_parsed(parsed_step)
        if actual_step_cq.signature != expected_step_cq.signature:
            raise AssertionError(
                f"Join-chain step predicate mismatch: expected {expected_step_cq.canonical_sql}, "
                f"got {actual_step_cq.canonical_sql}"
            )

        step_key = "t_join_" + "_".join(_table_alias(t) for t in active_tables[1:])
        steps.append(
            {
                "step_key": step_key,
                "added_table": child,
                "tables": list(active_tables),
                "joins": list(step_joins),
                "predicates": [p.as_triplet() for p in step_preds],
                "sql": sql,
                "canonical_sql": actual_step_cq.canonical_sql,
                "num_joins": parsed_step.num_joins,
            }
        )
    return steps


def validate_counterfactual_preservation(
    original: ParsedQuery,
    counterfactual: ParsedQuery,
    *,
    dropped_predicates: Sequence[Predicate] = (),
    dropped_tables: Sequence[str] = (),
) -> None:
    """Assert that a counterfactual removes ONLY the specified predicates/tables.

    Raises AssertionError if any remaining predicate or table was altered, substituted,
    or unexpectedly added/removed.
    """
    dropped_tbl_set = set(dropped_tables)
    dropped_aliases = {_table_alias(t) if " " in t else t for t in dropped_tbl_set}

    expected_tables = [
        t for t in original.tables
        if t not in dropped_tbl_set and _table_alias(t) not in dropped_aliases and _table_base(t) not in dropped_tbl_set
    ]
    expected_aliases = {_table_alias(t) for t in expected_tables}

    expected_joins = [
        j for j in original.joins
        if _join_aliases(j)[0] in expected_aliases and _join_aliases(j)[1] in expected_aliases
    ]

    # Remove each dropped predicate once (preserving multiplicity if duplicates exist)
    remaining_preds = [p for p in original.predicates if p.alias in expected_aliases]
    for dp in dropped_predicates:
        removed = False
        for i, rp in enumerate(remaining_preds):
            if rp == dp:
                remaining_preds.pop(i)
                removed = True
                break
        if not removed:
            raise AssertionError(f"Dropped predicate {dp} was not present in remaining predicates.")

    expected_cq: CanonicalQuery = canonicalize_query(expected_tables, expected_joins, remaining_preds)
    actual_cq: CanonicalQuery = canonicalize_parsed(counterfactual)

    if actual_cq.tables != expected_cq.tables:
        raise AssertionError(f"Table mismatch in counterfactual: expected {expected_cq.tables}, got {actual_cq.tables}")
    if actual_cq.joins != expected_cq.joins:
        raise AssertionError(f"Join mismatch in counterfactual: expected {expected_cq.joins}, got {actual_cq.joins}")
    if actual_cq.predicates != expected_cq.predicates:
        raise AssertionError(
            f"Predicate substitution/drift detected in counterfactual!\n"
            f"  Expected predicates: {expected_cq.predicates}\n"
            f"  Actual predicates:   {actual_cq.predicates}"
        )


def drop_predicate_from_query(pq: ParsedQuery, pred_index: int) -> tuple[ParsedQuery, Predicate]:
    """Programmatically remove exactly one predicate at `pred_index` from `pq`."""
    if not (0 <= pred_index < len(pq.predicates)):
        raise IndexError(f"pred_index {pred_index} out of range for {len(pq.predicates)} predicates.")
    dropped = pq.predicates[pred_index]
    kept = [p for i, p in enumerate(pq.predicates) if i != pred_index]
    sql = _format_sql(pq.tables, pq.joins, kept)
    cf_pq = parse_sql(sql)
    validate_counterfactual_preservation(pq, cf_pq, dropped_predicates=[dropped])
    return cf_pq, dropped


def drop_table_from_query(pq: ParsedQuery, table_or_alias: str) -> tuple[ParsedQuery, str]:
    """Programmatically remove one leaf table (and its join & local predicates) from `pq`."""
    matches = [
        t for t in pq.tables
        if t == table_or_alias or _table_alias(t) == table_or_alias or _table_base(t) == table_or_alias
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected unique match for {table_or_alias!r} in {pq.tables}, found {matches}.")
    dropped_tbl = matches[0]
    dropped_alias = _table_alias(dropped_tbl)

    kept_tables = [t for t in pq.tables if t != dropped_tbl]
    kept_aliases = {_table_alias(t) for t in kept_tables}
    kept_joins = [
        j for j in pq.joins
        if _join_aliases(j)[0] in kept_aliases and _join_aliases(j)[1] in kept_aliases
    ]
    kept_preds = [p for p in pq.predicates if p.alias != dropped_alias]
    sql = _format_sql(kept_tables, kept_joins, kept_preds)
    cf_pq = parse_sql(sql)
    validate_counterfactual_preservation(pq, cf_pq, dropped_tables=[dropped_tbl])
    return cf_pq, dropped_tbl


def _pred_slug(p: Predicate) -> str:
    col_slug = p.column.replace(".", "_")
    return f"drop_{col_slug}"


def build_predicate_counterfactuals(
    pq: ParsedQuery,
    *,
    drop_tables: Sequence[str] = (),
) -> dict[str, dict[str, Any]]:
    """Build full query + all single-predicate-removal + optional table-removal counterfactuals.

    Every counterfactual is programmatically derived from `pq` and validated to confirm
    exact preservation of every other predicate, table, and join.
    """
    out: dict[str, dict[str, Any]] = {
        "full_query": {
            "kind": "original",
            "dropped": None,
            "sql": pq.raw_sql,
            "canonical_sql": canonicalize_parsed(pq).canonical_sql,
            "parsed": pq,
        }
    }

    slug_counts: dict[str, int] = {}
    for idx, pred in enumerate(pq.predicates):
        base_slug = _pred_slug(pred)
        slug_counts[base_slug] = slug_counts.get(base_slug, 0) + 1
        key = base_slug if slug_counts[base_slug] == 1 else f"{base_slug}_{slug_counts[base_slug]}"
        cf_pq, dropped = drop_predicate_from_query(pq, idx)
        out[key] = {
            "kind": "drop_predicate",
            "dropped": f"{dropped.column}{dropped.op}{dropped.raw_value}",
            "sql": cf_pq.raw_sql,
            "canonical_sql": canonicalize_parsed(cf_pq).canonical_sql,
            "parsed": cf_pq,
        }

    for tbl in drop_tables:
        cf_pq, dropped_tbl = drop_table_from_query(pq, tbl)
        alias = _table_alias(dropped_tbl)
        key = f"drop_{alias}_table_{cf_pq.num_joins}joins"
        out[key] = {
            "kind": "drop_table",
            "dropped": dropped_tbl,
            "sql": cf_pq.raw_sql,
            "canonical_sql": canonicalize_parsed(cf_pq).canonical_sql,
            "parsed": cf_pq,
        }

    return out
