"""SQLGlot-based SQL parser and normalizer for MSCN / AttentionMSCN (Phase 3).

Supports the MSCN SQL subset:
- SELECT COUNT(*)
- Single table or multi-table queries (explicit INNER JOIN / JOIN and/or implicit FROM a, b)
- Optional custom or canonical table aliases
- Equality join conditions normalized to the training vocabulary (`t.id=<alias>.movie_id`)
- Numerical filtering predicates using `=`, `<`, `>` combined with `AND`
- Queries without joins and queries without filtering predicates

Clearly rejects unsupported SQL constructs with UnsupportedSQLError instead of silently
producing incorrect encodings.
"""
from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from lca.db import (
    CANONICAL_JOINS,
    CANONICAL_PREDICATE_COLS,
    CANONICAL_TABLE_STR,
    PREDICATE_COLUMNS,
    SAMPLED_COLUMNS,
    TABLE_TO_ALIAS,
)


class UnsupportedSQLError(ValueError):
    """Raised when an input SQL query uses constructs outside the supported MSCN subset."""


@dataclass(frozen=True)
class Predicate:
    """One normalized local numerical predicate on a participating table."""

    column: str        # canonical '<alias>.<column>', e.g. 't.production_year'
    op: str            # '=', '<', or '>'
    value: float       # numeric value (int-valued floats preserve exact int comparison)
    raw_value: str     # string formatting matching training CSV ('2005' or '2005.5')

    @property
    def alias(self) -> str:
        return self.column.split(".", 1)[0]

    @property
    def col_name(self) -> str:
        return self.column.split(".", 1)[1]

    def as_triplet(self) -> list[str]:
        return [self.column, self.op, self.raw_value]


@dataclass(frozen=True)
class ParsedQuery:
    """Normalized representation of a supported SELECT COUNT(*) SQL query."""

    raw_sql: str
    tables: tuple[str, ...]            # canonical '<table> <alias>', e.g. ('title t', 'movie_companies mc')
    joins: tuple[str, ...]             # canonical join strings (empty tuple if 0 joins)
    predicates: tuple[Predicate, ...]  # canonical local filter predicates (empty tuple if 0 predicates)
    alias_map: dict[str, str]          # user alias (lowercased) -> canonical alias
    count_sql: str                     # normalized SELECT COUNT(*) SQL (generated from AST)
    explain_sql: str                   # equivalent SELECT * SQL for PostgreSQL EXPLAIN pre-aggregate rows

    @property
    def num_joins(self) -> int:
        return len(self.joins)

    @property
    def num_predicates(self) -> int:
        return len(self.predicates)

    def joins_for_encoding(self) -> list[str]:
        """Return join list in lca/data.py encoding format ([''] when there are no joins)."""
        return list(self.joins) if self.joins else [""]

    def predicates_for_encoding(self) -> list[list[str]]:
        """Return predicate list in lca/data.py encoding format ([['']] when there are no predicates)."""
        return [p.as_triplet() for p in self.predicates] if self.predicates else [[""]]


_COMP_TO_OP: dict[type[exp.Expression], str] = {
    exp.EQ: "=",
    exp.LT: "<",
    exp.GT: ">",
}

_FLIP_OP: dict[str, str] = {
    "=": "=",
    "<": ">",
    ">": "<",
}

# Disallowed SELECT-level clauses that alter semantics beyond simple COUNT(*).
_FORBIDDEN_SELECT_ARGS = (
    "distinct",
    "group",
    "having",
    "order",
    "limit",
    "offset",
    "with_",
    "qualify",
    "windows",
    "laterals",
    "locks",
    "into",
    "sample",
    "hint",
)


def _unwrap_parens(node: exp.Expression) -> exp.Expression:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def _extract_numeric_literal(node: exp.Expression) -> tuple[float, str] | None:
    """Extract an integer or float literal (including unary +/-), or return None."""
    node = _unwrap_parens(node)
    sign = 1
    if isinstance(node, exp.Neg):
        sign = -1
        node = _unwrap_parens(node.this)
    elif isinstance(node, exp.Unary) and node.key == "pos":
        node = _unwrap_parens(node.this)

    if isinstance(node, exp.Literal) and node.is_number:
        text = node.this
        if sign == -1:
            text = f"-{text}"
        val = float(text)
        if val.is_integer() and "." not in text and "e" not in text.lower():
            return float(int(text)), str(int(text))
        return val, text
    return None


def _extract_column(node: exp.Expression) -> tuple[str | None, str] | None:
    node = _unwrap_parens(node)
    if not isinstance(node, exp.Column):
        return None
    if node.args.get("db") or node.args.get("catalog"):
        raise UnsupportedSQLError(f"Schema/catalog-qualified column references are not supported: {node.sql()}")
    table_ref = node.table.lower() if node.table else None
    col_name = node.name.lower()
    if not col_name:
        raise UnsupportedSQLError(f"Empty column name in expression: {node.sql()}")
    return table_ref, col_name


def _validate_select_count_star(select: exp.Select) -> None:
    if len(select.expressions) != 1:
        raise UnsupportedSQLError(
            f"Only `SELECT COUNT(*)` is supported (found {len(select.expressions)} select expressions)."
        )
    proj = select.expressions[0]
    if isinstance(proj, exp.Alias):
        proj = proj.this
    if not isinstance(proj, exp.Count):
        raise UnsupportedSQLError(f"Only `SELECT COUNT(*)` is supported (found `{proj.sql()}`).")
    if isinstance(proj.this, exp.Distinct):
        raise UnsupportedSQLError("`COUNT(DISTINCT ...)` is not supported; use `SELECT COUNT(*)`.")
    if not isinstance(proj.this, exp.Star):
        raise UnsupportedSQLError(f"Only `SELECT COUNT(*)` is supported (found `{proj.sql()}`).")

    for arg in _FORBIDDEN_SELECT_ARGS:
        if select.args.get(arg):
            raise UnsupportedSQLError(f"Unsupported SQL clause `{arg}` in SELECT query.")


def _extract_table(tbl_expr: exp.Expression) -> tuple[str, str]:
    """Return (base_table_name, user_alias_or_table_name) from a FROM/JOIN table node."""
    if not isinstance(tbl_expr, exp.Table):
        raise UnsupportedSQLError(
            f"Derived tables/subqueries in FROM/JOIN are not supported: `{tbl_expr.sql()}`"
        )
    if tbl_expr.catalog:
        raise UnsupportedSQLError(f"Catalog-qualified tables are not supported: `{tbl_expr.sql()}`")
    if tbl_expr.db and tbl_expr.db.lower() != "public":
        raise UnsupportedSQLError(f"Only tables in schema `public` are supported: `{tbl_expr.sql()}`")
    table_name = tbl_expr.name.lower()
    if table_name not in TABLE_TO_ALIAS:
        raise UnsupportedSQLError(
            f"Unsupported table `{table_name}`. Supported IMDb tables: {', '.join(sorted(TABLE_TO_ALIAS))}."
        )
    user_alias = tbl_expr.alias.lower() if tbl_expr.alias else table_name
    return table_name, user_alias


def _flatten_and(expr: exp.Expression) -> list[exp.Expression]:
    """Flatten nested AND expressions into a list of atomic predicates."""
    expr = _unwrap_parens(expr)
    if isinstance(expr, exp.And):
        return _flatten_and(expr.left) + _flatten_and(expr.right)
    return [expr]


def _resolve_column(
    table_ref: str | None,
    col_name: str,
    user_alias_to_table: dict[str, str],
    participating_tables: list[str],
) -> tuple[str, str, str]:
    """Resolve (user_table_ref, col_name) -> (base_table, canonical_alias, canonical_col)."""
    if table_ref is not None:
        if table_ref not in user_alias_to_table:
            raise UnsupportedSQLError(
                f"Column `{table_ref}.{col_name}` references unknown or non-participating table/alias `{table_ref}`."
            )
        base_table = user_alias_to_table[table_ref]
    else:
        # Unqualified column: resolve uniquely across participating tables' known columns.
        matches = [t for t in participating_tables if col_name in SAMPLED_COLUMNS[t]]
        if len(matches) == 0:
            raise UnsupportedSQLError(
                f"Unqualified column `{col_name}` does not belong to any participating table "
                f"({', '.join(participating_tables)})."
            )
        if len(matches) > 1:
            raise UnsupportedSQLError(
                f"Ambiguous unqualified column `{col_name}` matches multiple participating tables: {matches}. "
                f"Please qualify it with a table alias."
            )
        base_table = matches[0]

    canonical_alias = TABLE_TO_ALIAS[base_table]
    return base_table, canonical_alias, f"{canonical_alias}.{col_name}"


def _normalize_join(left_canon: str, right_canon: str, allowed_joins: frozenset[str]) -> str:
    fwd = f"{left_canon}={right_canon}"
    if fwd in allowed_joins:
        return fwd
    rev = f"{right_canon}={left_canon}"
    if rev in allowed_joins:
        return rev
    raise UnsupportedSQLError(
        f"Unsupported join condition `{left_canon} = {right_canon}`. "
        f"Supported joins: {', '.join(sorted(allowed_joins))}."
    )


def _check_connected(participating_tables: list[str], joins: list[str]) -> None:
    """Reject Cartesian products / disconnected join graphs."""
    if len(participating_tables) <= 1:
        return
    if not joins:
        raise UnsupportedSQLError(
            f"Cartesian product detected: query references {len(participating_tables)} tables "
            f"({', '.join(participating_tables)}) with no join conditions."
        )
    adj: dict[str, set[str]] = {TABLE_TO_ALIAS[t]: set() for t in participating_tables}
    for j in joins:
        lhs, rhs = j.split("=", 1)
        a1, a2 = lhs.split(".", 1)[0], rhs.split(".", 1)[0]
        if a1 in adj and a2 in adj:
            adj[a1].add(a2)
            adj[a2].add(a1)
    start = TABLE_TO_ALIAS[participating_tables[0]]
    visited: set[str] = set()
    stack = [start]
    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            stack.extend(adj[node] - visited)
    if len(visited) != len(participating_tables):
        missing = sorted(set(adj) - visited)
        raise UnsupportedSQLError(
            f"Disconnected join graph (implicit Cartesian product); unreachable table alias(es): {missing}."
        )


def parse_sql(
    sql: str,
    *,
    allowed_cols: frozenset[str] = CANONICAL_PREDICATE_COLS,
    allowed_joins: frozenset[str] = CANONICAL_JOINS,
) -> ParsedQuery:
    """Parse and normalize a PostgreSQL SELECT COUNT(*) query using SQLGlot."""
    if not sql or not sql.strip():
        raise UnsupportedSQLError("SQL query is empty.")

    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as exc:
        raise UnsupportedSQLError(f"Invalid SQL syntax: {exc}") from exc

    if len(statements) != 1:
        raise UnsupportedSQLError(f"Expected a single SQL statement, found {len(statements)}.")

    stmt = statements[0]
    if not isinstance(stmt, exp.Select):
        raise UnsupportedSQLError(
            f"Only `SELECT COUNT(*)` queries are supported (received {type(stmt).__name__})."
        )
    _validate_select_count_star(stmt)

    # Reject any nested subqueries anywhere in the AST.
    if stmt.find(exp.Subquery) is not None or len(list(stmt.find_all(exp.Select))) > 1:
        raise UnsupportedSQLError("Subqueries are not supported.")

    from_clause = stmt.args.get("from_")
    if from_clause is None:
        raise UnsupportedSQLError("Query must include a FROM clause.")

    participating_tables: list[str] = []
    seen_tables: set[str] = set()
    user_alias_to_table: dict[str, str] = {}
    alias_map: dict[str, str] = {}

    def register_table(tbl_expr: exp.Expression) -> None:
        base_table, user_alias = _extract_table(tbl_expr)
        if base_table in seen_tables:
            raise UnsupportedSQLError(
                f"Self-joins / duplicate table references are not supported: `{base_table}`."
            )
        if user_alias in user_alias_to_table:
            raise UnsupportedSQLError(f"Duplicate table alias `{user_alias}`.")
        seen_tables.add(base_table)
        participating_tables.append(base_table)
        user_alias_to_table[user_alias] = base_table
        alias_map[user_alias] = TABLE_TO_ALIAS[base_table]

    register_table(from_clause.this)

    # Collect join conditions from explicit JOINs and implicit comma joins.
    condition_roots: list[exp.Expression] = []
    for join in stmt.args.get("joins") or []:
        side = (join.args.get("side") or "").upper()
        kind = (join.args.get("kind") or "").upper()
        method = (join.args.get("method") or "").upper()
        if side in ("LEFT", "RIGHT", "FULL") or kind in ("CROSS", "NATURAL", "SEMI", "ANTI") or method:
            raise UnsupportedSQLError(
                f"Only INNER JOIN and implicit comma joins are supported (found `{join.sql()}`)."
            )
        if join.args.get("using"):
            raise UnsupportedSQLError("`JOIN ... USING (...)` is not supported; use `ON a.col = b.col`.")
        register_table(join.this)
        on_expr = join.args.get("on")
        if on_expr is not None:
            condition_roots.append(on_expr)
        elif kind == "INNER":
            raise UnsupportedSQLError(f"`INNER JOIN` requires an `ON` condition: `{join.sql()}`")

    where_clause = stmt.args.get("where")
    if where_clause is not None:
        condition_roots.append(where_clause.this)

    joins: list[str] = []
    seen_joins: set[str] = set()
    predicates: list[Predicate] = []

    for root in condition_roots:
        for atom in _flatten_and(root):
            atom = _unwrap_parens(atom)
            op = _COMP_TO_OP.get(type(atom))
            if op is None:
                raise UnsupportedSQLError(
                    f"Unsupported predicate `{atom.sql()}`. "
                    f"Only `=`, `<`, `>` combined with `AND` are supported."
                )

            left_col = _extract_column(atom.left)
            right_col = _extract_column(atom.right)

            if left_col is not None and right_col is not None:
                if op != "=":
                    raise UnsupportedSQLError(
                        f"Non-equality join / column comparison is not supported: `{atom.sql()}`."
                    )
                lt, _, l_canon = _resolve_column(left_col[0], left_col[1], user_alias_to_table, participating_tables)
                rt, _, r_canon = _resolve_column(right_col[0], right_col[1], user_alias_to_table, participating_tables)
                if lt == rt:
                    raise UnsupportedSQLError(
                        f"Same-table column comparison is not supported: `{atom.sql()}`."
                    )
                norm_join = _normalize_join(l_canon, r_canon, allowed_joins)
                if norm_join not in seen_joins:
                    seen_joins.add(norm_join)
                    joins.append(norm_join)
                continue

            if left_col is not None:
                num = _extract_numeric_literal(atom.right)
                if num is None:
                    raise UnsupportedSQLError(
                        f"Only numerical comparison literals are supported (found `{atom.sql()}`)."
                    )
                col_ref, eff_op = left_col, op
            elif right_col is not None:
                num = _extract_numeric_literal(atom.left)
                if num is None:
                    raise UnsupportedSQLError(
                        f"Only numerical comparison literals are supported (found `{atom.sql()}`)."
                    )
                col_ref, eff_op = right_col, _FLIP_OP[op]
            else:
                raise UnsupportedSQLError(
                    f"Predicate must compare a column to a column or numeric literal: `{atom.sql()}`."
                )

            base_table, _, canon_col = _resolve_column(col_ref[0], col_ref[1], user_alias_to_table, participating_tables)
            if canon_col not in allowed_cols:
                supported_for_table = [f"{TABLE_TO_ALIAS[base_table]}.{c}" for c in PREDICATE_COLUMNS[base_table]]
                raise UnsupportedSQLError(
                    f"Column `{canon_col}` is not in the model's predicate vocabulary. "
                    f"Supported predicate column(s) for `{base_table}`: {', '.join(supported_for_table)}."
                )
            predicates.append(Predicate(column=canon_col, op=eff_op, value=num[0], raw_value=num[1]))

    _check_connected(participating_tables, joins)

    # Build clean AST-generated COUNT(*) and SELECT * (for EXPLAIN) PostgreSQL SQL.
    count_sql = stmt.sql(dialect="postgres")
    explain_ast = stmt.copy()
    explain_ast.set("expressions", [exp.Star()])
    explain_sql = explain_ast.sql(dialect="postgres")

    canonical_tables = tuple(CANONICAL_TABLE_STR[t] for t in participating_tables)
    return ParsedQuery(
        raw_sql=sql.strip(),
        tables=canonical_tables,
        joins=tuple(joins),
        predicates=tuple(predicates),
        alias_map=alias_map,
        count_sql=count_sql,
        explain_sql=explain_sql,
    )
