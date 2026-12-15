"""Business analytics computed in SQL, for the dashboard and its charts.

Every figure the dashboard shows is computed here, by the database, from the
selected dataset. The language model is not involved and must not be: a KPI
that an LLM produced is a KPI nobody can audit. The assistant may *discuss*
these numbers, but it does not generate them.

All queries are read-only, parameterised, and run against a connection opened
with mode=ro. Dimensions are validated against a fixed allow-list before they
reach a query, because a column name cannot be a bound parameter.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

TABLE = "sales"

# Columns a user may group by. Anything else is rejected; this list is the
# only place a dimension name can enter a query string.
DIMENSIONS = {
    "category": "Category",
    "region": "Region",
    "sales_rep": "Sales representative",
    "sales_channel": "Channel",
    "payment_method": "Payment method",
    "segment": "Customer segment",
}
GRAINS = {
    "day": "%Y-%m-%d",
    "month": "%Y-%m",
    "year": "%Y",
}
MEASURES = {
    "revenue": ("ROUND(SUM(sales),2)", "Revenue"),
    "units": ("SUM(quantity)", "Units sold"),
    "orders": ("COUNT(*)", "Orders"),
    "profit": ("ROUND(SUM(profit),2)", "Estimated profit"),
    "avg_basket": ("ROUND(AVG(sales),2)", "Average basket"),
}


class UnknownDimension(ValueError):
    pass


def _conn(path: str | Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _check(dimension: str | None = None, grain: str | None = None,
           measure: str | None = None) -> None:
    if dimension is not None and dimension not in DIMENSIONS:
        raise UnknownDimension(f"unknown dimension {dimension!r}; "
                               f"expected one of {sorted(DIMENSIONS)}")
    if grain is not None and grain not in GRAINS:
        raise UnknownDimension(f"unknown granularity {grain!r}; "
                               f"expected one of {sorted(GRAINS)}")
    if measure is not None and measure not in MEASURES:
        raise UnknownDimension(f"unknown measure {measure!r}; "
                               f"expected one of {sorted(MEASURES)}")


def _window(start: str | None, end: str | None) -> tuple[str, list]:
    clauses, params = [], []
    if start:
        clauses.append("order_date >= ?")
        params.append(start)
    if end:
        clauses.append("order_date <= ?")
        params.append(end)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), params


def series(path, measure="revenue", grain="month", start=None, end=None) -> dict:
    """A measure over time, ready to plot."""
    _check(grain=grain, measure=measure)
    expr, label = MEASURES[measure]
    where, params = _window(start, end)
    sql = (f"SELECT strftime('{GRAINS[grain]}',order_date) AS bucket, {expr} "
           f"FROM {TABLE}{where} GROUP BY bucket ORDER BY bucket")
    with _conn(path) as con:
        rows = con.execute(sql, params).fetchall()
    return {"measure": measure, "label": label, "grain": grain,
            "points": [{"x": r[0], "y": r[1]} for r in rows], "sql": sql}


def by_dimension(path, dimension="category", measure="revenue",
                 start=None, end=None, limit=20) -> dict:
    """A measure broken down by one dimension, largest first."""
    _check(dimension=dimension, measure=measure)
    expr, label = MEASURES[measure]
    where, params = _window(start, end)
    sql = (f"SELECT {dimension} AS k, {expr} AS v FROM {TABLE}{where} "
           f"GROUP BY k ORDER BY v DESC LIMIT ?")
    with _conn(path) as con:
        rows = con.execute(sql, [*params, int(limit)]).fetchall()
    return {"dimension": dimension, "dimension_label": DIMENSIONS[dimension],
            "measure": measure, "label": label,
            "points": [{"x": r[0], "y": r[1]} for r in rows], "sql": sql}


def top_products(path, measure="revenue", start=None, end=None, limit=10) -> dict:
    _check(measure=measure)
    expr, label = MEASURES[measure]
    where, params = _window(start, end)
    sql = (f"SELECT product_name AS k, {expr} AS v FROM {TABLE}{where} "
           f"GROUP BY k ORDER BY v DESC LIMIT ?")
    with _conn(path) as con:
        rows = con.execute(sql, [*params, int(limit)]).fetchall()
    return {"measure": measure, "label": label,
            "points": [{"x": r[0], "y": r[1]} for r in rows], "sql": sql}


def headline(path, start=None, end=None) -> dict:
    """The KPI row, each with a comparable figure for a preceding period.

    With a window selected, the comparison is the window of equal length
    immediately before it, so "change" means something.

    With no window selected the obvious comparison does not exist -- there is
    nothing before the data -- so the two halves of the dataset are compared
    instead, and `comparison_kind` says which was done. Reporting a change
    against an empty period, as "no window" would otherwise do, is worse than
    reporting none: every KPI would show a null change that looks like a bug.
    """
    with _conn(path) as con:
        lo, hi = con.execute(
            f"SELECT MIN(order_date), MAX(order_date) FROM {TABLE}").fetchone()
        explicit = bool(start or end)
        s, e = start or lo, end or hi
        exprs = ", ".join(x for x, _ in MEASURES.values())

        if explicit:
            kind = "preceding_window"
            span = _days(con, s, e)
            prev_start, prev_end = con.execute(
                "SELECT date(?, '-1 day', '-' || ? || ' day'), date(?, '-1 day')",
                (s, span, s)).fetchone()
        else:
            # Second half of the data against the first half.
            kind = "second_half_vs_first"
            mid = con.execute("SELECT date(?, '+' || ? || ' day')",
                              (s, _days(con, s, e) / 2)).fetchone()[0]
            prev_start, prev_end = s, mid
            s = con.execute("SELECT date(?, '+1 day')", (mid,)).fetchone()[0]

        cur = con.execute(
            f"SELECT {exprs} FROM {TABLE} WHERE order_date BETWEEN ? AND ?",
            (s, e)).fetchone()
        prv = con.execute(
            f"SELECT {exprs} FROM {TABLE} WHERE order_date BETWEEN ? AND ?",
            (prev_start, prev_end)).fetchone()

    out = []
    for i, (key, (_expr, label)) in enumerate(MEASURES.items()):
        now, before = cur[i], prv[i]
        change = None
        if now is not None and before:
            change = round((now - before) * 100.0 / before, 1)
        out.append({"key": key, "label": label, "value": now,
                    "previous": before, "change_pct": change})
    return {"window": {"start": s, "end": e},
            "comparison_window": {"start": prev_start, "end": prev_end},
            "comparison_kind": kind, "kpis": out}


def _days(con, s: str, e: str) -> int:
    return con.execute("SELECT julianday(?) - julianday(?)", (e, s)).fetchone()[0]


def policy_breaches(path, new_cap=0.10, returning_cap=0.20) -> dict:
    """Sales discounted beyond the documented ceiling for their segment.

    The ceilings are the ones written in docs/discount_policy.md. They are
    parameters rather than constants so that a different policy can be checked
    without editing code.
    """
    sql = (f"SELECT segment, COUNT(*) FROM {TABLE} "
           f"WHERE (segment='New' AND discount > ?) "
           f"   OR (segment='Returning' AND discount > ?) GROUP BY segment")
    with _conn(path) as con:
        rows = con.execute(sql, (new_cap, returning_cap)).fetchall()
        total = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    breaches = {r[0]: r[1] for r in rows}
    n = sum(breaches.values())
    return {"caps": {"New": new_cap, "Returning": returning_cap},
            "by_segment": breaches, "total": n, "of_rows": total,
            "share_pct": round(100.0 * n / total, 2) if total else 0.0,
            "sql": sql}


def overview(path, start=None, end=None) -> dict:
    """Everything the dashboard needs, in one round trip."""
    return {
        "headline": headline(path, start, end),
        "revenue_by_month": series(path, "revenue", "month", start, end),
        "units_by_month": series(path, "units", "month", start, end),
        "revenue_by_category": by_dimension(path, "category", "revenue", start, end),
        "revenue_by_region": by_dimension(path, "region", "revenue", start, end),
        "revenue_by_channel": by_dimension(path, "sales_channel", "revenue", start, end),
        "revenue_by_rep": by_dimension(path, "sales_rep", "revenue", start, end),
        "top_products": top_products(path, "revenue", start, end, 10),
        "policy": policy_breaches(path),
    }
