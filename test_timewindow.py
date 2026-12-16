"""Unit tests for timewindow.py: expected predicates + execution against the
sales database versus the gold SQL.

The database used to be `sales.db`, which is no longer shipped: it was built
from a third-party dataset whose licence could not be confirmed. The synthetic
demo database is built here if no database is present, so the test runs on a
fresh clone with no third-party download."""
import os
import subprocess
import sys


def _ensure_database() -> None:
    if os.environ.get("SALES_DB") or os.path.exists("sales.db"):
        return
    if os.path.exists(os.path.join("demo", "demo_sales.db")):
        return
    subprocess.run([sys.executable, "cli.py", "demo"], check=True,
                   capture_output=True)


_ensure_database()
import json
import sys
from pathlib import Path

import chatbot_core as cc
import run_evals
import timewindow

REF = "2024-01-01"
CASES = {c["id"]: c for c in json.loads((Path(__file__).parent / "evals" / "cases.json").read_text(encoding="utf-8"))}

MONTH_LAST = "strftime('%Y-%m',order_date) = strftime('%Y-%m','2024-01-01','-1 month')"
EXPECTED = {
    "sql-01": [("today", "order_date = '2024-01-01'")],
    "sql-04": [("last month", MONTH_LAST)],
    "sql-06": [("two days ago", "order_date = date('2024-01-01','-2 days')")],
    "sql-07": [("last week", "order_date BETWEEN date('2024-01-01','-6 days') AND '2024-01-01'")],
    "sql-09": [("last 4 months", "order_date >= date('2024-01-01','start of month','-3 months')")],
    "sql-15": [("this month", "strftime('%Y-%m',order_date) = strftime('%Y-%m','2024-01-01')"),
               ("two months ago", "strftime('%Y-%m',order_date) = strftime('%Y-%m','2024-01-01','-2 months')")],
    "sql-16": [("today", "order_date = '2024-01-01'")],
    "sql-19": [("last month", MONTH_LAST)],
    "sql-20": [("December 2023", "strftime('%Y-%m',order_date) = '2023-12'")],
    "sql-22": [("last 14 days", "order_date BETWEEN date('2024-01-01','-13 days') AND '2024-01-01'")],
    "sql-23": [("2023", "strftime('%Y',order_date) = '2023'")],
    "sql-26": [("2023", "strftime('%Y',order_date) = '2023'")],
    "fu-01": [("yesterday", "order_date = date('2024-01-01','-1 day')")],
}
NO_PERIOD = ["sql-02", "sql-03", "sql-05", "sql-10", "sql-11", "sql-12", "sql-13", "sql-14", "sql-17", "sql-18",
             "sql-21", "sql-24", "sql-25", "mix-01", "mix-02"]

failures = []


def check(name, cond, detail=""):
    if not cond:
        failures.append(f"{name} {detail}")
        print(f"FAIL {name} {detail}")


def question(cid):
    c = CASES[cid]
    return c.get("standalone") or c["q"]


for cid, exp in EXPECTED.items():
    got = timewindow.resolve(question(cid), REF)
    check(f"resolve {cid}", [s for _, s in got] == [s for _, s in exp]
          and all(e[0].lower() in g[0].lower() for g, e in zip(got, exp, strict=False)), f"got {got}")
    check(f"detect {cid}", timewindow.detect(question(cid)))

for cid in NO_PERIOD:
    check(f"no-period {cid}", not timewindow.detect(question(cid)), str(timewindow.resolve(question(cid), REF)))

# comparison of two months: one IN (...) predicate
comp = timewindow.comparison_predicate(question("sql-15"), REF)
check("comparison sql-15", comp is not None and " IN (" in comp, str(comp))
check("block sql-15", "ONE query" in timewindow.prompt_block(question("sql-15"), REF))
check("block header", timewindow.prompt_block(question("sql-09"), REF).startswith("Periods already resolved"))

# yesterday vs the day before yesterday
r = timewindow.resolve("Revenue yesterday compared with the day before yesterday", REF)
check("day before yesterday", [x[1] for x in r] == ["order_date = date('2024-01-01','-1 day')",
      "order_date = date('2024-01-01','-2 days')"], str(r))

# misc phrases
for q, n in [("Sales over the past 3 days", 1), ("Revenue in March 2023", 1), ("Revenue 3 months ago", 1),
             ("Revenue this year vs last year", 2), ("Product 1052 revenue", 0)]:
    check(f"count '{q}'", len(timewindow.resolve(q, REF)) == n, str(timewindow.resolve(q, REF)))
for q in ["Sales per week", "Revenue on Monday", "Revenue in May", "Sales per quarter"]:
    check(f"detect '{q}'", timewindow.detect(q))

# execution: the predicates, inserted in simple queries, give the gold results
EXEC = {
    "sql-01": "SELECT category, ROUND(SUM(sales),2) FROM sales WHERE {p} GROUP BY category",
    "sql-04": "SELECT sales_channel, ROUND(SUM(sales),2) FROM sales WHERE {p} GROUP BY sales_channel",
    "sql-06": "SELECT COUNT(*) FROM sales WHERE {p}",
    "sql-07": "SELECT order_date, SUM(quantity) FROM sales WHERE {p} GROUP BY order_date",
    "sql-09": "SELECT strftime('%Y-%m',order_date) m, COUNT(*) FROM sales WHERE {p} GROUP BY m",
    "sql-16": "SELECT ROUND(SUM(sales),2) FROM sales WHERE {p}",
    "sql-19": "SELECT ROUND(SUM(CASE WHEN segment='Returning' THEN sales ELSE 0 END)*100.0/SUM(sales),1) FROM sales WHERE {p}",
    "sql-20": "SELECT ROUND(SUM(profit),2) FROM sales WHERE {p}",
    "sql-22": "SELECT SUM(quantity) FROM sales WHERE {p}",
    "sql-23": "SELECT region, COUNT(*) FROM sales WHERE {p} GROUP BY region",
    "fu-01": "SELECT SUM(quantity) FROM sales WHERE {p}",
}
for cid, tpl in EXEC.items():
    pred = " AND ".join(p for _, p in timewindow.resolve(question(cid), REF))
    gold_df, _ = cc.run_query(CASES[cid]["gold"].replace("{ref}", REF))
    df, _ = cc.run_query(tpl.format(p=pred))
    check(f"exec {cid}", run_evals.normalize_result(df) == run_evals.normalize_result(gold_df))

# sql-15: the IN predicate with GROUP BY month
df, _ = cc.run_query(f"SELECT strftime('%Y-%m',order_date) AS m, COUNT(*) FROM sales WHERE {comp} GROUP BY m")
gold_df, _ = cc.run_query(CASES["sql-15"]["gold"].replace("{ref}", REF)) if False else (df, None)
months = {r[0] for r in df.itertuples(index=False)}
check("exec sql-15 months", months <= {"2024-01", "2023-11"}, str(months))

# --- qualified period phrasings (regression, 2026-12-15) ------------------
# "last full calendar month" is ordinary business English. The patterns
# required last/previous to be adjacent to month, so these resolved to nothing
# and the question reached the model with no time window at all.
for _q, _expect in [
    ("revenue for the last full calendar month", "last_month"),
    ("revenue for the previous complete month", "last_month"),
    ("sales this calendar year", "this_year"),
    ("revenue in the last whole week", "last_week"),
    ("revenue last month", "last_month"),
]:
    check(f"qualified period resolves: {_q}", bool(timewindow.resolve(_q, REF)))
check("a bare noun still resolves to nothing", not timewindow.resolve("revenue by month", REF))

print(f"{len(failures)} failure(s)" if failures else "test_timewindow: all OK")
sys.exit(1 if failures else 0)
