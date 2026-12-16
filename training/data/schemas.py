"""Schema variants, so that generalisation can be measured rather than assumed.

A model trained and evaluated on one table with one set of column names learns
that table. Whether it learned to answer business questions is a different
question, and answering it needs the same facts presented under schemas the
model has not seen.

Three variants, built from the one synthetic dataset:

  base        the application's own schema: a single `sales` table.
  renamed     the same rows, under different table and column names, with a
              different date format. Trains and tests vocabulary independence.
  normalised  the same rows split across `orders`, `products` and `reps`, so
              an answer needs joins the flat schemas never require.

`base` and `renamed` are for training. `normalised` is held out entirely: it
is the out-of-distribution schema, and nothing generated for training is ever
allowed to touch it.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class SchemaVariant:
    name: str
    split_role: str                     # "train" or "ood"
    table_sql: list[str]
    load_sql: list[str]
    description: str
    columns: dict[str, str] = field(default_factory=dict)

    def ddl(self) -> str:
        return "\n".join(self.table_sql)


BASE = SchemaVariant(
    name="base",
    split_role="train",
    description="The application's own schema: one flat sales table.",
    table_sql=[
        """CREATE TABLE sales (
  product_id INTEGER, order_date TEXT, sales_rep TEXT, region TEXT, sales REAL,
  quantity INTEGER, category TEXT, unit_cost REAL, unit_price REAL, segment TEXT,
  discount REAL, payment_method TEXT, sales_channel TEXT, product_name TEXT, profit REAL
)""",
        "CREATE INDEX idx_sales_date ON sales(order_date)",
    ],
    load_sql=["INSERT INTO sales SELECT * FROM src.sales"],
    columns={
        "product_id": "INTEGER", "order_date": "TEXT (YYYY-MM-DD)", "sales_rep": "TEXT",
        "region": "TEXT", "sales": "REAL (revenue of the order)", "quantity": "INTEGER",
        "category": "TEXT", "unit_cost": "REAL", "unit_price": "REAL",
        "segment": "TEXT (New or Returning)", "discount": "REAL (0 to 1)",
        "payment_method": "TEXT", "sales_channel": "TEXT", "product_name": "TEXT",
        "profit": "REAL (already computed per row)",
    },
)

RENAMED = SchemaVariant(
    name="renamed",
    split_role="train",
    description="The same rows under different names, and dates as DD/MM/YYYY.",
    table_sql=[
        """CREATE TABLE transactions (
  item_ref INTEGER, booked_on TEXT, account_manager TEXT, territory TEXT, revenue REAL,
  units INTEGER, family TEXT, cost_each REAL, price_each REAL, client_kind TEXT,
  rebate REAL, settlement TEXT, route TEXT, item_label TEXT, gross_margin REAL
)""",
        "CREATE INDEX idx_tx_date ON transactions(booked_on)",
    ],
    load_sql=[
        """INSERT INTO transactions SELECT product_id,
             substr(order_date,9,2) || '/' || substr(order_date,6,2) || '/' || substr(order_date,1,4),
             sales_rep, region, sales, quantity, category, unit_cost, unit_price, segment,
             discount, payment_method, sales_channel, product_name, profit FROM src.sales"""
    ],
    columns={
        "item_ref": "INTEGER", "booked_on": "TEXT (DD/MM/YYYY)", "account_manager": "TEXT",
        "territory": "TEXT", "revenue": "REAL", "units": "INTEGER", "family": "TEXT",
        "cost_each": "REAL", "price_each": "REAL", "client_kind": "TEXT (New or Returning)",
        "rebate": "REAL (0 to 1)", "settlement": "TEXT", "route": "TEXT",
        "item_label": "TEXT", "gross_margin": "REAL",
    },
)

NORMALISED = SchemaVariant(
    name="normalised",
    split_role="ood",
    description="Three tables; most questions need a join. Held out entirely.",
    table_sql=[
        """CREATE TABLE products (
  product_id INTEGER PRIMARY KEY, product_name TEXT, category TEXT,
  unit_cost REAL, unit_price REAL
)""",
        """CREATE TABLE reps (
  rep_id INTEGER PRIMARY KEY, rep_name TEXT, region TEXT
)""",
        """CREATE TABLE orders (
  order_id INTEGER PRIMARY KEY, order_date TEXT, product_id INTEGER, rep_id INTEGER,
  amount REAL, quantity INTEGER, segment TEXT, discount REAL,
  payment_method TEXT, sales_channel TEXT, profit REAL
)""",
        "CREATE INDEX idx_ord_date ON orders(order_date)",
    ],
    load_sql=[
        """INSERT INTO products
             SELECT product_id, MIN(product_name), MIN(category), AVG(unit_cost), AVG(unit_price)
             FROM src.sales GROUP BY product_id""",
        """INSERT INTO reps
             SELECT ROW_NUMBER() OVER (ORDER BY sales_rep, region), sales_rep, region
             FROM (SELECT DISTINCT sales_rep, region FROM src.sales)""",
        """INSERT INTO orders
             SELECT ROW_NUMBER() OVER (ORDER BY s.rowid), s.order_date, s.product_id, r.rep_id,
                    s.sales, s.quantity, s.segment, s.discount, s.payment_method,
                    s.sales_channel, s.profit
             FROM src.sales s
             JOIN reps r ON r.rep_name = s.sales_rep AND r.region = s.region""",
    ],
    columns={
        "orders.order_date": "TEXT (YYYY-MM-DD)", "orders.amount": "REAL",
        "orders.product_id": "INTEGER -> products.product_id",
        "orders.rep_id": "INTEGER -> reps.rep_id",
        "products.product_name": "TEXT", "products.category": "TEXT",
        "reps.rep_name": "TEXT", "reps.region": "TEXT",
    },
)

VARIANTS = {v.name: v for v in (BASE, RENAMED, NORMALISED)}
TRAIN_SCHEMAS = [v.name for v in VARIANTS.values() if v.split_role == "train"]
OOD_SCHEMAS = [v.name for v in VARIANTS.values() if v.split_role == "ood"]


# A second, independent instance of the same schema, filled from a dataset
# generated with a different seed.
#
# Matching a gold result on one database does not establish that two queries
# mean the same thing: a query that hardcodes a figure, filters on the wrong
# column whose values happen to coincide, or drops a condition that happens
# not to bind can return exactly the right rows. Running both against a second
# instance of the same schema, with different data, costs one more execution
# and catches every one of those, because a coincidence does not survive a
# change of data.
#
# The two instances share the schema, the column semantics and the period, and
# differ only in the rows. Anything that is genuinely a correct query for the
# question is correct on both.
INSTANCES = ("a", "b")


def build(variant: str, source_db: str | Path, out_db: str | Path) -> Path:
    """Materialises one schema variant from the synthetic dataset.

    The source is attached read-only and never written to: the variants are
    derived artefacts, and the dataset they come from stays the one thing
    everything else is checked against.
    """
    v = VARIANTS[variant]
    out = Path(out_db)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    # uri=True is required for the ATTACH below.
    #
    # The attach names the source as a `file:...?mode=ro` URI so the source
    # database cannot be written through this connection. SQLite only parses
    # that form when URI handling is enabled on the connection, and without it
    # the filename is taken literally -- producing "unable to open database:
    # file:/path?mode=ro". It happened to work on the machine this was written
    # on and failed on Python 3.13; the GPU machine runs 3.12, so this is not
    # a theoretical portability note.
    con = sqlite3.connect(out, uri=True)
    try:
        con.execute(f"ATTACH DATABASE 'file:{Path(source_db).as_posix()}?mode=ro' AS src", ())
        for stmt in v.table_sql:
            con.execute(stmt)
        for stmt in v.load_sql:
            con.execute(stmt)
        con.commit()
    finally:
        con.close()
    return out


def describe(variant: str) -> str:
    """The schema as a prompt sees it."""
    v = VARIANTS[variant]
    lines = [f"-- {v.description}", v.ddl()]
    return "\n".join(lines)
