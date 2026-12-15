"""One question, three schemas.

A question family writes its SQL once, in logical column names. A dialect
turns that into the physical SQL of one schema variant: different table and
column names, a different date format, and for the normalised variant the
joins that flat schemas do not need.

This is what lets the same family be generated for a schema the model trained
on and for one it has never seen, with the gold answer identical in both. The
alternative -- writing each family three times -- is how the three copies
quietly stop agreeing.
"""
from __future__ import annotations

from dataclasses import dataclass

LOGICAL = ["product_id", "date", "rep", "region", "revenue", "units", "category",
           "unit_cost", "unit_price", "segment", "discount", "payment", "channel",
           "product", "profit"]


@dataclass(frozen=True)
class Dialect:
    schema: str
    from_clause: str
    cols: dict[str, str]
    date_iso: str          # an expression yielding YYYY-MM-DD for the date column

    def c(self, logical: str) -> str:
        """The physical expression for a logical column."""
        if logical == "date_iso":
            return self.date_iso
        try:
            return self.cols[logical]
        except KeyError as e:
            raise KeyError(f"{self.schema}: no column for {logical!r}") from e

    def sql(self, template: str) -> str:
        """Fills {col} placeholders and the {from} clause of a template."""
        out = template.replace("{from}", self.from_clause)
        for name in LOGICAL + ["date_iso"]:
            out = out.replace("{" + name + "}", self.c(name))
        if "{" in out and "}" in out:
            left = out[out.index("{"):out.index("}") + 1]
            raise ValueError(f"{self.schema}: unresolved placeholder {left}")
        return " ".join(out.split())


BASE = Dialect(
    schema="base",
    from_clause="sales",
    date_iso="order_date",
    cols={"product_id": "product_id", "date": "order_date", "rep": "sales_rep",
          "region": "region", "revenue": "sales", "units": "quantity",
          "category": "category", "unit_cost": "unit_cost", "unit_price": "unit_price",
          "segment": "segment", "discount": "discount", "payment": "payment_method",
          "channel": "sales_channel", "product": "product_name", "profit": "profit"},
)

RENAMED = Dialect(
    schema="renamed",
    from_clause="transactions",
    # DD/MM/YYYY in storage; every comparison goes through the ISO form.
    date_iso="(substr(booked_on,7,4)||'-'||substr(booked_on,4,2)||'-'||substr(booked_on,1,2))",
    cols={"product_id": "item_ref", "date": "booked_on", "rep": "account_manager",
          "region": "territory", "revenue": "revenue", "units": "units",
          "category": "family", "unit_cost": "cost_each", "unit_price": "price_each",
          "segment": "client_kind", "discount": "rebate", "payment": "settlement",
          "channel": "route", "product": "item_label", "profit": "gross_margin"},
)

NORMALISED = Dialect(
    schema="normalised",
    from_clause=("orders o JOIN products p ON p.product_id = o.product_id "
                 "JOIN reps r ON r.rep_id = o.rep_id"),
    date_iso="o.order_date",
    cols={"product_id": "o.product_id", "date": "o.order_date", "rep": "r.rep_name",
          "region": "r.region", "revenue": "o.amount", "units": "o.quantity",
          "category": "p.category", "unit_cost": "p.unit_cost", "unit_price": "p.unit_price",
          "segment": "o.segment", "discount": "o.discount", "payment": "o.payment_method",
          "channel": "o.sales_channel", "product": "p.product_name", "profit": "o.profit"},
)

DIALECTS = {d.schema: d for d in (BASE, RENAMED, NORMALISED)}
