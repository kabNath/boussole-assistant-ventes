"""Loads a sales CSV into the SQLite database 'sales.db', table 'sales'.

Usage:
    python load_data.py sales_data.csv                 # Kaggle 'Sales Data' dataset (Sale_Date, Sales_Rep, ...)
    python load_data.py "Sample - Superstore.csv"      # Superstore dataset (Order Date, Product Name, ...)
    python load_data.py data.csv --dayfirst            # dates in DD/MM/YYYY format

Column names are normalized (snake_case) then aligned to a common schema:
    order_date, sales, quantity, category, region, segment, product_name, product_id,
    + dataset-specific columns (sales_rep, unit_cost, unit_price, discount, payment_method, sales_channel...).
Derived columns if missing:
    product_name = 'Product <product_id>'
    profit       = (unit_price − unit_cost) × quantity   (estimated margin, if unit cost and unit price exist)
"""
import argparse
import re
import sqlite3

import pandas as pd

ALIASES = {
    "order_date": ["order_date", "sale_date", "date", "transaction_date", "invoice_date"],
    "sales": ["sales", "sales_amount", "amount", "revenue", "total", "total_amount"],
    "quantity": ["quantity", "quantity_sold", "qty", "units"],
    "category": ["category", "product_category"],
    "sub_category": ["sub_category", "subcategory"],
    "region": ["region", "zone", "territory"],
    "segment": ["segment", "customer_type", "customer_segment"],
    "product_name": ["product_name", "product", "item", "item_name"],
    "product_id": ["product_id", "sku", "item_id"],
    "customer_id": ["customer_id", "client_id"],
    "customer_name": ["customer_name", "customer", "client"],
    "order_id": ["order_id", "invoice_id", "transaction_id"],
    "profit": ["profit", "margin"],
    "discount": ["discount"],
    "unit_cost": ["unit_cost", "cost"],
    "unit_price": ["unit_price", "price"],
    "sales_rep": ["sales_rep", "salesperson", "seller", "rep"],
    "sales_channel": ["sales_channel", "channel"],
    "payment_method": ["payment_method", "payment"],
}
REQUIRED = ["order_date", "sales", "quantity"]
DROP = {"row_id", "postal_code", "region_and_sales_rep"}


def normalize(col: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", col.strip().lower()).strip("_")


def read_csv(path: str) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError("Cannot read the CSV (unknown encoding)")


def align(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [normalize(c) for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c in DROP])
    rename = {}
    for target, names in ALIASES.items():
        if target in df.columns:
            continue
        for n in names:
            if n in df.columns and n not in rename:
                rename[n] = target
                break
    df = df.rename(columns=rename)
    if "product_name" not in df.columns and "product_id" in df.columns:
        df["product_name"] = "Product " + df["product_id"].astype(str)
    if "profit" not in df.columns and {"unit_price", "unit_cost", "quantity"} <= set(df.columns):
        df["profit"] = ((df["unit_price"] - df["unit_cost"]) * df["quantity"]).round(2)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--db", default="sales.db")
    ap.add_argument("--dayfirst", action="store_true")
    args = ap.parse_args()

    df = align(read_csv(args.csv))
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Required columns missing: {missing}\nColumns found: {list(df.columns)}")

    for c in ("order_date", "ship_date"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], dayfirst=args.dayfirst, errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["order_date"])

    with sqlite3.connect(args.db) as con:
        df.to_sql("sales", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS idx_sales_date ON sales(order_date)")
        if "product_name" in df.columns:
            con.execute("CREATE INDEX IF NOT EXISTS idx_sales_product ON sales(product_name)")
    print(f"{len(df)} rows loaded into {args.db} (table 'sales'), {df.order_date.min()} -> {df.order_date.max()}")
    print("Columns:", ", ".join(df.columns))


if __name__ == "__main__":
    main()
