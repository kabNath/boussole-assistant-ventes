"""Generates demo sales with the same schema as the Kaggle 'Sales Data' dataset (sales_data.csv):
Product_ID, Sale_Date, Sales_Rep, Region, Sales_Amount, Quantity_Sold, Product_Category, Unit_Cost,
Unit_Price, Customer_Type, Discount, Payment_Method, Sales_Channel.

Covers 2024-01-01 -> today, ~6 sales per day, to test "today" with real rows.
Usage: python generate_sample_data.py [output.csv]
"""
import random
import sys
from datetime import date, timedelta

import pandas as pd

REPS = ["Alice", "Bob", "Charlie", "David", "Eve"]
REGIONS = ["North", "South", "East", "West"]
CATEGORIES = {"Electronics": (300, 2500, 0.25), "Furniture": (150, 1800, 0.18), "Clothing": (20, 300, 0.45), "Food": (5, 80, 0.3)}
PAYMENTS = ["Credit Card", "Cash", "Bank Transfer"]
CHANNELS = ["Online", "Retail"]


def generate(end=None, start=date(2024, 1, 1), seed=42):
    rng = random.Random(seed)
    end = end or date.today()
    products = {pid: rng.choice(list(CATEGORIES)) for pid in range(1001, 1101)}
    rep_skill = {r: rng.uniform(0.8, 1.25) for r in REPS}
    rows, day = [], start
    while day <= end:
        n = max(1, int(rng.gauss(6 if day.weekday() < 5 else 3, 2)))
        for _ in range(n):
            pid = rng.choice(list(products))
            cat = products[pid]
            lo, hi, margin = CATEGORIES[cat]
            cost = round(rng.uniform(lo, hi), 2)
            price = round(cost * (1 + margin + rng.uniform(-0.1, 0.15)), 2)
            qty = rng.randint(1, 49)
            disc = rng.choice([0, 0, 0.05, 0.1, 0.15, 0.2, 0.3])
            rep = rng.choice(REPS)
            amount = round(price * qty * (1 - disc) * rep_skill[rep] ** 0.2, 2)
            rows.append({
                "Product_ID": pid, "Sale_Date": day.isoformat(), "Sales_Rep": rep, "Region": rng.choice(REGIONS),
                "Sales_Amount": amount, "Quantity_Sold": qty, "Product_Category": cat, "Unit_Cost": cost,
                "Unit_Price": price, "Customer_Type": rng.choice(["New", "Returning", "Returning"]),
                "Discount": disc, "Payment_Method": rng.choice(PAYMENTS), "Sales_Channel": rng.choice(CHANNELS),
            })
        day += timedelta(days=1)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "sample_sales.csv"
    df = generate()
    df.to_csv(out, index=False)
    print(f"{len(df)} rows written to {out} ({df.Sale_Date.min()} -> {df.Sale_Date.max()})")
