"""Fully synthetic sales dataset for the public demo of Boussole.

No real commercial data, no customer names, no supplier names: every row is
generated from a fixed seed by the rules below. The point is a dataset that can
be shown publicly, that is reproducible byte-for-byte, and that still carries
enough structure for the assistant's answers to be interesting rather than flat.

Output is the Kaggle "Sales Data" column layout, so the existing loader builds
the database with no change:

    python tools/make_demo_dataset.py                       # -> demo/demo_sales.csv
    python load_data.py demo/demo_sales.csv --db demo/demo_sales.db

Deliberately NOT a replacement for sales.db: the evaluation baselines (14/16 on
cases_heldout2) were measured on that database, and swapping it would silently
invalidate the comparison. This is a second, parallel dataset.

Structure put in on purpose, so business questions have real answers:
  - two full years (2023 and 2024), which makes year-over-year questions work;
  - a Christmas peak and a January trough, stronger on Electronics and Clothing;
  - the Online share drifts upward across the two years (47.1% in 2023 ->
    49.9% in 2024 as generated). Quarterly it is noisy -- 2024Q2 dips to 42.9%
    before 2024Q4 reaches 56.1% -- so the trend is honest at year granularity
    and a trap at quarter granularity, which is the point;
  - sales reps differ in volume and in how much discount they give;
  - discounts follow docs/discount_policy.md (New: 10% ceiling without
    approval, Returning: 20%), with a small, known number of deliberate
    breaches so the compliance question is not vacuous.

Standard library only: no pandas, no numpy.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

REPS = ["Alice", "Bob", "Charlie", "David", "Eve"]
REGIONS = ["North", "South", "East", "West"]
PAYMENTS = ["Credit Card", "Cash", "Bank Transfer"]

# category -> (unit cost low, unit cost high, base margin, seasonal amplitude)
CATEGORIES = {
    "Electronics": (300.0, 2500.0, 0.25, 0.55),
    "Furniture":   (150.0, 1800.0, 0.18, 0.20),
    "Clothing":    ( 20.0,  300.0, 0.45, 0.45),
    "Food":        (  5.0,   80.0, 0.30, 0.10),
}
REP_VOLUME   = {"Alice": 1.18, "Bob": 1.00, "Charlie": 0.86, "David": 1.05, "Eve": 0.93}
REP_DISCOUNT = {"Alice": 0.85, "Bob": 1.00, "Charlie": 1.25, "David": 0.95, "Eve": 1.10}
REGION_W     = {"North": 1.10, "South": 0.92, "East": 0.98, "West": 1.00}
POLICY_CAP   = {"New": 0.10, "Returning": 0.20}
BREACH_RATE  = 0.015          # deliberate, documented policy breaches


def seasonal(day: date, amplitude: float) -> float:
    """1.0 on an average day; December peak, January trough."""
    m = day.month
    base = 1.0 + amplitude * math.cos(2 * math.pi * (m - 12) / 12.0)
    if m == 1:
        base *= 0.80
    return max(0.25, base)


def online_share(day: date, start: date, end: date) -> float:
    span = max(1, (end - start).days)
    return 0.42 + 0.13 * ((day - start).days / span)


def generate(start: date, end: date, seed: int):
    rng = random.Random(seed)
    cats = list(CATEGORIES)
    products = {pid: cats[(pid - 1001) % len(cats)] for pid in range(1001, 1101)}
    rows, breaches = [], 0
    day = start
    while day <= end:
        weekday = day.weekday()
        volume = 8.0 if weekday < 5 else 4.5
        n = max(1, int(rng.gauss(volume * seasonal(day, 0.25), 2.0)))
        for _ in range(n):
            pid = rng.choice(list(products))
            cat = products[pid]
            lo, hi, margin, amp = CATEGORIES[cat]
            if rng.random() > seasonal(day, amp) / (1.0 + amp):
                continue                                   # category seasonality
            rep = rng.choices(REPS, weights=[REP_VOLUME[r] for r in REPS])[0]
            region = rng.choices(REGIONS, weights=[REGION_W[r] for r in REGIONS])[0]
            segment = "Returning" if rng.random() < 0.70 else "New"

            cost = round(rng.uniform(lo, hi), 2)
            price = round(cost * (1.0 + margin + rng.uniform(-0.06, 0.14)), 2)
            qty = max(1, int(rng.lognormvariate(1.6, 0.8)))
            qty = min(qty, 49)

            cap = POLICY_CAP[segment]
            disc = round(min(cap, max(0.0, rng.gauss(0.07, 0.05)) * REP_DISCOUNT[rep]), 2)
            if rng.random() < BREACH_RATE:                 # documented breaches
                disc = round(cap + rng.uniform(0.03, 0.12), 2)
                breaches += 1

            channel = "Online" if rng.random() < online_share(day, start, end) else "Retail"
            amount = round(price * qty * (1.0 - disc), 2)
            rows.append({
                "Product_ID": pid,
                "Sale_Date": day.isoformat(),
                "Sales_Rep": rep,
                "Region": region,
                "Sales_Amount": amount,
                "Quantity_Sold": qty,
                "Product_Category": cat,
                "Unit_Cost": cost,
                "Unit_Price": price,
                "Customer_Type": segment,
                "Discount": disc,
                "Payment_Method": rng.choice(PAYMENTS),
                "Sales_Channel": channel,
            })
        day += timedelta(days=1)
    return rows, breaches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo/demo_sales.csv")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args()

    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    rows, breaches = generate(start, end, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rev = sum(r["Sales_Amount"] for r in rows)
    print(f"{len(rows)} rows -> {out}  ({start} -> {end}, seed {a.seed})")
    print(f"  revenue {rev:,.2f} | deliberate policy breaches: {breaches} "
          f"({100*breaches/len(rows):.2f}%)")
    print("  next:  python load_data.py", out, "--db demo/demo_sales.db")


if __name__ == "__main__":
    main()
