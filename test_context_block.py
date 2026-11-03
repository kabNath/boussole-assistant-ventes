"""Metric filtering in semantic.context_block: the two margin definitions never appear together."""
import sys

import semantic

REF = "2024-01-01"
failures = []


def check(name, cond):
    if not cond:
        failures.append(name)
        print("FAIL", name)


def defs(q):
    block = semantic.context_block(q, REF)
    return "- estimated margin =" in block, "- margin rate =" in block, block


for q in ["In which region is the estimated margin the lowest?", "Which category has the highest margin?",
          "Total profit by sales rep", "Estimated margin in December 2023"]:
    amount, rate, block = defs(q)
    check(f"amount only: {q}", amount and not rate)
    check(f"rate formula hidden: {q}", "SUM(unit_price*quantity)" not in block.split("Dimensions:")[0])
    check(f"synonyms hidden: {q}", "margin %" not in block and "profit rate" not in block)

for q in ["Margin rate by sales channel", "What is the margin percentage per region?", "Margin % by category",
          "Profit ratio by rep", "What share of revenue is profit?"]:
    amount, rate, block = defs(q)
    check(f"rate only: {q}", rate and not amount)
    check(f"amount formula hidden: {q}", "ROUND(SUM(profit),2)" not in block.split("Dimensions:")[0])

for q in ["Revenue by region", "What percentage of orders were paid by Credit Card?", "How many sales yesterday?"]:
    amount, rate, _ = defs(q)
    check(f"no margin word, both hidden: {q}", not amount and not rate)

_, _, block = defs("Revenue by region")
check("other metrics kept", "- revenue =" in block and "- average basket =" in block)

print(f"{len(failures)} failure(s)" if failures else "test_context_block: all OK")
sys.exit(1 if failures else 0)
