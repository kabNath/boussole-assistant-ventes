"""Unit tests for verify.py (numbers must come from SQL results, the question or document excerpts)."""
import sys

import pandas as pd

import verify

fails = []


def t(name, cond):
    if not cond:
        fails.append(name)
        print("FAIL", name)


def ok(text, df, evidence=()):
    return verify.check(text, [("q", df)], evidence)["ok"]


# existing behaviour
df = pd.DataFrame({"region": ["East", "West"], "revenue": [1234.5, 987.0]})
t("cell value accepted", ok("East made 1234.5.", df))
t("sum accepted", ok("Total: 2221.5.", df))
t("invented number refused", not ok("East made 5555.", df))
t("evidence accepted", ok("The limit is 20%.", df, ["maximum discount 20%"]))
t("no query -> ok", verify.check("Total 12345", [], [])["ok"])

# pairwise differences / percentage changes inside ONE column
d2 = pd.DataFrame({"month": ["2023-11", "2024-01"], "n": [100, 8]})
t("difference 92 accepted", ok("Sales fell by 92.", d2))
t("pct change -92 accepted", ok("A change of 92% compared with before.", d2))
t("pct change +1150 accepted", ok("That is +1150%.", d2))
t("number absent from every pairwise result refused", not ok("Sales fell by 57.", d2))
d3 = pd.DataFrame({"a": [100, 40], "b": [7, 1000]})
t("no cross-column difference (100-7=93)", not ok("The gap is 93.", d3))
t("difference inside column b", ok("The gap is 993.", d3))
t("pct change inside column a (-60%)", ok("Down 60%.", d3))
big = pd.DataFrame({"n": list(range(1, 14))})
big2 = pd.DataFrame({"n": [10 ** i for i in range(13)]})
t("13 rows: pairwise disabled", not ok("The gap is 90909090.", big2))
print(f"{len(fails)} failure(s)" if fails else "test_verify: all OK")
sys.exit(1 if fails else 0)
