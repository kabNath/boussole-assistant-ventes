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
# --- comma-grouped thousands (regression, 2026-12-15) ----------------------
# "1,204,330.50" is the commonest English format. _NUM did not accept the comma
# as a group separator, so extract_claims returned nothing, check() reported
# ok=True with checked=0, and a fabricated figure passed verification silently.
t("comma thousands are extracted",
  verify.extract_claims("Revenue was 1,204,330.50.") != [])
t("multi-group comma offers the grouped reading",
  1204330.0 in verify.parse_number("1,204,330"))
t("single-group comma still offers both readings",
  set(verify.parse_number("45,000")) == {45.0, 45000.0})
t("french decimal comma unchanged",
  verify.parse_number("3,5") == [3.5])
t("fabricated comma figure is unsupported",
  verify.check("Total revenue was 9,999,999.99.",
               [("q", pd.DataFrame({"v": [1204330.50]}))])["unsupported"] != [])
t("correct comma figure is supported",
  verify.check("Total revenue was 1,204,330.50.",
               [("q", pd.DataFrame({"v": [1204330.50]}))])["unsupported"] == [])

print(f"{len(fails)} failure(s)" if fails else "test_verify: all OK")
sys.exit(1 if fails else 0)
