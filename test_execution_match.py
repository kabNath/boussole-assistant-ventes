"""Unit tests for every rule of run_evals.result_matches."""
import sys

import pandas as pd

from run_evals import result_matches

tests = []


def t(name, models, gold, expected, values_only=False):
    tests.append((name, [("sql", m) for m in models], gold, expected, values_only))


gold_pair = pd.DataFrame({"region": ["East", "West"], "q": [10, 20]})
gold_scalar = pd.DataFrame({"n": [42]})
gold_entity = pd.DataFrame({"region": ["East"], "q": [123]})

# exact (column names and row order do not matter)
t("exact", [pd.DataFrame({"r": ["West", "East"], "x": [20, 10]})], gold_pair, True)
t("exact, different values", [pd.DataFrame({"r": ["West", "East"], "x": [20, 11]})], gold_pair, False)
t("exact, rounding to 2 decimals", [pd.DataFrame({"a": [42.001]})], gold_scalar, True)

# scalar in numeric cells (extra columns)
t("scalar with extra columns", [pd.DataFrame({"month": ["2024-01"], "n": [42]})], gold_scalar, True)
t("scalar absent", [pd.DataFrame({"month": ["2024-01"], "n": [41]})], gold_scalar, False)
t("scalar in a text cell is not enough", [pd.DataFrame({"n": ["42"]})], gold_scalar, False)

# extra columns (projection): all reference columns present, same row count
t("extra column", [pd.DataFrame({"region": ["East", "West"], "q": [10, 20], "extra": [1, 2]})], gold_pair, True)
t("projection, missing column", [pd.DataFrame({"a": [1, 2]})], pd.DataFrame({"a": [1, 2], "b": [3, 4]}), False)
t("projection, different row count", [pd.DataFrame({"region": ["East"], "q": [10], "x": [1]})], gold_pair, False)

# entity only: the model returns just the entity column of a (entity, value) reference
t("entity only", [pd.DataFrame({"region": ["East"]})], gold_entity, True)
t("entity only, wrong entity", [pd.DataFrame({"region": ["West"]})], gold_entity, False)
t("entity only, sql-21 case: same single row, fewer columns",
  [pd.DataFrame({"region": ["West"]})], pd.DataFrame({"region": ["West"], "q": [3333]}), True)
t("entity only, rows count differs", [pd.DataFrame({"region": ["East", "West"]})], gold_entity, False)
t("numeric-only reference is not an entity", [pd.DataFrame({"x": [1]})], pd.DataFrame({"a": [1], "b": [2]}), False)

# values_only
t("values_only off", [pd.DataFrame({"a": [20], "b": [10], "c": ["East"]})], gold_pair, False)
t("values_only on", [pd.DataFrame({"a": ["West", "East", 20, 10, 5]})], gold_pair, True, values_only=True)
t("values_only on, missing value", [pd.DataFrame({"a": ["West", 20]})], gold_pair, False, values_only=True)

# sql-26: text labels ('Q1') instead of the quarter number; counts are right
q_gold = pd.DataFrame({"t": [1, 2, 3, 4], "n": [255, 245, 229, 268]})
q_model = pd.DataFrame({"quarter": ["Q1", "Q2", "Q3", "Q4"], "n": [255, 245, 229, 268]})
t("sql-26 labels, values_only=True", [q_model], q_gold, True, values_only=True)
t("sql-26 labels, values_only=False", [q_model], q_gold, False)
t("sql-26 labels, wrong counts, values_only=True", [q_model.assign(n=[255, 245, 229, 1])], q_gold, False, values_only=True)

# any one of several model queries is enough
t("several queries", [pd.DataFrame({"x": [0]}), pd.DataFrame({"n": [42]})], gold_scalar, True)
t("no query", [], gold_scalar, False)

failures = 0
for name, queries, gold, expected, values_only in tests:
    got = result_matches(queries, gold, values_only)
    if got != expected:
        failures += 1
        print(f"FAIL {name}: expected {expected}, got {got}")
print(f"{failures} failure(s)" if failures else f"test_execution_match: all OK ({len(tests)} tests)")
sys.exit(1 if failures else 0)
