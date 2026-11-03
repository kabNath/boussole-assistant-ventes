# Evaluation report — qwen2.5:7b — 2026-11-01 22:26

**9/12 passed (75.0%)**, average duration 44134 ms (median 44747 ms, average without refuse cases 44134 ms), numbers verified 10/11

Overlaps between tests and prompt examples: 0 · close examples withheld during the test: yes

| Type | Score |
|---|---|
| sql | 7/10 |
| docs | 1/1 |
| mixed | 1/1 |

| Tag | Score |
|---|---|
| category | 1/1 |
| comparison | 0/1 |
| discount | 1/1 |
| margin | 2/3 |
| month | 3/4 |
| quantity | 1/1 |
| quarter | 0/1 |
| region | 2/3 |
| rep | 1/1 |
| segment | 1/1 |
| series | 2/3 |
| upsell | 1/1 |
| week | 2/2 |

| Case | Result | Failures | Duration |
|---|---|---|---|
| sql-05 | FAIL | sql_exact, answer_names_top | 50231 ms |
| sql-07 | PASS |  | 53484 ms |
| sql-09 | PASS |  | 44604 ms |
| sql-15 | FAIL | numbers_verified (refused numbers: 92) | 54825 ms |
| sql-19 | PASS |  | 36216 ms |
| sql-20 | PASS |  | 23836 ms |
| sql-21 | PASS |  | 21566 ms |
| sql-22 | PASS |  | 25665 ms |
| sql-25 | PASS |  | 43627 ms |
| sql-26 | FAIL | sql_exact | 44890 ms |
| doc-06 | PASS |  | 78896 ms |
| mix-02 | PASS |  | 51763 ms |