# Demo dataset — entirely synthetic

Everything in this folder is generated. There is **no real commercial data**
here: no real customer, no real supplier, no real price list, no real sales
figure. Every row comes from `tools/make_demo_dataset.py` run with a fixed seed,
and regenerating with the same seed reproduces the file byte for byte.

```bash
python tools/make_demo_dataset.py                                   # demo/demo_sales.csv
python load_data.py demo/demo_sales.csv --db demo/demo_sales.db     # demo/demo_sales.db
```

Generated on 2026-12-15 with the default seed `20261215`:
3651 rows, 2023-01-01 → 2024-12-31, 15 columns, identical schema to `sales.db`.

## Why a second dataset rather than a replacement

`sales.db` is the database the evaluation baselines were measured on
(14/16 on `evals/cases_heldout2.json`). Replacing it would change every gold
answer and silently invalidate that comparison. This dataset is **parallel**:
use it for the public demo, keep `sales.db` for the evaluations until a
deliberate, documented migration.

## What is in the data, and why

The structure is put there on purpose, so that an assistant answering questions
about it has something to find:

| Property | As generated |
|---|---|
| Revenue 2023 → 2024 | 8,065,178 → 8,887,590 (+10.2%) |
| Orders | 1773 → 1878 |
| Online share of units | 47.1% (2023) → 49.9% (2024) |
| Quarterly Online share | 44.6% → 56.1%, **not monotonic** (2024Q2 dips to 42.9%) |
| Peak months (units) | 2024-11, 2024-12, 2023-12 |
| Trough months | 2024-06, 2023-06 |
| Average discount by rep | Charlie 8.30%, Eve 7.86%, Bob 7.03%, David 6.85%, Alice 6.15% |
| Discounts outside policy | 53 rows (19 New, 34 Returning) |

The discount ceilings follow `docs/discount_policy.md` — 10% for New, 20% for
Returning — and the 53 breaches are deliberate, so a compliance question has a
real answer instead of an empty result set.

The non-monotonic quarterly Online share is also deliberate: an assistant that
reports "the Online share is rising every quarter" is wrong, and the dataset
should be able to catch that.

## Safe to publish

This dataset, the three `docs/*.md` sheets (each marked "fictional demo
document") and the code are publishable as they stand. See the confidentiality
audit for what must stay out if real data is ever loaded into this project.
