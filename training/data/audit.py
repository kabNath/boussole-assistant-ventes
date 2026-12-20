"""Audits the built datasets: contamination, structural diversity, coverage.

Counting examples says nothing about whether a dataset teaches anything. This
reports the four things that decide that, and fails when one of them is wrong:

  contamination  no question, query or family/schema pair shared where it
                 should not be, across train, val and test
  diversity      the SQL is structurally varied -- aggregates, grouping,
                 ordering, limits, filters, joins, CTEs, window functions,
                 subqueries -- rather than one shape repeated
  coverage       every family, schema, kind and difficulty actually present
  execution      every gold query still runs and still returns what was
                 recorded when it was built

    python training/data/audit.py
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from build import fingerprint, norm_sql, run_sql   # noqa: E402

sys.path.insert(0, str(ROOT / "training" / "rlvr"))
import rewards as RW                                # noqa: E402

# A structural feature is something that changes what the query has to do, not
# how it is spelled. These are what "varied SQL" has to mean to be worth
# claiming.
FEATURES = {
    "aggregate": r"\b(sum|count|avg|min|max)\s*\(",
    "group_by": r"\bgroup\s+by\b",
    "order_by": r"\border\s+by\b",
    "limit": r"\blimit\b",
    "where": r"\bwhere\b",
    "having": r"\bhaving\b",
    "join": r"\bjoin\b",
    "cte": r"\bwith\b\s+\w+\s+as\s*\(",
    "subquery": r"\(\s*select\b",
    "window": r"\bover\s*\(",
    "date_fn": r"\bstrftime\s*\(|\bsubstr\s*\(",
    "arithmetic": r"[-+*/]\s*(sum|count|avg|\d|\()",
    "distinct": r"\bdistinct\b",
    "case": r"\bcase\s+when\b",
    "nullif": r"\bnullif\s*\(|\bcoalesce\s*\(",
}


def features_of(sql: str) -> set[str]:
    s = norm_sql(sql)
    return {name for name, pat in FEATURES.items() if re.search(pat, s)}


def shape_of(sql: str) -> str:
    """The query's skeleton: its features, sorted. Two queries with the same
    skeleton exercise the same abilities however different their columns."""
    return ",".join(sorted(features_of(sql))) or "(none)"


def load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "training" / "datasets"))
    ap.add_argument("--recheck-sql", action="store_true", default=True,
                    help="re-execute every gold query against its schema")
    args = ap.parse_args()
    d = Path(args.dir)

    splits = {s: load(d / f"core_{s}.jsonl") for s in ("train", "val", "test")}
    if not splits["train"]:
        print(f"audit: nothing at {d}. Run: python training/data/build.py", file=sys.stderr)
        return 2
    failures: list[str] = []
    print(f"Dataset audit -- {d}\n")

    # ---------------------------------------------------------- contamination
    print("Contamination")
    def keyset(recs, fn):
        return {fn(r) for r in recs if fn(r) is not None}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        qa = keyset(splits[a], lambda r: r["question"].strip().lower())
        qb = keyset(splits[b], lambda r: r["question"].strip().lower())
        sa = keyset(splits[a], lambda r: norm_sql(r["sql"]) if r.get("sql") else None)
        sb = keyset(splits[b], lambda r: norm_sql(r["sql"]) if r.get("sql") else None)
        shared_q, shared_s = qa & qb, sa & sb
        ok = not shared_q and not shared_s
        print(f"  {a:<5} vs {b:<5} questions shared {len(shared_q):<3} queries shared {len(shared_s):<3} "
              f"{'OK' if ok else 'FAIL'}")
        if shared_q:
            failures.append(f"{len(shared_q)} question(s) shared between {a} and {b}: "
                            f"{sorted(shared_q)[0][:60]}")
        if shared_s:
            failures.append(f"{len(shared_s)} query(ies) shared between {a} and {b}")

    train_pairs = {(r["family"], r["schema"]) for r in splits["train"]}
    test_pairs = {(r["family"], r["schema"]) for r in splits["test"]}
    overlap = train_pairs & test_pairs
    print(f"  family+schema pairs: train {len(train_pairs)}, test {len(test_pairs)}, "
          f"overlapping {len(overlap)} {'OK' if not overlap else 'FAIL'}")
    if overlap:
        failures.append(f"family+schema pairs in both train and test: {sorted(overlap)[:4]}")

    # the answer itself must not be memorisable from training
    train_fp = {r["result"]["fingerprint"] for r in splits["train"]
                if r.get("result") and r["result"].get("fingerprint")}
    test_fp = [r for r in splits["test"]
               if r.get("result") and r["result"].get("fingerprint") in train_fp]
    print(f"  identical result sets in train and test: {len(test_fp)}"
          f" ({100 * len(test_fp) / max(1, len(splits['test'])):.0f}% of test)")
    if len(test_fp) > 0.25 * len(splits["test"]):
        failures.append(f"{len(test_fp)} test items have a result set that also appears in training; "
                        "the answer could be produced from memory")

    # ------------------------------------------------------------- diversity
    print("\nStructural diversity (training SQL)")
    sqls = [r["sql"] for r in splits["train"] if r.get("sql")]
    feat = Counter()
    for s in sqls:
        feat.update(features_of(s))
    for name in FEATURES:
        n = feat[name]
        print(f"  {name:<11} {n:>4}  {100 * n / max(1, len(sqls)):>5.1f}% of queries")
    shapes = Counter(shape_of(s) for s in sqls)
    top_share = 100 * shapes.most_common(1)[0][1] / max(1, len(sqls))
    print(f"  distinct query shapes: {len(shapes)}; most common covers {top_share:.1f}%")
    if len(shapes) < 8:
        failures.append(f"only {len(shapes)} distinct query shapes: the SQL is not structurally varied")
    if top_share > 55:
        failures.append(f"one query shape covers {top_share:.0f}% of training SQL")
    missing = [n for n in ("group_by", "order_by", "limit", "cte", "subquery", "date_fn", "having")
               if feat[n] == 0]
    if missing:
        failures.append(f"no training query uses: {', '.join(missing)}")

    # -------------------------------------------------------------- coverage
    print("\nCoverage")
    for split, recs in splits.items():
        kinds = Counter(r["kind"] for r in recs)
        schemas = Counter(r["schema"] for r in recs)
        fams = Counter(r["family"] for r in recs)
        print(f"  {split:<5} n={len(recs):<4} kinds={dict(kinds)} schemas={dict(schemas)} "
              f"families={len(fams)}")
    for kind in ("sql", "abstain", "refuse", "clarify"):
        in_test = sum(1 for r in splits["test"] if r["kind"] == kind)
        if in_test == 0:
            failures.append(f"the test split has no {kind!r} item: that behaviour is unmeasured")

    ood = [r for r in splits["test"] if r["schema"] == "normalised"]
    print(f"  out-of-distribution schema in test: {len(ood)} item(s), "
          f"{len({r['family'] for r in ood})} families")
    if len(ood) < 20:
        failures.append(f"only {len(ood)} items on the unseen schema: schema transfer is barely measured")
    joins = sum(1 for r in ood if r.get("sql") and "join" in features_of(r["sql"]))
    print(f"  of those, needing a join: {joins}")

    # How much discriminating power the second instance actually has.
    #
    # A second instance only catches a coincidence where the right answer
    # DIFFERS between the two databases. Where a question has the same answer
    # on both -- and some legitimately do -- running the query twice proves
    # nothing, and counting those items as "checked on two instances" would
    # overstate what was verified. So what is reported is the number of items
    # where the check can bite, not the number where it ran.
    print("\nSecond-instance discriminating power")
    every = [r for rows in splits.values() for r in rows]
    with_b = [r for r in every if r.get("result_b") and r.get("result")]
    sql_items = [r for r in every if r.get("sql")]
    if not with_b:
        print("  no second instance recorded: every query was checked on one database only,")
        print("  so a query that is right by coincidence cannot be detected in this build")
    else:
        def differs(r):
            return r["result"]["fingerprint"] != r["result_b"]["fingerprint"]

        differing = [r for r in with_b if differs(r)]
        same = len(with_b) - len(differing)
        share = len(differing) / len(with_b)
        print(f"  {len(with_b)} of {len(sql_items)} gold queries ran on both instances")
        print(f"  {len(differing)} answer differently on the second instance -- there a "
              f"hardcoded or accidentally-right query is detectable")
        print(f"  {same} answer the same on both -- there the second instance proves nothing")
        print(f"  discriminating share: {share:.1%}")
        if share < 0.5:
            failures.append(f"the second instance discriminates on only {share:.1%} of queries: "
                            "most items would still pass a hardcoded answer")
        by_fam = {}
        for r in with_b:
            counts = by_fam.setdefault(r["family"], [0, 0])
            counts[1] += 1
            if differs(r):
                counts[0] += 1
        blind = sorted(f for f, (good, _n) in by_fam.items() if good == 0)
        if blind:
            print(f"  families the check is blind to: {', '.join(blind)}")

    # ------------------------------------------------------------- execution
    if args.recheck_sql:
        print("\nExecution recheck (every gold query, against its own schema)")
        work = d / "_schemas"
        checked = drifted = errored = rounding = 0
        for split, recs in splits.items():
            by_schema: dict[str, list[dict]] = {}
            for r in recs:
                if r.get("sql"):
                    by_schema.setdefault(r["schema"], []).append(r)
            for schema, items in by_schema.items():
                db = work / f"{schema}.db"
                if not db.is_file():
                    failures.append(f"{db} is missing; rebuild with training/data/build.py")
                    continue
                con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
                try:
                    for r in items:
                        checked += 1
                        try:
                            _cols, rows, _n = run_sql(con, r["sql"])
                        except sqlite3.Error as e:
                            errored += 1
                            failures.append(f"{split}/{r['family']}/{schema}: {e}")
                            continue
                        # Compared with the same notion of equality the reward
                        # uses. An exact fingerprint check reported four items
                        # as drifted whose only difference was the last digit
                        # of a ROUND(AVG(...),2) tie, which SQLite resolves
                        # differently between versions. That is a fact about
                        # SQLite, not about the dataset.
                        if r.get("result"):
                            stored = r["result"]["rows"]
                            whole = len(stored) >= r["result"]["n_rows"]
                            if whole and not RW.result_matches(rows, stored):
                                drifted += 1
                                failures.append(
                                    f"{split}/{r['family']}/{schema}: result differs from what was "
                                    "recorded at build time")
                            elif whole and fingerprint(rows) != r["result"]["fingerprint"]:
                                rounding += 1
                finally:
                    con.close()
        print(f"  {checked} queries re-executed, {errored} errored, {drifted} drifted")
        if rounding:
            print(f"  {rounding} differ only in the last recorded digit (a SQLite rounding tie, "
                  f"absorbed by the comparison tolerance of {RW.ATOL})")

    print()
    if failures:
        print(f"audit: {len(failures)} problem(s)", file=sys.stderr)
        for f in failures[:15]:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("audit: contamination, diversity, coverage and execution all pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
