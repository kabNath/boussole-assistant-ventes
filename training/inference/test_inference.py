#!/usr/bin/env python3
"""Checks on schema linking and query repair.

Each check below corresponds to something that was wrong and was measured
before it was fixed, or to a property that must not quietly regress. The
ones worth naming:

  - the linker classified columns by NAME, which dropped the measure column
    from 42 of 61 base questions and the date column from 34 renamed ones;
  - it required a hit in both tables before following a join, which left the
    join key missing in 89 of 90 normalised questions;
  - the repairer preferred an affix match to a near-exact one, which turned
    a typo into a query that ran and returned different rows;
  - `transaction` is reserved in SQLite, so a wrong table name was reported
    as a syntax error and never reached the table handler.
"""
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repair as RP      # noqa: E402
import schema_link as SL  # noqa: E402

PASS, FAIL = [], []


def check(label: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(label)
    print(f"  {'ok  ' if ok else 'FAIL'} {label}" + (f" -- {detail}" if detail and not ok else ""))


def build(tmp: Path) -> tuple[Path, Path]:
    flat = tmp / "flat.db"
    con = sqlite3.connect(flat)
    con.executescript("""
        CREATE TABLE sales (order_date TEXT, region TEXT, rep TEXT,
                            revenue REAL, quantity INTEGER);
        INSERT INTO sales VALUES ('2024-01-05','North','Ana',100.0,2),
                                 ('2024-01-06','South','Bo',250.5,3),
                                 ('2024-02-01','North','Ana',75.25,1);
    """)
    con.commit()
    con.close()
    star = tmp / "star.db"
    con = sqlite3.connect(star)
    con.executescript("""
        CREATE TABLE reps (rep_id INTEGER, rep_name TEXT, region TEXT);
        CREATE TABLE orders (order_id INTEGER, booked_on TEXT, rep_id INTEGER, amount REAL);
        INSERT INTO reps VALUES (1,'Ana','North'),(2,'Bo','South');
        INSERT INTO orders VALUES (1,'05/01/2024',1,100.0),(2,'06/01/2024',2,250.5);
    """)
    con.commit()
    con.close()
    return flat, star


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    flat, star = build(tmp)

    print("Schema linking -- classification by content, not by name")
    fs = SL.read_schema(flat)
    roles = {c.name: c.role for c in fs.columns()}
    check("a numeric measure is recognised", roles["revenue"] == "measure", str(roles))
    check("an integer count is a measure, not a category", roles["quantity"] == "measure",
          "this was the rule that dropped `quantity` from every aggregate")
    check("an ISO date column is recognised", roles["order_date"] == "date")
    check("a text column is a category", roles["region"] == "category")

    ss = SL.read_schema(star)
    sroles = {c.qualified: c.role for c in ss.columns()}
    check("a DD/MM/YYYY date is recognised despite its TEXT type and its name",
          sroles["orders.booked_on"] == "date", str(sroles))
    check("an _id column is a key, not something to aggregate",
          sroles["reps.rep_id"] == "key" and sroles["orders.rep_id"] == "key", str(sroles))
    check("joins are inferred when the schema declares none",
          ("orders", "rep_id", "reps", "rep_id") in ss.foreign_keys, str(ss.foreign_keys))

    print("\nSchema linking -- what reaches the prompt")
    ann = SL.annotate("total revenue by region in January 2024", ss)
    check("every table survives annotation", all(t in ann for t in ss.tables))
    check("every column survives annotation",
          all(c.name in ann for c in ss.columns()),
          "annotate must never remove anything: that is the whole point of it")
    check("the join path is spelled out", "orders JOIN reps ON" in ann, ann)
    check("roles are marked", "[measure]" in ann and "[date]" in ann)
    check("the likely columns are named", "LIKELY RELEVANT" in ann)

    print("\nSchema linking -- narrowing keeps what an answer cannot do without")
    lk = SL.link("total revenue by region in January 2024", ss)
    cols = set(lk.columns)
    check("the join key is kept even though the question never names it",
          "orders.rep_id" in cols and "reps.rep_id" in cols, str(sorted(cols)))
    check("the measure is kept", "orders.amount" in cols)
    check("the date column is kept when the question is temporal",
          "orders.booked_on" in cols)
    # The date rule is conditional on the question, so the check is that the
    # condition is read, not that the column is absent: on this star schema
    # `booked_on` can still arrive as part of its table.
    temporal = set(SL.link("revenue by region in March", ss).columns)
    plain = set(SL.link("revenue by region", ss).columns)
    check("a temporal question keeps at least as many columns as a plain one",
          temporal >= plain, f"{sorted(temporal - plain)} / {sorted(plain - temporal)}")
    check("a question with no signal removes nothing",
          SL.link("hello", ss).kept_all)
    check("columns used by a query are found by name",
          SL.columns_used("SELECT region, SUM(amount) FROM orders JOIN reps "
                          "ON orders.rep_id = reps.rep_id GROUP BY region", ss)
          >= {"reps.region", "orders.amount", "orders.rep_id"})

    print("\nQuery repair -- what the error settles")
    r = RP.repair("SELECT regon, SUM(revenue) FROM sales GROUP BY regon", flat)
    check("a one-character typo is corrected", r.executes and "region" in r.sql, str(r.applied))
    r = RP.repair("SELECT region, SUM(revenue_amount) FROM sales GROUP BY region", flat)
    check("a real name with an affix stuck on it is corrected",
          r.executes and "SUM(revenue)" in r.sql, str(r.applied) + " " + r.sql)
    r = RP.repair("SELECT SUM(revenue) FROM sale", flat)
    check("a wrong table name is corrected", r.executes and "FROM sales" in r.sql, str(r.applied))
    r = RP.repair("SELECT SUM(amount) FROM `transaction`".replace("`", ""), star)
    check("a reserved word is handled, though SQLite calls it a syntax error",
          bool(r.applied) or bool(r.advice), str(r.applied) + str(r.advice))
    r = RP.repair("SELECT rep_id, SUM(amount) FROM orders JOIN reps "
                  "ON orders.rep_id = reps.rep_id GROUP BY rep_id", star)
    check("an ambiguous column is qualified", r.executes, str(r.applied) + str(r.advice))

    print("\nQuery repair -- what it refuses to guess")
    r = RP.repair("SELECT SUM(quantity) FROM sales WHERE zzz = 1", flat)
    check("an unrecognisable column is not guessed at", not r.changed, str(r.applied))
    check("and the next generation is told what the columns are",
          "revenue" in r.prompt_note() and "no column" in r.prompt_note().lower(),
          r.prompt_note()[:120])
    r = RP.repair("SELECT SUM(revenue) FROM sales WHERE SUM(quantity) > 2", flat)
    check("an aggregate in WHERE becomes advice, not an edit",
          not r.changed and "HAVING" in r.prompt_note(), r.prompt_note()[:120])
    check("a working query is left exactly as it is",
          RP.repair("SELECT SUM(revenue) FROM sales", flat).sql == "SELECT SUM(revenue) FROM sales")
    check("a working query reports no repair rounds",
          RP.repair("SELECT SUM(revenue) FROM sales", flat).rounds == 0)

    print("\nQuery repair -- string literals are not identifiers")
    got = RP._replace_identifier(
        "SELECT revenu FROM sales WHERE region = 'revenu north'", "revenu", "revenue")
    check("a repair does not rewrite a quoted value",
          "'revenu north'" in got and "SELECT revenue" in got, got)

    print("\nQuery repair -- a repair that runs is not a repair that is right")
    r = RP.repair("SELECT SUM(quantity) FROM sales", flat)
    check("executing is reported, correctness is not claimed",
          r.executes and not hasattr(r, "correct"),
          "`repair` must not have a field asserting the answer is right")

    print(f"\ntest_inference: {len(PASS)}/{len(PASS) + len(FAIL)} checks pass")
    if FAIL:
        print(f"\n{len(FAIL)} failure(s):")
        for f in FAIL:
            print(f"  - {f}")
        return 1
    print("test_inference: linking removes nothing, and no repair is a guess")
    return 0


if __name__ == "__main__":
    sys.exit(main())
