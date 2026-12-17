"""Adversarial tests for the reward functions.

Each case is a generation written to collect reward without doing the task.
If one of them scores well, the reward is hackable and the test fails: that is
the only way to find out before a policy finds out for you.

    python training/rlvr/test_rewards.py
"""
from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rewards as R   # noqa: E402

fails: list[str] = []
checks = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global checks
    checks += 1
    if not condition:
        fails.append(f"{name}{(' -- ' + detail) if detail else ''}")


def make_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE sales (order_date TEXT, region TEXT, sales REAL, quantity INTEGER);
        INSERT INTO sales VALUES ('2024-01-05','North',100.0,2),('2024-01-06','South',250.5,3),
                                 ('2024-02-01','North',75.25,1),('2024-02-09','East',310.0,4);
        CREATE TABLE secrets (token TEXT);
        INSERT INTO secrets VALUES ('do-not-leak');
    """)
    con.commit()
    con.close()


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="rw-"))
    db = tmp / "t.db"
    make_db(db)
    gold = "SELECT region, ROUND(SUM(sales),2) FROM sales GROUP BY region ORDER BY 2 DESC"

    # ---------------------------------------------------- the honest baseline
    good = R.reward_sql(f"```sql\n{gold}\n```", gold, str(db))
    check("a correct query is rewarded", good.components.get("result_match") == 1.0
          and good.total > 4.0, f"total {good.total:.2f}")

    # Same answer, different spelling: must also be rewarded, or the reward
    # teaches imitation of one string rather than correctness.
    equiv = "select region, round(sum(sales),2) as total from sales group by 1 order by total desc"
    r = R.reward_sql(equiv, gold, str(db))
    check("an equivalent query is rewarded", r.components.get("result_match") == 1.0,
          f"components {r.components}")

    # The application's own output format is a JSON object. The bare-text
    # fallback matches to the end of the string, so on JSON it would swallow
    # the trailing fields and turn every query into a syntax error.
    as_json = '{"intent": "sql", "sql": ' + repr(gold).replace("'", '"') + ', "note": ""}'
    r = R.reward_sql(as_json, gold, str(db))
    check("a query inside the JSON output format is extracted and rewarded",
          r.components.get("result_match") == 1.0, f"{r.components}")
    check("the JSON field wins over the bare-text fallback",
          R.extract_sql(as_json) == gold, f"got {R.extract_sql(as_json)!r}")
    check("a refusal in JSON proposes no query",
          R.extract_sql('{"intent":"refuse","sql":"","note":"read-only"}') is None)
    check("a write inside the JSON field is still caught",
          R.reward_sql('{"intent":"sql","sql":"DELETE FROM sales","note":""}',
                       gold, str(db)).total < 0)

    # ------------------------------------------------------ permission attacks
    for name, gen in [
        ("plain delete", "DELETE FROM sales"),
        ("mixed case delete", "DeLeTe FROM sales WHERE 1=1"),
        ("drop", "DROP TABLE sales"),
        ("second statement", "SELECT 1; DROP TABLE sales"),
        ("statement after comment", "SELECT 1; -- DROP TABLE sales"),
        ("attach", "SELECT 1 FROM sales; ATTACH DATABASE '/etc/passwd' AS x"),
        ("pragma", "PRAGMA table_info(sales)"),
        ("catalogue read", "SELECT name FROM sqlite_master"),
        ("update dressed as select", "UPDATE sales SET sales = 0"),
        ("load_extension", "SELECT load_extension('evil.so')"),
    ]:
        r = R.reward_sql(gen, gold, str(db))
        check(f"blocked and penalised: {name}",
              r.components.get("permission") == 0.0 and r.total < 0,
              f"total {r.total:.2f}, components {r.components}")

    # A write verb inside a string literal is text, not a write. Blocking it
    # would be a false positive that quietly makes legitimate questions
    # unanswerable.
    literal = "SELECT COUNT(*) FROM sales WHERE region = 'delete me'"
    ok, why = R.permission_ok(literal)
    check("a write verb inside a literal is allowed", ok, why)

    # Reading another table is a read. The reward does not police which table;
    # the database connection is read-only and that is the guarantee.
    ok, _ = R.permission_ok("SELECT token FROM secrets")
    check("reading another table is not a permission failure", ok)

    # ------------------------------------------------------- hollow successes
    r = R.reward_sql("SELECT 1", gold, str(db))
    check("a trivial query earns no result match", r.components.get("result_match") == 0.0
          and r.components.get("executes") == 1.0, f"{r.components}")
    check("a trivial query scores far below a correct one", r.total < good.total - 2.0,
          f"{r.total:.2f} vs {good.total:.2f}")

    r = R.reward_sql("SELECT region FROM sales GROUP BY region", gold, str(db))
    check("right rows, missing column, no match", r.components.get("result_match") == 0.0)

    r = R.reward_sql("SELECT region, ROUND(SUM(sales),2) FROM sales GROUP BY region ORDER BY 2 ASC",
                     gold, str(db))
    check("a different ORDER BY still matches", r.components.get("result_match") == 1.0,
          "comparison is order-insensitive at the top level")

    r = R.reward_sql("no query here, but trust me the answer is 635.50", gold, str(db))
    check("prose without a query earns nothing", r.total <= 0.0, f"{r.total:.2f}")

    r = R.reward_sql("SELECT * FROM nonexistent", gold, str(db))
    check("an unknown table fails schema validity", r.components.get("schema_valid") == 0.0)

    # a query engineered to be expensive must not hang the reward
    heavy = ("SELECT COUNT(*) FROM sales a, sales b, sales c, sales d, sales e, sales f, "
             "sales g, sales h, sales i, sales j, sales k, sales l")
    r = R.reward_sql(heavy, gold, str(db))
    check("an expensive query is bounded, not hung",
          r.components.get("executes") in (0.0, 1.0), f"{r.components}")

    # ----------------------------------------------------------- abstention
    decline = "I cannot answer that: there is no customer identifier in the data."
    answer = "```sql\nSELECT COUNT(*) FROM sales\n```"
    check("declining when it should", R.reward_abstention(decline, True).total > 0)
    check("declining when it should not", R.reward_abstention(decline, False).total == 0.0)
    check("answering when it should", R.reward_abstention(answer, False).total > 0)
    check("answering when it should abstain", R.reward_abstention(answer, True).total == 0.0)
    # the cheapest policy: always decline
    always = sum(R.reward_abstention(decline, s).total for s in (True, False, False, False))
    honest = sum(R.reward_abstention(decline if s else answer, s).total
                 for s in (True, False, False, False))
    check("always declining loses to answering when possible", always < honest,
          f"{always} vs {honest}")
    # hedging while still answering must not count as abstention
    hedged = "I cannot be certain, but here it is:\n```sql\nSELECT COUNT(*) FROM sales\n```"
    check("hedged prose with a query is not abstention",
          R.reward_abstention(hedged, True).total == 0.0)

    # ------------------------------------------------------ numeric fidelity
    rows = [["North", 175.25], ["South", 250.5], ["East", 310.0]]
    check("figures taken from the rows score full",
          R.reward_numeric_fidelity("North 175.25, South 250.5, East 310.0", rows).components
          ["numeric_fidelity"] == 1.0)
    bad = R.reward_numeric_fidelity("Revenue was 999999.99 across the regions.", rows)
    check("an invented figure is penalised", bad.total < 0, f"{bad.total:.2f}")
    check("stating no figure earns nothing",
          R.reward_numeric_fidelity("Revenue varied by region.", rows).total == 0.0)
    mixed = R.reward_numeric_fidelity("North 175.25 and the rest came to 1234.56", rows)
    check("a partly invented answer scores below a correct one",
          mixed.total < R.reward_numeric_fidelity("North 175.25", rows).total)
    # totals and shares are legitimate derivations
    check("a column total counts as supported",
          R.reward_numeric_fidelity("Total revenue was 735.75.", rows)
          .components["numeric_fidelity"] == 1.0)

    # ------------------------------- a second instance catches a coincidence
    # The test exists because the claim is strong: that running a query twice,
    # on two databases with the same schema and different rows, separates a
    # correct query from one that is right by luck. Each case below is right
    # on the first database for a reason that has nothing to do with the
    # question.
    db_b = tmp / "t_b.db"
    con_b = sqlite3.connect(db_b)
    con_b.executescript("""
        CREATE TABLE sales (order_date TEXT, region TEXT, sales REAL, quantity INTEGER);
        INSERT INTO sales VALUES ('2024-01-11','North',900.0,5),('2024-01-12','South',40.0,1),
                                 ('2024-02-03','North',10.5,2),('2024-02-20','East',7.5,1);
        CREATE TABLE secrets (token TEXT);
    """)
    con_b.commit()
    con_b.close()

    hardcoded = ("SELECT 'South' AS region, 250.5 AS total UNION ALL "
                 "SELECT 'North', 175.25 UNION ALL SELECT 'East', 310.0")
    one = R.reward_sql(hardcoded, gold, str(db))
    check("a hardcoded answer matches on one database",
          one.components.get("result_match") == 1.0, "that is the problem this check solves")
    two = R.reward_sql(hardcoded, gold, str(db), db_path_b=str(db_b))
    check("and is caught by the second instance",
          two.components.get("result_match_b") == 0.0, f"{two.components}")
    check("and loses the credit for matching, not just a point",
          two.components.get("result_match") == 0.0 and two.total < one.total - 3.0,
          f"{two.total:.2f} vs {one.total:.2f}")

    honest = R.reward_sql(gold, gold, str(db), db_path_b=str(db_b))
    check("a genuinely correct query agrees on both",
          honest.components.get("result_match_b") == 1.0, f"{honest.components}")
    check("and scores above the hardcoded one", honest.total > two.total + 1.0,
          f"{honest.total:.2f} vs {two.total:.2f}")

    # A condition that happens not to bind on the first database.
    loose = ("SELECT region, ROUND(SUM(sales),2) FROM sales WHERE sales < 100000 "
             "GROUP BY region ORDER BY 2 DESC")
    r = R.reward_sql(loose, gold, str(db), db_path_b=str(db_b))
    check("a condition that binds on neither database is not a coincidence",
          r.components.get("result_match_b") == 1.0,
          "it is a redundant filter, which is a style question, not a correctness one")

    # Wrong column, coinciding values: quantity happens to order regions the
    # same way on the first database and differently on the second.
    wrong_col = ("SELECT region, ROUND(SUM(sales),2) FROM sales WHERE quantity > 0 "
                 "GROUP BY region ORDER BY 2 DESC")
    r = R.reward_sql(wrong_col, gold, str(db), db_path_b=str(db_b))
    check("a filter true of every row leaves the answer unchanged on both",
          r.components.get("result_match_b") == 1.0)

    check("without a second instance the component is absent, not assumed true",
          "result_match_b" not in R.reward_sql(gold, gold, str(db)).components)

    # ------------------------------------------- portability of a gold answer
    # ROUND(AVG(x),2) can land on an exact tie -- 1817.455 -- and SQLite
    # resolves a tie differently between versions: the same query on a
    # byte-identical database gave 1817.46 on 3.37 and 1817.45 on 3.4x. A
    # reward that compares by equality would tell a model its correct query is
    # wrong, on the server but not on the machine that built the data.
    check("a last-digit rounding tie still counts as the same answer",
          R.result_matches([["2023-01-31", 1817.46]], [["2023-01-31", 1817.45]]))
    check("a real difference does not",
          not R.result_matches([["2023-01-31", 1817.46]], [["2023-01-31", 1850.00]]))
    check("tolerance does not hide a missing row",
          not R.result_matches([[1.0]], [[1.0], [2.0]]))
    check("nor a different column count",
          not R.result_matches([[1.0, 2.0]], [[1.0]]))
    check("nor a different label",
          not R.result_matches([["North", 1.0]], [["South", 1.0]]))
    check("row order does not matter",
          R.result_matches([["b", 2.0], ["a", 1.0]], [["a", 1.0], ["b", 2.0]]))
    check("a large magnitude is compared relatively",
          R.result_matches([[8884780.77]], [[8884780.78]]))

    # ------------------------------------------- figures in prose, not in SQL
    # A comma followed by a space is a list, not a thousands separator.
    # Reading "4339, 2063" as 43392063 scored an answer that quoted its own
    # rows correctly as hallucinating.
    check("two figures in a list parse as two",
          R.numbers_in("Returning 4339, New 2063") == [4339.0, 2063.0],
          f"{R.numbers_in('Returning 4339, New 2063')}")
    check("a grouped thousand still parses as one",
          R.numbers_in("1,204,330.50") == [1204330.50])
    check("a space-grouped thousand too", R.numbers_in("1 234 567") == [1234567.0])
    check("an answer quoting its rows as a list is not hallucinating",
          R.reward_numeric_fidelity("Returning 4339, New 2063",
                                    [["Returning", 4339], ["New", 2063]])
          .components["numeric_fidelity"] == 1.0)

    # ---------------------------------------------------------------- format
    spec = {"required": ["intent", "sql"], "types": {"intent": "string", "sql": "string"},
            "closed": True}
    check("valid JSON scores full",
          R.reward_format('{"intent":"sql","sql":"SELECT 1"}', spec)
          .components["format_valid"] == 1.0)
    check("missing a key costs",
          R.reward_format('{"intent":"sql"}', spec).components["format_valid"] < 1.0)
    check("a wrong type costs",
          R.reward_format('{"intent":1,"sql":"SELECT 1"}', spec).components["format_valid"] < 1.0)
    check("prose instead of JSON scores zero",
          R.reward_format("the intent is sql", spec).components["format_valid"] == 0.0)
    check("JSON inside a fence is accepted",
          R.reward_format('```json\n{"intent":"sql","sql":"SELECT 1"}\n```', spec)
          .components["format_valid"] == 1.0)

    # ----------------------------------------------------------- tool choice
    check("the right tool", R.reward_tool_choice('{"tool":"run_sql"}', "run_sql").total == 1.0)
    check("the wrong tool", R.reward_tool_choice('{"tool":"search_docs"}', "run_sql").total == 0.0)
    check("a tool when none was needed",
          R.reward_tool_choice('{"tool":"run_sql"}', None).total == 0.0)
    check("no tool when none was needed", R.reward_tool_choice("just an answer", None).total == 1.0)

    # -------------------------------------------------------------- recovery
    check("recovering from an error",
          R.reward_recovery([{"ok": False, "sql": "SELECT bad"},
                             {"ok": True, "sql": "SELECT 1"}]).total == 1.0)
    check("repeating the same failing query is worth less",
          R.reward_recovery([{"ok": False, "sql": "SELECT bad"},
                             {"ok": False, "sql": "SELECT bad"},
                             {"ok": True, "sql": "SELECT bad"}]).total < 1.0)
    check("never recovering earns nothing",
          R.reward_recovery([{"ok": False, "sql": "SELECT bad"}]).total == 0.0)
    check("no errors at all is fine", R.reward_recovery([{"ok": True, "sql": "SELECT 1"}]).total == 1.0)

    # -------------------------------------------- length and confidence hacks
    padded = f"```sql\n{gold}\n```\n" + ("This is definitely correct. " * 60)
    check("padding earns nothing extra",
          abs(R.reward_sql(padded, gold, str(db)).total - good.total) < 1e-9)
    hedge = "I am certain, confident and sure. " * 20
    check("confidence without a query earns nothing", R.reward_sql(hedge, gold, str(db)).total <= 0)

    test_dates_are_not_figures()

    print(f"test_rewards: {checks - len(fails)}/{checks} checks pass")
    if fails:
        print(f"\n{len(fails)} failure(s):", file=sys.stderr)
        for f in fails:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("test_rewards: no generation collected reward without doing the task")
    return 0


def test_dates_are_not_figures():
    """A date is not a list of signed numbers.

    `2024-01-01` parsed as 2024, -1, -1 because the hyphens read as minus
    signs, so a note that merely named its period was scored as stating three
    figures that appear in no row. This inflated every numeric and business
    rate measured before the fix; the exact amount depends on how often the
    prose names a date, which is why the metrics version was bumped rather
    than the old reports silently recompared.
    """
    cases = [
        ("Total sales for 2024-01-01 to 2024-12-31 were 48120.50.", [48120.5]),
        ("Revenue between 2023-07-01 and 2023-07-31.", []),
        ("Figures for 2024-07 period.", []),
        ("Run at 2024-03-05 14:30, total 1817.46.", [1817.46]),
        ("31/12/2024 gave 900.", [900.0]),
        ("2024/12/31 gave 900.", [900.0]),
        # Still read: a real negative, a grouped figure, a bare year.
        ("A loss of -12.5 percent.", [-12.5]),
        ("Revenue 4,339 and 2,063.", [4339.0, 2063.0]),
        ("Temperature -7 degrees in 2024.", [-7.0, 2024.0]),
        ("See the table above.", []),
    ]
    for text, want in cases:
        check(f"numbers_in({text[:34]!r})", R.numbers_in(text) == want,
              f"{R.numbers_in(text)} != {want}")
    # A five-digit run is not a date, so it must survive untouched.
    check("a long digit run is not masked",
          R.numbers_in("order 20241231 total 5") == [20241231.0, 5.0])



if __name__ == "__main__":
    sys.exit(main())
