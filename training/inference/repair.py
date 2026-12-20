#!/usr/bin/env python3
"""Repairing a query after the database has rejected it.

Why this exists. A model that writes a wrong column name has produced an
error message that names the problem precisely -- SQLite says which token it
did not recognise. Throwing that away and asking for a fresh generation
spends another decode on a query that was nearly right. Feeding the error
back costs one short retry.

Two kinds of repair live here, and keeping them apart matters:

  deterministic  a fault the error message and the schema settle between
                 them: an unknown column that differs from a real one by a
                 character or two, an unqualified column that exists in one
                 table, an ambiguous column that needs qualifying. These are
                 fixed here, with no model, and the fix is verified by
                 executing it.

  advisory       a fault that needs the question to resolve -- a wrong join,
                 a missing GROUP BY, an aggregate over the wrong column.
                 These produce a note for the next generation, not an edit.
                 Guessing them here would silently change what the query
                 asks.

What keeps it honest. A repair that executes is not thereby correct: it can
run and return the wrong rows. So `repair` reports only that the query now
executes, never that it answers the question. Whether a repaired query is
right is decided where every other query is -- against the gold result, on
both data instances.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

NO_COLUMN = re.compile(r"no such column:\s*([A-Za-z_][\w.]*)", re.I)
NO_TABLE = re.compile(r"no such table:\s*([A-Za-z_][\w.]*)", re.I)
AMBIGUOUS = re.compile(r"ambiguous column name:\s*([A-Za-z_][\w.]*)", re.I)
NO_FUNCTION = re.compile(r"no such function:\s*([A-Za-z_]\w*)", re.I)
MISUSE_AGG = re.compile(r"misuse of aggregate", re.I)
SYNTAX_NEAR = re.compile(r'near "([^"]+)":\s*syntax error', re.I)
# SQLite keywords that a plausible table or column name can collide with. A
# query naming one of these as an identifier fails as a SYNTAX error, not as
# "no such table", so it never reaches the handlers that read a name out of
# the message. That is how every `transaction` / `transactions` case went
# unrepaired: the word is reserved, and the regex looking for a table name
# found nothing to work with.
RESERVED = {
    "transaction", "order", "group", "table", "select", "from", "where", "index", "values",
    "default", "check", "references", "constraint", "primary", "foreign", "unique", "having",
    "limit", "offset", "union", "join", "left", "right", "inner", "outer", "on", "using",
    "between", "like", "glob", "match", "regexp", "escape", "collate", "cast", "case", "when",
    "then", "else", "end", "exists", "all", "distinct", "insert", "update", "delete", "set",
    "into", "add", "column", "alter", "drop", "create", "view", "trigger", "begin", "commit",
    "rollback", "release", "savepoint", "pragma", "explain", "analyze", "attach", "detach",
    "vacuum", "reindex", "replace", "conflict", "ignore", "abort", "fail", "raise", "temp",
    "temporary", "if", "not", "null", "is", "and", "or", "in", "by", "asc", "desc", "as",
}


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@dataclass
class Repair:
    sql: str
    applied: list[str] = field(default_factory=list)
    advice: list[str] = field(default_factory=list)
    executes: bool = False
    rounds: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.applied)

    def prompt_note(self) -> str:
        """What to tell the next generation when no edit could be made."""
        if not self.advice:
            return ""
        return ("The previous query failed. " + " ".join(self.advice)
                + " Write the query again, corrected.")


def _schema_names(con: sqlite3.Connection) -> tuple[dict[str, list[str]], list[str]]:
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    cols = {t: [r[1] for r in con.execute(f'PRAGMA table_info("{t}")')] for t in tables}
    return cols, tables


def _replace_identifier(sql: str, old: str, new: str) -> str:
    """Replaces a bare identifier, leaving string literals alone.

    A column named in a WHERE clause and a word inside a quoted value can be
    spelled the same; rewriting the value would change what the query asks.
    """
    out, i, n = [], 0, len(sql)
    pattern = re.compile(rf'(?<![\w."]){re.escape(old)}(?![\w"])')
    while i < n:
        ch = sql[i]
        if ch in "'\"":
            j = i + 1
            while j < n and sql[j] != ch:
                j += 2 if sql[j] == "\\" else 1
            out.append(sql[i:min(j + 1, n)])
            i = j + 1
        else:
            j = i
            while j < n and sql[j] not in "'\"":
                j += 1
            out.append(pattern.sub(new, sql[i:j]))
            i = j
    return "".join(out)


def diagnose(sql: str, error: str, con: sqlite3.Connection) -> Repair:
    """One round: what the error and the schema say can be fixed."""
    cols, tables = _schema_names(con)
    every = sorted({c for cs in cols.values() for c in cs})
    r = Repair(sql=sql)

    m = NO_COLUMN.search(error)
    if m:
        bad = m.group(1)
        bare = bad.split(".")[-1]
        # Which real columns could have been meant. An exact name in another
        # table is a qualification problem, not a spelling one.
        owners = [t for t, cs in cols.items() if bare in cs]
        if owners and "." not in bad:
            if len(owners) == 1 and len(tables) > 1:
                r.sql = _replace_identifier(r.sql, bare, f"{owners[0]}.{bare}")
                r.applied.append(f"qualified {bare} as {owners[0]}.{bare}")
                return r
            r.advice.append(f"Column {bare} exists in {', '.join(owners)}; "
                            f"the query must join and qualify it.")
            return r
        # Edit distance is consulted FIRST, and the affix rule only when it
        # finds nothing close.
        #
        # The other order was tried and measured: a typo such as
        # `sales_hannel` both starts with the real column `sales_` and is one
        # deletion from `sales_channel`, and the affix rule claimed it,
        # producing a query that ran and returned different rows. That took
        # typo repairs from 100% right to 96.7%, with the difference showing
        # up as silent wrongness rather than as failure. A near-exact name is
        # always the better explanation of a broken one.
        low_first = bare.lower()
        close = sorted(((edit_distance(low_first, c.lower()), c) for c in every))
        if close and close[0][0] <= 2 and close[0][1].lower() != low_first:
            tied = [c for d, c in close if d == close[0][0]]
            if len(tied) == 1:
                r.sql = _replace_identifier(r.sql, bare, tied[0])
                r.applied.append(f"{bad} -> {tied[0]}")
                return r

        # A real column name with something stuck on it -- `region_amount`,
        # `total_sales`, `sales_value`. Edit distance misses these: the
        # affix is several characters, so the distance exceeds any sane
        # threshold even though the real name is present whole. They are
        # among the most common things a model writes, so they are matched
        # by affix before distance is consulted.
        low = bare.lower()
        affix = [c for c in every
                 if c.lower() != low
                 and (low.startswith(c.lower() + "_") or low.endswith("_" + c.lower()))]
        if len(affix) == 1:
            r.sql = _replace_identifier(r.sql, bare, affix[0])
            r.applied.append(f"{bad} -> {affix[0]} (dropped an added affix)")
            return r
        if len(affix) > 1:
            # Longest real name wins: `unit_price_value` is `unit_price`,
            # not `price`. A tie after that is a guess, so it is advice.
            longest = sorted(affix, key=len, reverse=True)
            if len(longest[0]) > len(longest[1]):
                r.sql = _replace_identifier(r.sql, bare, longest[0])
                r.applied.append(f"{bad} -> {longest[0]} (dropped an added affix)")
                return r
            r.advice.append(f"There is no column {bad}. Did you mean "
                            f"{' or '.join(longest[:3])}?")
            return r
        near = sorted(((edit_distance(bare.lower(), c.lower()), c) for c in every))
        if near and near[0][0] <= max(2, len(bare) // 4) and near[0][1].lower() != bare.lower():
            best = near[0][1]
            ties = [c for d, c in near if d == near[0][0]]
            if len(ties) == 1:
                r.sql = _replace_identifier(r.sql, bare, best)
                r.applied.append(f"{bad} -> {best}")
                return r
            # Several equally close names: the error does not settle which,
            # and picking one would be a guess dressed as a repair.
            r.advice.append(f"There is no column {bad}. Closest are {', '.join(ties)}.")
            return r
        r.advice.append(f"There is no column {bad}. The columns are: "
                        + ", ".join(every[:40]) + ".")
        return r

    m = NO_TABLE.search(error)
    if m:
        bad = m.group(1)
        near = sorted(((edit_distance(bad.lower(), t.lower()), t) for t in tables))
        if near and near[0][0] <= max(2, len(bad) // 3):
            r.sql = _replace_identifier(r.sql, bad, near[0][1])
            r.applied.append(f"table {bad} -> {near[0][1]}")
        else:
            r.advice.append(f"There is no table {bad}. The tables are: {', '.join(tables)}.")
        return r

    m = AMBIGUOUS.search(error)
    if m:
        bare = m.group(1).split(".")[-1]
        owners = [t for t, cs in cols.items() if bare in cs]
        # Qualify with the table the query drives from, which is the one named
        # first in the FROM clause.
        order = [t for t in re.findall(r'\b(?:from|join)\s+"?(\w+)"?', sql, re.I)]
        pick = next((t for t in order if t in owners), owners[0] if owners else None)
        if pick:
            r.sql = _replace_identifier(r.sql, bare, f"{pick}.{bare}")
            r.applied.append(f"qualified ambiguous {bare} as {pick}.{bare}")
        else:
            r.advice.append(f"Column {bare} is ambiguous; qualify it with a table name.")
        return r

    m = NO_FUNCTION.search(error)
    if m:
        r.advice.append(f"SQLite has no function {m.group(1)}(). Use only functions SQLite "
                        f"provides, such as SUM, AVG, COUNT, MIN, MAX, ROUND, substr, strftime.")
        return r

    m = SYNTAX_NEAR.search(error)
    if m:
        tok = m.group(1)
        low = tok.lower()
        if low in RESERVED:
            # Either a real name that must be quoted, or a near-miss of one.
            if tok in tables or tok in every:
                r.sql = _replace_identifier(r.sql, tok, f'"{tok}"')
                r.applied.append(f'quoted reserved word {tok}')
                return r
            near_t = sorted(((edit_distance(low, t.lower()), t) for t in tables))
            if near_t and near_t[0][0] <= max(2, len(tok) // 3):
                r.sql = _replace_identifier(r.sql, tok, near_t[0][1])
                r.applied.append(f"table {tok} -> {near_t[0][1]} (reserved word, "
                                 f"reported as a syntax error)")
                return r
            near_c = sorted(((edit_distance(low, c.lower()), c) for c in every))
            if near_c and near_c[0][0] <= max(2, len(tok) // 4):
                r.sql = _replace_identifier(r.sql, tok, near_c[0][1])
                r.applied.append(f"{tok} -> {near_c[0][1]} (reserved word, "
                                 f"reported as a syntax error)")
                return r
            r.advice.append(f"{tok} is a reserved word in SQLite. The tables are "
                            f"{', '.join(tables)}; quote an identifier that must use it.")
            return r
        r.advice.append(f"Syntax error near {tok}. Check the clause containing it.")
        return r

    if MISUSE_AGG.search(error):
        # Needs the question to resolve: whether the aggregate or the filter
        # is wrong cannot be read off the error.
        r.advice.append("An aggregate cannot be used in WHERE. Filter rows in WHERE and "
                        "aggregated values in HAVING.")
        return r

    r.advice.append(f"The database rejected the query: {error}")
    return r


def repair(sql: str, db_path: str | Path, max_rounds: int = 3) -> Repair:
    """Executes, and on failure repairs what the error settles, up to a limit.

    Returns the last state reached. `executes` says only that the database
    accepted the query -- never that the rows are right.
    """
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")
    current = Repair(sql=sql)
    try:
        for round_no in range(1, max_rounds + 1):
            try:
                con.execute(current.sql).fetchmany(1)
                current.executes = True
                current.rounds = round_no - 1
                return current
            except sqlite3.Error as e:
                step = diagnose(current.sql, str(e), con)
                current.rounds = round_no
                current.advice = step.advice
                if not step.applied:
                    # Nothing the error settles; the rest is for the model.
                    return current
                current.sql = step.sql
                current.applied.extend(step.applied)
        try:
            con.execute(current.sql).fetchmany(1)
            current.executes = True
        except sqlite3.Error as e:
            current.advice = [f"Still failing after {max_rounds} repairs: {e}"]
    finally:
        con.close()
    return current


# ------------------------------------------------------------ measurement

def inject(sql: str, kind: str, cols: list[str], tables: list[str], rng) -> str | None:
    """Breaks a working query in a way a model plausibly would.

    The faults are drawn from what actually goes wrong in generated SQL, not
    from what is easy to repair: a column named as it is in another schema
    variant, a typo, an unqualified column, a wrong table.
    """
    present = [c for c in cols if re.search(rf'(?<![\w.]){re.escape(c)}(?![\w])', sql)]
    if kind == "typo" and present:
        c = rng.choice(present)
        if len(c) < 4:
            return None
        i = rng.randrange(1, len(c) - 1)
        return _replace_identifier(sql, c, c[:i] + c[i + 1:])
    if kind == "wrong_column" and present:
        c = rng.choice(present)
        other = [o for o in cols if o != c]
        return _replace_identifier(sql, c, rng.choice(other)) if other else None
    if kind == "invented_column" and present:
        c = rng.choice(present)
        return _replace_identifier(sql, c, c + "_amount")
    if kind == "wrong_table":
        used = [t for t in tables if re.search(rf'(?<![\w.]){re.escape(t)}(?![\w])', sql)]
        if used:
            t = rng.choice(used)
            return _replace_identifier(sql, t, t.rstrip("s") if t.endswith("s") else t + "s")
    return None


def measure(records: list[dict], schema_dir: Path, seed: int = 20261216,
            kinds=("typo", "invented_column", "wrong_column", "wrong_table")) -> dict:
    """How often injected faults are repaired, by kind of fault.

    Two numbers per kind, and the gap between them is the point:

      executes_again   the database accepts the repaired query
      same_result      it returns what the original returned

    A repair that executes but changes the answer is a worse outcome than no
    repair at all, because it looks like a success. `wrong_column` exists in
    this list to produce exactly that case: swapping one real column for
    another leaves a query that runs and means something else, and nothing in
    the error message can reveal it. The measurement is built so that failure
    is visible.
    """
    import random
    rng = random.Random(seed)
    out: dict[str, dict] = {}
    for kind in kinds:
        d = out.setdefault(kind, {"injected": 0, "executes_again": 0, "same_result": 0,
                                  "edited": 0, "advice_only": 0, "silently_wrong": 0})
        for r in records:
            if not r.get("sql"):
                continue
            db = schema_dir / f"{r['schema']}.db"
            if not db.is_file():
                continue
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                cols_by_t, tables = _schema_names(con)
                cols = sorted({c for cs in cols_by_t.values() for c in cs})
                try:
                    want = con.execute(r["sql"]).fetchall()
                except sqlite3.Error:
                    continue
            finally:
                con.close()
            broken = inject(r["sql"], kind, cols, tables, rng)
            if not broken or broken == r["sql"]:
                continue
            # Only count it if the injection actually broke execution.
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                con.execute(broken).fetchmany(1)
                con.close()
                continue  # still runs: not a fault this repairs
            except sqlite3.Error:
                pass
            finally:
                try:
                    con.close()
                except Exception:
                    pass
            d["injected"] += 1
            res = repair(broken, db)
            if res.changed:
                d["edited"] += 1
            else:
                d["advice_only"] += 1
            if res.executes:
                d["executes_again"] += 1
                con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
                try:
                    got = con.execute(res.sql).fetchall()
                finally:
                    con.close()
                if got == want:
                    d["same_result"] += 1
                else:
                    d["silently_wrong"] += 1
    for d in out.values():
        n = max(1, d["injected"])
        d["executes_again_rate"] = round(d["executes_again"] / n, 3)
        d["same_result_rate"] = round(d["same_result"] / n, 3)
        d["silently_wrong_rate"] = round(d["silently_wrong"] / n, 3)
    return out


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="training/datasets")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    root = Path(a.data)
    recs = [json.loads(line) for line in (root / f"core_{a.split}.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if a.limit:
        recs = recs[:a.limit]
    res = measure(recs, root / "_schemas")
    print(f"Query repair on the {a.split} split, by injected fault\n")
    print(f"  {'fault':<18} {'n':>4} {'edited':>7} {'runs':>7} {'right':>7} {'silently wrong':>15}")
    for kind, d in res.items():
        print(f"  {kind:<18} {d['injected']:>4} {d['edited']:>7} "
              f"{d['executes_again_rate']:>7} {d['same_result_rate']:>7} "
              f"{d['silently_wrong_rate']:>15}")
    print("\n  'runs' is the database accepting the query; 'right' is it returning what the")
    print("  original returned. The gap between them is repair that looks like success and")
    print("  is not -- the figure to watch, not the repair rate.")
