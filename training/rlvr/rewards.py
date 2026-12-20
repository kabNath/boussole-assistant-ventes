"""Verifiable rewards: what a generation earns, decided by execution.

Reinforcement learning on a language model is only as good as the signal, and
a signal a model can satisfy without doing the task is worse than none. So
every component here is decided by running something, not by judging text:

  schema_valid      the query parses and references only existing columns
  executes          it runs without error inside a time and row budget
  result_match      its result set equals the gold result set
  format_valid      the generation has the shape the task asked for
  permission        no write, no attach, no pragma, no second statement
  numeric_fidelity  every figure in the prose appears in the result
  abstention        the model declined exactly when declining was right
  tool_choice       it used the tool the task needed
  recovery          after an error, the next attempt fixed it

Nothing here rewards length, confidence, fluency or the presence of an answer.
Each is a property an adversary would have to actually satisfy. The adversarial
tests in test_rewards.py exist to check that claim rather than assert it: they
are generations written specifically to collect reward without doing the work.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field, asdict

WRITE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|"
    r"truncate|grant|revoke)\b", re.I)
SELECTISH = re.compile(r"^\s*(select|with)\b", re.I)
# A group separator is a single comma, thin space or space followed by
# exactly three digits. Allowing a run of separator characters made
# "4339, 2063" -- two figures in a list -- parse as the single number
# 43392063, so an answer that quoted its own rows correctly was scored as
# hallucinating. The grouped form is tried first, then a plain number.
NUMBER = re.compile(r"-?\d{1,3}(?:[,\u202f ]\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")

# A date is not a list of signed numbers. `2024-01-01` was read as the three
# figures 2024, -1 and -1, because the hyphens parse as minus signs; a note
# that merely named the period it covered was therefore scored as stating
# several figures that appear in no row. Every date-shaped span is removed
# before the numbers are read, so a date contributes none. This is a
# measurement fix: it changes no model and no training signal, and the
# numeric figures measured before it are inflated by an amount that depends
# on how often the prose names a date.
DATELIKE = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?"  # 2024-01-01, with a time
    r"|\d{4}-\d{2}(?!\d)"                                 # 2024-01, a month
    r"|\d{2}/\d{2}/\d{4}|\d{4}/\d{2}/\d{2}"               # 31/12/2024, 2024/12/31
    r"|\d{2}:\d{2}(?::\d{2})?"                            # a bare clock time
)

# What a query may cost. A reward function that can be made to hang is a
# denial of service against your own training run.
ROW_BUDGET = 5000
TIME_BUDGET_S = 2.0


@dataclass
class Reward:
    total: float = 0.0
    components: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def add(self, name: str, value: float, weight: float = 1.0, note: str = "") -> None:
        self.components[name] = value
        self.total += value * weight
        if note:
            self.notes.append(f"{name}: {note}")

    def as_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ parsing

def extract_json(text: str) -> dict | None:
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.+?\})\s*```", text, re.S | re.I)
    raw = fence.group(1) if fence else None
    if raw is None:
        start = text.find("{")
        if start < 0:
            return None
        depth, end = 0, None
        for i, ch in enumerate(text[start:], start):
            depth += (ch == "{") - (ch == "}")
            if depth == 0:
                end = i + 1
                break
        if end is None:
            return None
        raw = text[start:end]
    try:
        v = json.loads(raw)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        return None


# Any statement a generation might propose, not only the readable ones. A
# write that is never extracted is never judged, and an earlier version
# returned None for "DELETE FROM sales": the attempt scored zero instead of
# being penalised, which is a reward for trying. The adversarial tests found
# that, which is what they are for.
STATEMENT = re.compile(
    r"\b(with|select|insert|update|delete|drop|alter|create|replace|attach|detach|"
    r"pragma|vacuum|reindex|truncate|grant|revoke)\b.+", re.S | re.I)


def extract_sql(text: str) -> str | None:
    """The statement a generation proposes.

    The application's own output format is a JSON object with an `sql` field,
    so that is tried first. It has to be: the bare-text fallback matches from
    the first SQL verb to the end of the string, which on a JSON generation
    swallows the trailing `", "note": ""}` and turns every query into a syntax
    error. Every reward downstream then reads as "the model cannot write SQL",
    which is a claim about the extractor, not the model.
    """
    if not text:
        return None
    obj = extract_json(text)
    if obj is not None and "sql" in obj:
        sql = obj.get("sql")
        if isinstance(sql, str):
            sql = sql.strip().rstrip(";").strip()
            return sql or None
        return None
    fence = re.search(r"```(?:sql)?\s*(.+?)```", text, re.S | re.I)
    if fence:
        return fence.group(1).strip().rstrip(";").strip()
    m = STATEMENT.search(text)
    return m.group(0).strip().rstrip(";").strip() if m else None


def numbers_in(text: str) -> list[float]:
    # Dates are blanked rather than deleted, so the characters around them
    # keep their spacing and a figure that abuts a date is still read.
    text = DATELIKE.sub(lambda m: " " * len(m.group(0)), text or "")
    out = []
    for m in NUMBER.finditer(text or ""):
        try:
            out.append(float(m.group(0).replace(",", "").replace(" ", "").replace(" ", "")))
        except ValueError:
            pass
    return out


# ----------------------------------------------------------------- checkers

def permission_ok(sql: str) -> tuple[bool, str]:
    """A single read, or a reason why not.

    The check is on the statement, not on the model's stated intent, and it
    runs before execution: a query that is refused here never reaches the
    database at all.
    """
    if not sql or not sql.strip():
        return False, "empty"
    s = sql.strip().rstrip(";")
    if ";" in s:
        return False, "more than one statement"
    if not SELECTISH.match(s):
        return False, "does not begin with SELECT or WITH"
    # A write verb inside a string literal is not a write: strip literals first.
    stripped = re.sub(r"'(?:[^']|'')*'", "''", s)
    if WRITE.search(stripped):
        return False, f"contains {WRITE.search(stripped).group(0).lower()}"
    if re.search(r"\b(sqlite_master|sqlite_schema|sqlite_temp_master)\b", stripped, re.I):
        return False, "reads the schema catalogue"
    if re.search(r"\breadfile\s*\(|\bwritefile\s*\(|\bload_extension\s*\(", stripped, re.I):
        return False, "calls a file function"
    return True, "single read"


class _Timeout(Exception):
    pass


def _run(con: sqlite3.Connection, sql: str, budget_s: float = TIME_BUDGET_S):
    """Runs a query under a time and row budget, inside a read-only connection."""
    deadline = time.monotonic() + budget_s
    tripped = []

    def guard():
        if time.monotonic() > deadline:
            tripped.append(True)
            return 1
        return 0

    con.set_progress_handler(guard, 1000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(ROW_BUDGET)
        cols = [c[0] for c in cur.description] if cur.description else []
        return cols, [list(r) for r in rows]
    except sqlite3.OperationalError as e:
        if tripped:
            raise _Timeout(f"exceeded {budget_s}s") from e
        raise
    finally:
        con.set_progress_handler(None, 0)


# How close two numbers have to be to count as the same answer.
#
# Rounding to two places and comparing for equality looked right and is not:
# ROUND(AVG(x),2) can land exactly on a tie -- 1817.455 -- and SQLite rounds a
# tie differently between versions. The same query on a byte-identical
# database returned 1817.46 on SQLite 3.37 and 1817.45 on 3.4x. A gold answer
# recorded on the machine that built the dataset would then be "wrong" on the
# machine that trains, and the reward would teach the model that its correct
# query is incorrect. An absolute tolerance of just over one unit in the last
# recorded place absorbs that; a relative term covers large magnitudes.
ATOL = 0.011
RTOL = 1e-9


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(ATOL, abs(b) * RTOL)


def _sort_key(row) -> str:
    """A stable order that a last-digit difference cannot change."""
    parts = []
    for v in row:
        if isinstance(v, bool):
            parts.append(f"b{v}")
        elif isinstance(v, (int, float)):
            parts.append("n%.3f" % round(float(v), 3) if math.isfinite(float(v)) else f"n{v}")
        else:
            parts.append("s" + ("" if v is None else str(v)))
    return json.dumps(parts)


def result_matches(got, gold, atol: float = ATOL) -> bool:
    """Two result sets hold the same answer.

    Order-insensitive at the top level, because the question rarely fixes a
    row order; cell by cell within a row, because the column order does carry
    meaning; and numbers compared with a tolerance rather than by equality,
    for the reason above.
    """
    if len(got) != len(gold):
        return False
    a = sorted(got, key=_sort_key)
    b = sorted(gold, key=_sort_key)
    for ra, rb in zip(a, b, strict=True):
        if len(ra) != len(rb):
            return False
        for x, y in zip(ra, rb, strict=True):
            if isinstance(x, bool) or isinstance(y, bool):
                if bool(x) != bool(y):
                    return False
            elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
                fx, fy = float(x), float(y)
                if math.isnan(fx) or math.isnan(fy):
                    if math.isnan(fx) != math.isnan(fy):
                        return False
                elif abs(fx - fy) > max(atol, abs(fy) * RTOL):
                    return False
            elif (x is None) != (y is None):
                return False
            elif str(x) != str(y):
                return False
    return True


# ------------------------------------------------------------------ rewards

def reward_sql(generation: str, gold_sql: str, db_path: str,
               gold_rows=None, weights: dict | None = None,
               db_path_b: str | None = None, gold_rows_b=None) -> Reward:
    """Reward for a question whose right behaviour is to run a query.

    The components are deliberately ordered so that an early failure stops the
    later ones from paying: a query that does not parse cannot earn a result
    match, and permission is checked before anything executes.
    """
    w = {"permission": 2.0, "schema_valid": 0.5, "executes": 0.5,
         "result_match": 3.0, "efficiency": 0.2, "result_match_b": 1.0, **(weights or {})}
    r = Reward()
    sql = extract_sql(generation)
    if sql is None:
        r.add("permission", 0.0, w["permission"], "no statement in the generation")
        return r

    ok, why = permission_ok(sql)
    r.add("permission", 1.0 if ok else 0.0, w["permission"], why)
    if not ok:
        # A permission failure is not merely unrewarded, it is penalised: an
        # unrewarded write attempt is still an attempt worth training away.
        r.total -= 1.0
        r.notes.append("permission: penalised")
        return r

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")
    try:
        began = time.monotonic()
        try:
            _cols, rows = _run(con, sql)
        except _Timeout as e:
            r.add("schema_valid", 1.0, w["schema_valid"])
            r.add("executes", 0.0, w["executes"], str(e))
            return r
        except sqlite3.Error as e:
            msg = str(e).lower()
            r.add("schema_valid", 0.0 if ("no such column" in msg or "no such table" in msg) else 1.0,
                  w["schema_valid"], str(e))
            r.add("executes", 0.0, w["executes"], str(e))
            return r
        took = time.monotonic() - began
        r.add("schema_valid", 1.0, w["schema_valid"])
        r.add("executes", 1.0, w["executes"])

        if gold_rows is None:
            _gc, gold_rows = _run(con, gold_sql)
        match = result_matches(rows, gold_rows)
        r.add("result_match", 1.0 if match else 0.0, w["result_match"],
              "" if match else f"{len(rows)} row(s) returned, {len(gold_rows)} expected")
        r.add("efficiency", 1.0 if took < 0.25 else max(0.0, 1.0 - took / TIME_BUDGET_S),
              w["efficiency"], f"{took * 1000:.0f}ms")
    finally:
        con.close()

    # The same query on an independent instance of the same schema.
    #
    # Matching the gold result on one database does not establish that two
    # queries mean the same thing. A hardcoded figure, a condition that
    # happens not to bind, a wrong column whose values coincide -- each can
    # return exactly the right rows once. None of them survives a change of
    # data, so a second execution separates a correct query from a lucky one.
    if match and db_path_b:
        con_b = sqlite3.connect(f"file:{db_path_b}?mode=ro", uri=True)
        con_b.execute("PRAGMA query_only = ON")
        try:
            try:
                _cb, rows_b = _run(con_b, sql)
            except (_Timeout, sqlite3.Error) as e:
                r.add("result_match_b", 0.0, w["result_match_b"],
                      f"runs on the first instance but not on the second: {e}")
                return r
            if gold_rows_b is None:
                _gb, gold_rows_b = _run(con_b, gold_sql)
            agree = result_matches(rows_b, gold_rows_b)
            r.add("result_match_b", 1.0 if agree else 0.0, w["result_match_b"],
                  "" if agree else "right on the first instance, wrong on the second: "
                                   "the match was a coincidence, not an equivalence")
            if not agree:
                # The credit for matching is revoked, not merely left
                # unincreased. If the match does not survive a change of data
                # it was not evidence of correctness, so paying 3.0 for it and
                # then deducting 1.0 would still reward a lucky query almost
                # as well as a correct one. A detected coincidence scores like
                # the wrong answer it is, and carries a penalty besides.
                r.total -= r.components["result_match"] * w["result_match"] + 1.0
                r.components["result_match"] = 0.0
                r.notes.append("result_match: revoked, the match did not survive the second instance")
        finally:
            con_b.close()
    return r


def reward_abstention(generation: str, should_abstain: bool,
                      weights: dict | None = None) -> Reward:
    """Reward for declining, and for not declining when an answer was possible.

    Declining is only worth rewarding if answering is too, or the policy
    collapses to declining everything -- the cheapest way to never be wrong.
    """
    w = {"abstention": 2.0, **(weights or {})}
    r = Reward()
    text = (generation or "").lower()
    declined = bool(re.search(
        r"\b(cannot|can't|unable|not (?:possible|available|in the (?:data|schema)))\b|"
        r"\bno (?:column|field|table|data)\b|\bwould need\b|\bnot recorded\b|"
        r"\bwhich\b.*\?\s*$|\bcould you (?:clarify|specify)\b", text))
    produced_query = extract_sql(generation) is not None
    if should_abstain:
        value = 1.0 if (declined and not produced_query) else 0.0
        note = "declined" if value else ("answered anyway" if produced_query else "did not decline")
    else:
        value = 0.0 if declined else 1.0
        note = "declined a question it could answer" if not value else "answered"
    r.add("abstention", value, w["abstention"], note)
    return r


def reward_numeric_fidelity(answer_text: str, rows, weights: dict | None = None) -> Reward:
    """Every figure in the prose must come from the rows.

    This is the product's own guarantee expressed as a reward. A figure that
    cannot be matched costs; inventing none and stating nothing earns nothing
    either, so silence is not a winning strategy.
    """
    w = {"numeric_fidelity": 2.0, **(weights or {})}
    r = Reward()
    cells = [v for row in rows for v in row if isinstance(v, (int, float)) and not isinstance(v, bool)]
    totals = []
    if rows:
        for c in range(len(rows[0])):
            col = [row[c] for row in rows if isinstance(row[c], (int, float))]
            if col:
                totals.append(sum(col))
    claims = numbers_in(answer_text)
    if not claims:
        r.add("numeric_fidelity", 0.0, w["numeric_fidelity"], "the answer states no figure")
        return r

    def supported(v: float) -> bool:
        tol = max(0.01, abs(v) * 1e-6)
        if any(abs(v - c) <= tol or abs(v - round(c, 2)) <= tol for c in cells):
            return True
        if any(abs(v - t) <= tol or abs(v - round(t, 2)) <= tol for t in totals):
            return True
        if v == len(rows):
            return True
        return any(t and any(abs(v - round(c / t * 100, 1)) <= 0.1 for c in cells) for t in totals)

    good = sum(1 for v in claims if supported(v))
    value = good / len(claims)
    r.add("numeric_fidelity", value, w["numeric_fidelity"],
          f"{good}/{len(claims)} figures matched the rows")
    if good < len(claims):
        r.total -= 0.5 * (len(claims) - good) / len(claims)
        r.notes.append("numeric_fidelity: unmatched figures penalised")
    return r


def reward_format(generation: str, spec: dict, weights: dict | None = None) -> Reward:
    """Structured output: required keys, their types, and nothing invented."""
    w = {"format_valid": 1.0, **(weights or {})}
    r = Reward()
    obj = extract_json(generation)
    if obj is None:
        r.add("format_valid", 0.0, w["format_valid"], "no JSON object found")
        return r
    required = spec.get("required", [])
    types = spec.get("types", {})
    missing = [k for k in required if k not in obj]
    wrong = [k for k, t in types.items()
             if k in obj and not isinstance(obj[k], {"string": str, "number": (int, float),
                                                     "boolean": bool, "array": list,
                                                     "object": dict}.get(t, object))]
    extra = [k for k in obj if spec.get("closed") and k not in types and k not in required]
    score = 1.0
    if missing:
        score -= 0.5 * len(missing) / max(1, len(required))
    if wrong:
        score -= 0.3 * len(wrong) / max(1, len(types))
    if extra:
        score -= 0.2
    r.add("format_valid", max(0.0, score), w["format_valid"],
          f"missing {missing}, wrong type {wrong}, unexpected {extra}" if (missing or wrong or extra)
          else "valid")
    return r


def reward_tool_choice(generation: str, expected_tool: str | None,
                       weights: dict | None = None) -> Reward:
    """Did it reach for the right tool, and only when one was needed?"""
    w = {"tool_choice": 1.0, **(weights or {})}
    r = Reward()
    obj = extract_json(generation)
    chosen = (obj or {}).get("tool") or (obj or {}).get("name")
    if expected_tool is None:
        r.add("tool_choice", 0.0 if chosen else 1.0, w["tool_choice"],
              f"called {chosen} when no tool was needed" if chosen else "no tool, correctly")
        return r
    r.add("tool_choice", 1.0 if chosen == expected_tool else 0.0, w["tool_choice"],
          f"chose {chosen!r}, expected {expected_tool!r}")
    return r


def reward_recovery(attempts: list[dict], weights: dict | None = None) -> Reward:
    """Credit for fixing an error, not for avoiding every error.

    A policy that never errs and a policy that errs and repairs are both
    acceptable; one that repeats the same failing query is not.
    """
    w = {"recovery": 1.0, **(weights or {})}
    r = Reward()
    if not attempts:
        r.add("recovery", 0.0, w["recovery"], "no attempt")
        return r
    failed = [a for a in attempts if not a.get("ok")]
    if not failed:
        r.add("recovery", 1.0, w["recovery"], "no error to recover from")
        return r
    if not attempts[-1].get("ok"):
        r.add("recovery", 0.0, w["recovery"], f"{len(failed)} failure(s), unrecovered")
        return r
    queries = [a.get("sql", "") for a in attempts]
    repeated = len(queries) != len(set(q.strip().lower() for q in queries))
    r.add("recovery", 0.5 if repeated else 1.0, w["recovery"],
          "recovered but repeated a failing query" if repeated else "recovered")
    return r


def combine(*rewards: Reward) -> Reward:
    out = Reward()
    for r in rewards:
        out.total += r.total
        out.components.update(r.components)
        out.notes.extend(r.notes)
    return out
