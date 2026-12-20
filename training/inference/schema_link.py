#!/usr/bin/env python3
"""Schema linking: choose the tables and columns a question needs.

Why this exists. A prompt that carries the whole schema makes the model find
the right columns among all of them, and on the normalised variant -- three
tables, joins required -- that is most of the difficulty. Narrowing the
schema to what the question plausibly concerns shortens the prompt and
removes wrong columns from consideration before generation starts.

What makes it honest. Narrowing can also remove a column the answer needed,
in which case the model cannot recover: the information is simply absent.
That failure is silent unless it is measured, so this module is scored
against the columns the gold queries actually reference (`measure` below).
Recall is the figure that matters; precision only says how much was saved.
A linker with high precision and imperfect recall is worse than no linker.

The linker is deliberately lexical and deterministic: value overlap, column
and table name overlap, and the schema's own foreign keys. No model, no
embedding, nothing that needs a GPU. It is the baseline a learned linker
would have to beat, and it can run inside the reward loop without cost.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

WORD = re.compile(r"[a-z0-9_]+")
# Words that carry no signal about which column is meant.
STOP = {
    "the", "a", "an", "of", "in", "on", "for", "by", "to", "and", "or", "is", "are", "was",
    "were", "what", "which", "who", "how", "many", "much", "show", "give", "list", "find",
    "me", "us", "our", "my", "all", "each", "per", "with", "that", "this", "it", "do", "does",
    "did", "can", "could", "please", "total", "number", "count", "average", "mean", "sum",
    "top", "best", "worst", "highest", "lowest", "most", "least", "between", "from", "over",
    "during", "last", "first", "than", "more", "less", "any", "every", "有", "的",
}


def words(text: str) -> set[str]:
    return {w for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 1}


def split_identifier(name: str) -> set[str]:
    """`order_date` -> {order, date, orderdate}; `bookedOn` -> {booked, on}."""
    parts = set()
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()
    for p in snake.split("_"):
        if p and p not in STOP:
            parts.add(p)
    parts.add(snake.replace("_", ""))
    return parts


DATE_LIKE = re.compile(r"^\s*(\d{4}-\d{2}-\d{2}|\d{2}[/-]\d{2}[/-]\d{4}|\d{4}/\d{2}/\d{2})")


@dataclass
class Column:
    table: str
    name: str
    type: str
    sample: list[str] = field(default_factory=list)
    role: str = "unknown"   # measure | date | category | key | unknown
    distinct: int = 0

    @property
    def qualified(self) -> str:
        return f"{self.table}.{self.name}"


@dataclass
class Schema:
    tables: dict[str, list[Column]]
    foreign_keys: list[tuple[str, str, str, str]]  # (table, col, ref_table, ref_col)

    def columns(self) -> list[Column]:
        return [c for cols in self.tables.values() for c in cols]


def read_schema(db_path: str | Path, sample_values: int = 12) -> Schema:
    """Reads the schema, with a few distinct values per text column.

    The values matter: a question naming "North" links to whichever column
    contains "North", whatever that column happens to be called. On the
    renamed variant, where names carry little, they are most of the signal.
    """
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")
    tables: dict[str, list[Column]] = {}
    fks: list[tuple[str, str, str, str]] = []
    try:
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for t in names:
            cols = []
            for row in con.execute(f'PRAGMA table_info("{t}")'):
                col = Column(table=t, name=row[1], type=(row[2] or "").upper())
                try:
                    col.sample = [str(v[0]) for v in con.execute(
                        f'SELECT DISTINCT "{col.name}" FROM "{t}" '
                        f'WHERE "{col.name}" IS NOT NULL LIMIT {sample_values}')]
                    col.distinct = con.execute(
                        f'SELECT COUNT(DISTINCT "{col.name}") FROM "{t}"').fetchone()[0]
                except sqlite3.Error:
                    col.sample, col.distinct = [], 0
                cols.append(col)
            tables[t] = cols
            for row in con.execute(f'PRAGMA foreign_key_list("{t}")'):
                fks.append((t, row[3], row[2], row[4]))
    finally:
        con.close()

    # Classify each column by what it HOLDS, not by what it is called.
    #
    # Names were the first version's only signal, and the measurement showed
    # what that costs: on the base schema the measure column `sales.sales` was
    # dropped from 42 of 61 questions, because a question asking for "revenue"
    # shares no word with it; on the renamed schema the date column
    # `booked_on` was dropped from 34, because its name does not say "date"
    # and its declared type is TEXT. Content does not rename.
    key_names = {c for (_t, c, _rt, _rc) in fks} | {c for (_t, _c, _rt, c) in fks}
    # The normalised variant declares no FOREIGN KEY constraints, so reading
    # only PRAGMA foreign_key_list finds none and every `_id` column is taken
    # for a measure -- which is how `products.product_id` came back classified
    # as something to aggregate. Keys are therefore identified by name as
    # well, and the join graph inferred from matching names where the schema
    # states none. Inferred links are used for joins and never reported as
    # declared constraints.
    id_like = {c.name for cols in tables.values() for c in cols
               if c.name.lower() == "id" or c.name.lower().endswith("_id")}
    key_names |= id_like
    if not fks:
        for t, cols in tables.items():
            for c in cols:
                if c.name not in id_like:
                    continue
                for other, ocols in tables.items():
                    if other == t:
                        continue
                    match = next((o for o in ocols if o.name == c.name), None)
                    # The owning side is the one where the key is unique.
                    if match and match.distinct and match.distinct == max(
                            (x.distinct for x in ocols), default=0):
                        if c.distinct <= match.distinct:
                            fks.append((t, c.name, other, match.name))
                        break

    for cols in tables.values():
        for c in cols:
            if c.name in key_names:
                c.role = "key"
            elif c.sample and all(DATE_LIKE.match(v) for v in c.sample):
                c.role = "date"
            elif c.type in ("REAL", "NUMERIC", "INTEGER"):
                # Any remaining number is a measure. The earlier rule asked
                # an INTEGER column to have many distinct values before it
                # counted, which classified `quantity` -- a column almost
                # every aggregate uses -- as a category and dropped it.
                c.role = "measure"
            elif c.sample:
                c.role = "category"
    return Schema(tables=tables, foreign_keys=fks)


def score_column(col: Column, qwords: set[str], question_lower: str) -> float:
    """How strongly a question points at one column."""
    score = 0.0
    name_parts = split_identifier(col.name)
    overlap = name_parts & qwords
    if overlap:
        score += 2.0 * len(overlap)
    # A value of the column appearing verbatim in the question is the
    # strongest signal there is, and the only one that survives renaming.
    for v in col.sample:
        vl = v.lower()
        if len(vl) > 2 and vl in question_lower:
            score += 3.0
            break
    # Dates and numbers are asked for by concept, not by column name.
    if col.type in ("REAL", "INTEGER", "NUMERIC") and (
            qwords & {"revenue", "sales", "amount", "value", "quantity", "units", "price",
                      "margin", "profit", "cost", "orders"}):
        score += 0.5
    if ("DATE" in col.type or "date" in col.name.lower() or "on" in name_parts) and (
            qwords & {"month", "monthly", "year", "yearly", "quarter", "week", "daily", "day",
                      "date", "time", "trend", "since", "before", "after", "january", "february",
                      "march", "april", "may", "june", "july", "august", "september", "october",
                      "november", "december", "2023", "2024", "2025"}):
        score += 1.0
    return score


@dataclass
class Linked:
    tables: list[str]
    columns: list[str]          # qualified
    reason: dict[str, float]
    kept_all: bool             # whether narrowing happened at all

    def describe(self, schema: Schema) -> str:
        """The reduced schema, as it would go into a prompt.

        Kept for the narrowing experiment; `annotate` is what the prompt
        actually uses, for the reason recorded there.
        """
        out = []
        for t in self.tables:
            cols = [c for c in schema.tables[t] if c.qualified in self.columns]
            if not cols:
                continue
            out.append(f"TABLE {t} (" + ", ".join(f"{c.name} {c.type}" for c in cols) + ")")
        for (t, c, rt, rc) in schema.foreign_keys:
            if t in self.tables and rt in self.tables:
                out.append(f"  {t}.{c} references {rt}.{rc}")
        return "\n".join(out)


def annotate(question: str, schema: Schema, top: int = 6) -> str:
    """The WHOLE schema, with roles, join paths and the columns the question
    points at marked.

    This, not `describe`, is what goes into a prompt, and the measurement is
    why. Narrowing was scored against the columns the gold queries reference:

        base         column recall 0.951, every needed column kept in 52/61
        renamed      column recall 0.913, every needed column kept in 45/61
        normalised   column recall 0.734, every needed column kept in  1/90

    On the flat schemas narrowing removed about six columns of fifteen and
    still dropped a needed one in 15-26% of questions. On the normalised
    schema it collapsed: a question that needs a join needs the joined
    table, and a table whose columns the question never names is not
    selected, so the join key goes missing. Keeping fewer columns is worth
    little; losing the join is fatal.

    So nothing is removed. What the linker found is added instead: which
    columns hold measures, dates and categories, how the tables join, and
    which columns the question appears to point at. That cannot cost recall,
    because every column is still there -- the marking is a hint the model
    may ignore, not a filter it cannot see past.
    """
    qwords = words(question)
    ql = question.lower()
    scored = {c.qualified: score_column(c, qwords, ql) for c in schema.columns()}
    ranked = [q for q, sc in sorted(scored.items(), key=lambda kv: -kv[1]) if sc >= 1.0][:top]
    out = []
    for t, cols in schema.tables.items():
        parts = []
        for c in cols:
            tag = c.role if c.role != "unknown" else c.type.lower()
            parts.append(f"{c.name} {c.type} [{tag}]")
        out.append(f"TABLE {t} (" + ", ".join(parts) + ")")
    if schema.foreign_keys:
        out.append("JOINS:")
        for (t, c, rt, rc) in schema.foreign_keys:
            out.append(f"  {t} JOIN {rt} ON {t}.{c} = {rt}.{rc}")
    if ranked:
        out.append("LIKELY RELEVANT: " + ", ".join(ranked))
    return "\n".join(out)


def link(question: str, schema: Schema, keep: int = 8, min_score: float = 1.0) -> Linked:
    """Selects the tables and columns the question plausibly needs.

    Two rules keep recall from collapsing, both learned from the measurement
    rather than assumed:

      - every key column of a selected table is kept, whether or not the
        question names it, because a join cannot be written without them;
      - when nothing scores, nothing is removed. A linker that returns an
        empty schema when it has no signal would turn a hard question into
        an impossible one.
    """
    qwords = words(question)
    ql = question.lower()
    scored = {c.qualified: score_column(c, qwords, ql) for c in schema.columns()}
    hits = {q: s for q, s in scored.items() if s >= min_score}

    # Tables the question points at, plus any table needed to join them.
    tables = {q.split(".", 1)[0] for q in hits}
    # Pull in whatever table is needed to connect the selected ones. The
    # first version required a hit in both tables before adding an edge,
    # which meant a question needing a join to an unmentioned table lost the
    # join key -- the cause of the 1/90 complete recall on the normalised
    # schema. One pass of closure over the join graph is enough for a star
    # schema; this is still not enough to make narrowing safe, which is why
    # `annotate` removes nothing.
    for _ in range(len(schema.tables)):
        grew = False
        for (t, _c, rt, _rc) in schema.foreign_keys:
            if t in tables and rt not in tables:
                tables.add(rt)
                grew = True
            elif rt in tables and t not in tables and len(tables) > 1:
                tables.add(t)
                grew = True
        if not grew:
            break

    if not hits or not tables:
        # No signal: keep everything rather than guess.
        return Linked(tables=sorted(schema.tables), kept_all=True,
                      columns=[c.qualified for c in schema.columns()], reason=scored)

    chosen: list[str] = []
    for t in sorted(tables):
        in_table = sorted(((s, c.qualified) for c in schema.tables[t]
                           for s in [scored[c.qualified]]), reverse=True)
        taken = [q for s, q in in_table if s >= min_score][:keep]
        # Three roles are kept whatever the question says, because dropping
        # one makes the answer unreachable rather than merely harder, and the
        # measurement showed each being dropped in practice:
        #
        #   key      a join cannot be written without it;
        #   measure  an aggregate has nothing to aggregate without it, and
        #            there are few of them, so keeping all costs little;
        #   date     any question with a temporal word needs one, and the
        #            name often does not say so (`booked_on`).
        temporal = bool(qwords & {
            "month", "monthly", "year", "yearly", "quarter", "quarterly", "week", "weekly",
            "day", "daily", "date", "time", "trend", "since", "before", "after", "recent",
            "january", "february", "march", "april", "june", "july", "august", "september",
            "october", "november", "december", "2023", "2024", "2025", "2026", "q1", "q2",
            "q3", "q4", "h1", "h2"})
        for c in schema.tables[t]:
            if c.qualified in taken:
                continue
            if c.role in ("key", "measure") or (c.role == "date" and temporal):
                taken.append(c.qualified)
        chosen.extend(taken)
    return Linked(tables=sorted(tables), columns=chosen, reason=scored, kept_all=False)


# ------------------------------------------------------------ measurement

REFERENCED = re.compile(r'"?([A-Za-z_][A-Za-z0-9_]*)"?\s*(?:,|\)|\s|$)')


def columns_used(sql: str, schema: Schema) -> set[str]:
    """Which of the schema's columns a query actually references.

    Matched by name against the schema rather than parsed, so a column named
    in a string literal would count. That direction of error is the safe one:
    it can only make measured recall look worse than it is.
    """
    low = sql.lower()
    used = set()
    for c in schema.columns():
        if re.search(rf'(?<![a-z0-9_]){re.escape(c.name.lower())}(?![a-z0-9_])', low):
            used.add(c.qualified)
    return used


def measure(records: list[dict], schemas: dict[str, Schema], **kw) -> dict:
    """Scores the linker against the columns the gold queries reference.

    Recall is what decides whether the linker is usable: a column it drops is
    a column the model cannot use. Precision only reports how much prompt was
    saved.
    """
    per_schema: dict[str, dict] = {}
    for r in records:
        if not r.get("sql") or r["schema"] not in schemas:
            continue
        sch = schemas[r["schema"]]
        gold = columns_used(r["sql"], sch)
        if not gold:
            continue
        got = set(link(r["question"], sch, **kw).columns)
        d = per_schema.setdefault(r["schema"], {
            "items": 0, "recall_sum": 0.0, "precision_sum": 0.0, "complete": 0,
            "kept_all": 0, "all_columns": len(sch.columns()), "kept_sum": 0,
            "misses": {}})
        d["items"] += 1
        d["recall_sum"] += len(gold & got) / len(gold)
        d["precision_sum"] += len(gold & got) / max(1, len(got))
        d["kept_sum"] += len(got)
        if gold <= got:
            d["complete"] += 1
        for missed in gold - got:
            d["misses"][missed] = d["misses"].get(missed, 0) + 1
    out = {}
    for name, d in per_schema.items():
        n = d["items"]
        out[name] = {
            "items": n,
            "column_recall": round(d["recall_sum"] / n, 4),
            "column_precision": round(d["precision_sum"] / n, 4),
            "questions_with_every_needed_column": f"{d['complete']}/{n}",
            "complete_rate": round(d["complete"] / n, 4),
            "columns_kept_mean": round(d["kept_sum"] / n, 1),
            "columns_in_schema": d["all_columns"],
            "most_missed": sorted(d["misses"].items(), key=lambda kv: -kv[1])[:5]}
    return out


if __name__ == "__main__":
    import argparse
    import json
    import sys

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="training/datasets")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--keep", type=int, default=8)
    ap.add_argument("--min-score", type=float, default=1.0)
    a = ap.parse_args()

    root = Path(a.data)
    recs = [json.loads(line) for line in (root / f"core_{a.split}.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    schemas = {}
    for db in sorted((root / "_schemas").glob("*.db")):
        if db.stem.endswith("_b"):
            continue
        schemas[db.stem] = read_schema(db)
    if not schemas:
        print("no schema databases found; run training/data/build.py first", file=sys.stderr)
        raise SystemExit(1)

    res = measure(recs, schemas, keep=a.keep, min_score=a.min_score)
    print(f"Schema linking on the {a.split} split "
          f"(keep={a.keep}, min_score={a.min_score})\n")
    worst = 1.0
    for name, d in sorted(res.items()):
        print(f"  {name}")
        print(f"    items                      {d['items']}")
        print(f"    column recall              {d['column_recall']}   <- the figure that matters")
        print(f"    column precision           {d['column_precision']}")
        print(f"    every needed column kept   {d['questions_with_every_needed_column']}"
              f" ({d['complete_rate']})")
        print(f"    columns kept on average    {d['columns_kept_mean']} of {d['columns_in_schema']}")
        if d["most_missed"]:
            print(f"    most often dropped         {d['most_missed']}")
        worst = min(worst, d["complete_rate"])
    print(f"\n  Worst complete-recall rate across schemas: {worst:.1%}")
    print("  A dropped column is information the model cannot recover, so recall below 1.0")
    print("  is a cost this linker imposes, not a detail. Compare against keeping the whole")
    print("  schema before using it in the prompt.")
