"""PROPOSAL, NOT WIRED IN — a general rendering rule for `answer_must_contain_top`.

Nothing imports this. It is here to be reviewed, tested and adopted (or
rejected) deliberately, after the model's real answer to i-11 has been read.

The problem with the current rule, stated generally rather than as one case:

    top_aliases('2023-01') -> {'2023-01', '01'}
    checks['answer_names_top'] = any(a in answer.lower() for a in aliases)

It is wrong in two independent directions at once.

  Too strict — only the machine rendering is accepted. A top value that is a
  date, an amount or an identifier has conventional human renderings, and an
  answer using one of them is correct. "January 2023" contains neither
  '2023-01' nor '01'.

  Too loose — the fallback alias is a bare numeric substring tested with `in`.
  For top '2023-01' the alias '01' matches inside "2,401 units", "101 orders"
  or "$1,015": the check passes on an answer that never names the right month.

The rule below is written for the general shape of a value, not for i-11:

  * ISO month (YYYY-MM) and ISO date (YYYY-MM-DD) get their conventional
    renderings: month name, abbreviated month name, with and without the year,
    and the common numeric orders.
  * every alias is matched on word boundaries, so a number inside a larger
    number no longer counts.
  * the bare-number fallback is kept for identifiers like 'Product 1052', where
    answering '1052' is genuinely naming the item — but it is now bounded too.

Adopting it changes the outcome of any case using `answer_must_contain_top`, so
it must be adopted with its tests, not quietly.
"""
from __future__ import annotations

import re

MONTHS = ["january", "february", "march", "april", "may", "june",
          "july", "august", "september", "october", "november", "december"]
ISO_MONTH = re.compile(r"^(\d{4})-(\d{2})$")
ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def top_aliases(value: str) -> set[str]:
    """Ways the top item may legitimately be written in an answer."""
    v = str(value).strip().lower()
    aliases = {v}

    m = ISO_MONTH.match(v)
    if m:
        year, mm = m.group(1), int(m.group(2))
        if 1 <= mm <= 12:
            name = MONTHS[mm - 1]
            aliases |= {name, name[:3], f"{name} {year}", f"{name[:3]} {year}",
                        f"{mm:02d}/{year}", f"{mm}/{year}", f"{year}/{mm:02d}"}
        return aliases

    m = ISO_DATE.match(v)
    if m:
        year, mm, dd = m.group(1), int(m.group(2)), int(m.group(3))
        if 1 <= mm <= 12:
            name = MONTHS[mm - 1]
            aliases |= {f"{dd} {name} {year}", f"{name} {dd}, {year}",
                        f"{dd:02d}/{mm:02d}/{year}", f"{mm:02d}/{dd:02d}/{year}"}
        return aliases

    tail = re.search(r"(\d+)\s*$", v)        # 'Product 1052' -> '1052'
    if tail and not v.isdigit():
        aliases.add(tail.group(1))
    return aliases


def answer_names_top(answer: str, value: str) -> bool:
    """True if the answer names the top item, matched on word boundaries."""
    text = answer.lower()
    for a in top_aliases(value):
        if re.search(rf"(?<![0-9a-z]){re.escape(a)}(?![0-9a-z])", text):
            return True
    return False
