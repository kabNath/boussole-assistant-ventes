"""Deterministic time resolver: turns the periods named in a question into SQL predicates on order_date,
using the project's conventions. No LLM involved.

    resolve("Revenue last month", "2024-01-01")
    -> [("last month", "strftime('%Y-%m',order_date) = strftime('%Y-%m','2024-01-01','-1 month')")]
"""
import re

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
_MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS)}
_MONTH_NUM.update({m[:3]: i + 1 for i, m in enumerate(MONTHS)})
_MONTH_NUM["sept"] = 9
_MONTH_RE = "|".join(sorted(_MONTH_NUM, key=len, reverse=True))
_MONTH_NO_MAY = "|".join(m for m in sorted(MONTHS + ["sept"], key=len, reverse=True) if m != "may")

_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_WORDS.update({"thirty": 30, "sixty": 60, "ninety": 90})
_NUM = r"\d+|" + "|".join(sorted((w for w in _WORDS if w != "zero"), key=len, reverse=True))

_UNIT = r"(?P<unit>days?|weeks?|months?|years?)"
# Business users also write "last full calendar month" and "previous complete
# month". Requiring the two words to be adjacent made the deterministic time
# layer miss those entirely, and the question reached the model with no
# resolved window at all.
_PATTERNS = [
    ("month_year", re.compile(rf"\b(?:(?:in|of|during)\s+)?(?P<mon>{_MONTH_RE})\.?,?\s+(?P<year>(?:19|20)\d\d)\b", re.I)),
    ("iso_month", re.compile(r"\b(?P<year>(?:19|20)\d\d)-(?P<mon>0[1-9]|1[0-2])\b")),
    ("last_n", re.compile(rf"\b(?:the\s+)?(?:last|past|previous)\s+(?P<n>{_NUM})\s+{_UNIT}\b", re.I)),
    ("n_ago", re.compile(rf"\b(?P<n>{_NUM})\s+{_UNIT}\s+ago\b", re.I)),
    ("last_week", re.compile(r"\b(?:the\s+)?(?:last|past|this)\s+(?:(?:full|complete|whole|entire|calendar)\s+){0,2}week\b", re.I)),
    ("day_before_yesterday", re.compile(r"\b(?:the\s+)?day\s+before\s+yesterday\b", re.I)),
    ("yesterday", re.compile(r"\byesterday\b", re.I)),
    ("today", re.compile(r"\btoday\b", re.I)),
    ("this_month", re.compile(r"\bthis\s+(?:(?:full|complete|whole|entire|calendar)\s+){0,2}month\b", re.I)),
    ("last_month", re.compile(r"\b(?:last|previous)\s+(?:(?:full|complete|whole|entire|calendar)\s+){0,2}month\b", re.I)),
    ("this_year", re.compile(r"\bthis\s+(?:(?:full|complete|whole|entire|calendar)\s+){0,2}year\b", re.I)),
    ("last_year", re.compile(r"\b(?:last|previous)\s+(?:(?:full|complete|whole|entire|calendar)\s+){0,2}year\b", re.I)),
    ("year", re.compile(r"\b(?P<year>(?:19|20)\d\d)\b")),
]

_DETECT_EXTRA = [
    re.compile(rf"\b(?:{_MONTH_NO_MAY})\b", re.I),
    re.compile(r"\bin\s+may\b", re.I),
    re.compile(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b", re.I),
    re.compile(r"\b(?:per|each|every|by)\s+(?:day|week|month|quarter|year)\b", re.I),
    re.compile(r"\b(?:daily|weekly|monthly|quarterly|yearly|annual|annually)\b", re.I),
    re.compile(r"\b(?:last|past|this|previous|next)\s+(?:day|week|month|quarter|year)s?\b", re.I),
    re.compile(r"\b(?:trend|over time|evolution|so far|year[- ]to[- ]date|ytd|recent|recently|since|until)\b", re.I),
    re.compile(r"\bquarters?\b", re.I),
]


def _num(s: str) -> int:
    return int(s) if s.isdigit() else _WORDS[s.lower()]


def _month_pred(expr: str) -> str:
    return f"strftime('%Y-%m',order_date) = {expr}"


def _find(question: str, ref: str):
    """Ordered list of dicts {phrase, pred, kind, expr?}. Overlapping matches are consumed once."""
    taken, found = [], []

    def free(span):
        return all(span[1] <= a or span[0] >= b for a, b in taken)

    for kind, rx in _PATTERNS:
        for m in rx.finditer(question):
            span = m.span()
            if not free(span):
                continue
            item = None
            if kind == "year":
                before = question[:span[0]].rstrip().lower()
                if before.endswith(("product", "product id", "id", "#", "no.", "number")):
                    continue
                item = dict(pred=f"strftime('%Y',order_date) = '{m['year']}'", kind="year")
            elif kind == "month_year":
                e = f"'{m['year']}-{_MONTH_NUM[m['mon'].lower()]:02d}'"
                item = dict(pred=_month_pred(e), kind="month", expr=e)
            elif kind == "iso_month":
                e = f"'{m['year']}-{m['mon']}'"
                item = dict(pred=_month_pred(e), kind="month", expr=e)
            elif kind == "last_n":
                n, unit = _num(m["n"]), m["unit"].lower().rstrip("s")
                if n < 1:
                    continue
                if unit in ("day", "week"):
                    days = n if unit == "day" else 7 * n
                    item = dict(pred=f"order_date BETWEEN date('{ref}','-{days - 1} days') AND '{ref}'", kind="range")
                elif unit == "month":
                    item = dict(pred=f"order_date >= date('{ref}','start of month','-{n - 1} months')", kind="range")
                else:
                    item = dict(pred=f"strftime('%Y',order_date) >= strftime('%Y','{ref}','-{n - 1} years')", kind="range")
            elif kind == "n_ago":
                n, unit = _num(m["n"]), m["unit"].lower().rstrip("s")
                if unit == "day":
                    item = dict(pred=f"order_date = date('{ref}','-{n} days')", kind="day")
                elif unit == "month":
                    e = f"strftime('%Y-%m','{ref}','-{n} months')"
                    item = dict(pred=_month_pred(e), kind="month", expr=e)
                elif unit == "year":
                    item = dict(pred=f"strftime('%Y',order_date) = strftime('%Y','{ref}','-{n} years')", kind="year")
                else:  # "N weeks ago" is ambiguous: left to the model, but the span is consumed
                    taken.append(span)
                    continue
            elif kind == "last_week":
                item = dict(pred=f"order_date BETWEEN date('{ref}','-6 days') AND '{ref}'", kind="range")
            elif kind == "day_before_yesterday":
                item = dict(pred=f"order_date = date('{ref}','-2 days')", kind="day")
            elif kind == "yesterday":
                item = dict(pred=f"order_date = date('{ref}','-1 day')", kind="day")
            elif kind == "today":
                item = dict(pred=f"order_date = '{ref}'", kind="day")
            elif kind == "this_month":
                e = f"strftime('%Y-%m','{ref}')"
                item = dict(pred=_month_pred(e), kind="month", expr=e)
            elif kind == "last_month":
                e = f"strftime('%Y-%m','{ref}','-1 month')"
                item = dict(pred=_month_pred(e), kind="month", expr=e)
            elif kind == "this_year":
                item = dict(pred=f"strftime('%Y',order_date) = strftime('%Y','{ref}')", kind="year")
            elif kind == "last_year":
                item = dict(pred=f"strftime('%Y',order_date) = strftime('%Y','{ref}','-1 year')", kind="year")
            if item:
                taken.append(span)
                found.append({"phrase": question[span[0]:span[1]].strip(), "start": span[0], **item})
    found.sort(key=lambda d: d["start"])
    return found


def resolve(question: str, ref: str):
    """[(phrase, SQL predicate on order_date)] for each period found in the question, in order."""
    return [(d["phrase"], d["pred"]) for d in _find(question, ref)]


def comparison_predicate(question: str, ref: str):
    """When the question names two or more months: the single predicate to use with GROUP BY month."""
    exprs = [d["expr"] for d in _find(question, ref) if d["kind"] == "month"]
    if len(exprs) < 2:
        return None
    return f"strftime('%Y-%m',order_date) IN ({', '.join(exprs)})"


def detect(question: str) -> bool:
    """True if the question contains any time expression."""
    if _find(question, "2000-01-01"):
        return True
    return any(rx.search(question) for rx in _DETECT_EXTRA)


def prompt_block(question: str, ref: str) -> str:
    """Prompt block listing the resolved periods ('' when there is nothing to say)."""
    items = resolve(question, ref)
    quarter = re.search(r"\bquarters?\b", question, re.I)
    if not items and not quarter:
        return ""
    lines = []
    if items:
        lines.append("Periods already resolved for this question (use these predicates exactly, with the literal "
                     "dates, never another year):")
        lines += [f'- "{phrase}": {pred}' for phrase, pred in items]
        comp = comparison_predicate(question, ref)
        if comp:
            lines.append(f"To compare these periods use ONE query with {comp} GROUP BY month "
                         "(SELECT strftime('%Y-%m',order_date) AS month, ...).")
    if quarter:
        lines.append("Quarter of a date in SQLite (there is no %Q): (CAST(strftime('%m', order_date) AS INTEGER)+2)/3.")
    return "\n".join(lines)
