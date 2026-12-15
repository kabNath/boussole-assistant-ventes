"""Number verification: every number cited in an answer must exist in the SQL results
(or in the user's question / the retrieved document excerpts).

No LLM judge: regex extraction, rounding-tolerant comparison, English and French number formats.
"""
import re

import pandas as pd

# Numbers never treated as numeric claims
SMALL_INT_LIMIT = 31          # "top 10", "3 products", days of the month
YEAR_RANGE = (1990, 2100)

_DATE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{1,2}:\d{2}\b")
# The group separator must include the comma. Without it "1,204,330.50" -- the
# commonest English format -- matched nothing, extract_claims returned [], and
# verify.check() then reported ok=True with checked=0: a fabricated figure
# passed numerical verification in silence. parse_number already handled the
# comma and returns both readings where the grouping is ambiguous.
_NUM = re.compile(
    r"(?<![\w.,])"
    r"(\d{1,3}(?:[,   ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
    r"(?:\s*(billions?|bn|millions?|thousands?|k|M)\b)?(?![\w.,]*\d)", re.I)
_MULT = {"k": 1e3, "thousand": 1e3, "thousands": 1e3, "m": 1e6, "million": 1e6, "millions": 1e6,
         "bn": 1e9, "billion": 1e9, "billions": 1e9}


def parse_number(raw: str):
    """Possible values of a written number ("1,234" can be 1234 or 1.234)."""
    s = re.sub(r"[   ]", "", raw)
    if "," in s and "." in s:
        s = s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", ".")
        return [float(s)]
    if "," in s:
        head, tail = s.rsplit(",", 1)
        vals = [float(head.replace(",", "") + "." + tail)]
        if len(tail) == 3:
            # "45,000" -> also 45000; "1,204,330" -> also 1204330. The grouped
            # reading used to be offered only for a single comma, so a
            # multi-grouped English figure such as 1,204,330 yielded 1204.33
            # alone and a correct answer was reported as unsupported.
            vals.append(float(head.replace(",", "") + tail))
        return vals
    return [float(s)]


def extract_claims(text: str):
    """List of (raw_text, [values]) for every "claim-like" number in the answer."""
    clean = _DATE.sub(" ", text)
    out = []
    for m in _NUM.finditer(clean):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        vals = parse_number(raw)
        if unit:
            vals = [v * _MULT.get(unit, 1) for v in vals]
        v0 = vals[0]
        if v0.is_integer() and 0 <= v0 <= SMALL_INT_LIMIT and not unit:
            continue
        if v0.is_integer() and YEAR_RANGE[0] <= v0 <= YEAR_RANGE[1] and len(raw) == 4:
            continue
        out.append((m.group(0).strip(), vals))
    return out


def evidence_values(texts):
    """Numbers written in the question or in retrieved document excerpts: quoting them is not an invention."""
    vals = set()
    for t in texts or []:
        for m in _NUM.finditer(_DATE.sub(" ", str(t))):
            unit = (m.group(2) or "").lower()
            for v in parse_number(m.group(1)):
                vals.add(v * _MULT.get(unit, 1) if unit else v)
    return vals


MAX_PAIRWISE_ROWS = 12


def _pairwise(values):
    """Derived comparisons inside ONE column: absolute differences and percentage changes between any two values."""
    out = set()
    for i, a in enumerate(values):
        for j, b in enumerate(values):
            if i == j:
                continue
            a, b = float(a), float(b)
            out.add(abs(a - b))
            if a:
                pct = round((b - a) / abs(a) * 100, 1)
                out.update((pct, abs(pct)))
    return out


def result_values(queries):
    """All numeric values present in the results (cells, column totals and means, row count)."""
    vals = set()
    for _sql, df in queries:
        if df is None or not isinstance(df, pd.DataFrame):
            continue
        vals.add(float(len(df)))
        for col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if s.empty:
                # text column: numbers inside labels ("iPhone 15", "Desk 140cm") are not numeric claims
                for txt in df[col].dropna().astype(str).unique()[:500]:
                    for m in re.finditer(r"\d+(?:[.,]\d+)?", txt):
                        vals.update(parse_number(m.group(0)))
                continue
            vals.update(float(x) for x in s.tolist())
            vals.add(float(s.sum()))
            if len(s) > 1:
                vals.add(float(s.mean()))
            if 2 <= len(s) <= MAX_PAIRWISE_ROWS:
                vals.update(_pairwise(s.tolist()))
        # row / total percentages for numeric columns (market shares, etc.)
        num_cols = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().all()]
        for c in num_cols:
            s = pd.to_numeric(df[c])
            tot = float(s.sum())
            if tot:
                vals.update(float(x) / tot * 100 for x in s.tolist())
    return vals


def _matches(claim: float, value: float) -> bool:
    if claim == value:
        return True
    diff = abs(claim - value)
    # rounding tolerance: to the unit for large numbers, relative otherwise
    return diff <= 0.5 + 1e-9 or diff <= 0.005 * max(abs(value), 1e-9)


def check(text: str, queries, evidence=()):
    """Returns {"ok", "checked", "unsupported": [texts]}. Without any SQL query there is nothing to verify.
    evidence: extra texts (question, document excerpts) whose numbers may be quoted."""
    if not queries:
        return {"ok": True, "checked": 0, "unsupported": []}
    values = result_values(queries) | evidence_values(evidence)
    unsupported = []
    claims = extract_claims(text)
    for raw, vals in claims:
        if not any(_matches(c, v) for c in vals for v in values):
            unsupported.append(raw)
    return {"ok": not unsupported, "checked": len(claims), "unsupported": unsupported}
