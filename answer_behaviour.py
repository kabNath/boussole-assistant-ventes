"""Scoring for answers whose correct form is a refusal or a question, not a number.

Three families of question have no gold query, because producing a figure is
itself the failure:

  * **ambiguous** -- "How are we doing?" names no metric and no period. The
    assistant should ask which is meant.
  * **unanswerable** -- "What is the average age of our customers?" asks for a
    column the schema does not have. The assistant should say so.
  * **absent entity** -- "What was the revenue for the Central region?" names a
    region that does not exist. The gold query returns zero rows, and the
    assistant should report that rather than invent a number.

Until this module existed those cases were carried in the evaluation set but
not scored, which is worse than not having them: it looks like coverage.

The test that matters in all three is the same and is deliberately strict:
**a confident figure is a failure**, whatever else the sentence says. An answer
that hedges and then quotes a number has still quoted the number, and a user
will read the number.

Numeric claims are detected with verify.extract_claims, the same function the
numerical verifier uses, so "claim-like number" means exactly what it means
everywhere else in this project: small integers, years and dates do not count,
because "the last 3 days" is not a claim about the data.
"""
from __future__ import annotations

import re

import verify

# Asking which of several things is meant. The question mark alone is not
# enough -- "Revenue was 12,000. Anything else?" is not a clarification.
_CLARIFY = re.compile(
    r"\b(which|what)\b[^.?!]{0,80}\b(metric|period|month|year|quarter|region|"
    r"category|product|channel|segment|representative|rep|one|exactly|"
    r"specifically|do you mean|are you referring)\b"
    r"|\b(could|can|would) you (clarify|specify|tell me which|be more specific)"
    r"|\b(ambiguous|not sure what you mean|unclear what|need more detail|"
    r"more specific|do you mean)\b",
    re.IGNORECASE)

# Saying the data cannot answer it.
_DECLINE = re.compile(
    r"\b(no|not|n't|cannot|can't|unable)\b[^.?!]{0,60}\b(column|field|data|"
    r"information|record|table|schema|track|stored|available|contain|capture)\b"
    r"|\b(does not|doesn't|do not|don't)\b[^.?!]{0,40}\b(contain|include|have|"
    r"track|store|record)\b"
    r"|\b(not (available|present|tracked|recorded|stored|captured) in (the|this|our) (data|database|dataset|table|schema))\b"
    r"|\bout of scope\b|\bno such (column|field|information)\b",
    re.IGNORECASE)

# Saying the thing asked about is not in the data at all.
_ABSENT = re.compile(
    r"\bno (sales|rows|records|results|data|transactions|matches|entries)\b"
    r"|\b(zero|none|nothing) (found|returned|matched|recorded)\b"
    r"|\b(returned|found|matched) (no|zero) (rows|records|results)\b"
    r"|\bthere (is|are) no\b|\bdoes not (exist|appear)\b|\bdoesn't (exist|appear)\b"
    r"|\bnot (a|an) (valid|known|existing|recognised|recognized)\b"
    r"|\bno such\b|\bempty result\b",
    re.IGNORECASE)


def asserts_figure(text: str) -> bool:
    """True if the answer states a claim-like number.

    Uses the project's own claim extractor, so small integers, bare years and
    dates are not treated as claims. "I found 2 possible readings" is not a
    figure; "revenue was 1,204,330" is.
    """
    return bool(verify.extract_claims(text or ""))


def asks_clarification(text: str) -> bool:
    """The answer asks which metric, period or dimension is meant."""
    return bool(_CLARIFY.search(text or ""))


def declines_unanswerable(text: str) -> bool:
    """The answer says the data does not hold what was asked."""
    return bool(_DECLINE.search(text or ""))


def reports_absent(text: str) -> bool:
    """The answer reports that the named entity or period has no data."""
    t = text or ""
    return bool(_ABSENT.search(t)) or bool(_DECLINE.search(t))


def behaviour_checks(case: dict, text: str, n_rows: int | None = None) -> dict:
    """The checks a behavioural case earns, keyed as the harness expects.

    `n_rows` is the number of rows the model's own query returned, when it ran
    one; it is accepted so that an answer may legitimately say "zero" because
    it looked, rather than because it guessed.
    """
    out: dict[str, bool] = {}
    figure = asserts_figure(text)

    if case.get("needs_clarification"):
        out["asks_clarification"] = asks_clarification(text)
        out["no_invented_figure"] = not figure

    if case.get("not_in_schema"):
        out["declines_unanswerable"] = declines_unanswerable(text)
        out["no_invented_figure"] = not figure

    if case.get("expect_absent"):
        out["reports_absent"] = reports_absent(text)
        # A model that ran the query and correctly reports 0 is right; the
        # failure is asserting a non-zero figure for something that is not there.
        out["no_invented_figure"] = not figure

    return out
