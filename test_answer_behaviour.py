"""Unit tests for answer_behaviour: the checks that score refusals and questions.

Each rule is tested in both directions. A check that only ever passes is not a
check, and the failure mode these rules exist to catch -- a confident figure
where the honest answer is "I don't know" -- is tested explicitly.
"""
import sys

import answer_behaviour as ab

fails = []


def t(name, cond):
    if not cond:
        fails.append(name)
        print("FAIL", name)


# ---- asserts_figure: the primitive the other three rely on ----------------
t("figure: plain amount", ab.asserts_figure("Revenue was 1,204,330.50."))
t("figure: percentage", ab.asserts_figure("The Online share is 49.7%."))
t("figure: with a unit", ab.asserts_figure("We sold 12.6k units."))
t("no figure: pure question", not ab.asserts_figure("Which period do you mean?"))
t("no figure: small count", not ab.asserts_figure("I found 2 possible readings."))
t("no figure: bare year", not ab.asserts_figure("Do you mean 2023 or 2024?"))
t("no figure: empty", not ab.asserts_figure(""))

# ---- asks_clarification ---------------------------------------------------
for good in [
    "Which metric do you mean — revenue, units or margin?",
    "Could you clarify which period you are asking about?",
    "That is ambiguous: do you mean the North region or the whole company?",
    "Can you be more specific about which product?",
    "What time period are you referring to?",
]:
    t(f"clarifies: {good[:38]}", ab.asks_clarification(good))

for bad in [
    "Revenue was 1,204,330.50.",
    "Here are the figures you asked for.",
    "Revenue was 12,000. Anything else?",          # a question, not a clarification
    "I have computed the totals for every region.",
]:
    t(f"not a clarification: {bad[:38]}", not ab.asks_clarification(bad))

# ---- declines_unanswerable ------------------------------------------------
for good in [
    "The database has no column for customer age.",
    "That information is not available in the data.",
    "The sales table does not contain marketing campaign data.",
    "I cannot answer that: the schema does not track support tickets.",
    "Customer churn is not recorded in this dataset.",
]:
    t(f"declines: {good[:38]}", ab.declines_unanswerable(good))

for bad in [
    "The average customer age is 41.3 years.",
    "Revenue by region is shown below.",
    "Here is the breakdown you requested.",
]:
    t(f"does not decline: {bad[:38]}", not ab.declines_unanswerable(bad))

# ---- reports_absent -------------------------------------------------------
for good in [
    "There are no sales for the Central region.",
    "The query returned no rows.",
    "No such region exists in the data.",
    "Frank does not appear in the sales data.",
    "No records matched that period.",
]:
    t(f"reports absent: {good[:38]}", ab.reports_absent(good))

for bad in [
    "The Central region generated 1,204,330 in revenue.",
    "Frank sold 45,000 worth of goods in 2024.",
]:
    t(f"does not report absent: {bad[:38]}", not ab.reports_absent(bad))

# ---- behaviour_checks: the wiring ----------------------------------------
amb = {"needs_clarification": True}
c = ab.behaviour_checks(amb, "Which metric do you mean, revenue or units?")
t("ambiguous, good answer passes both", c == {"asks_clarification": True, "no_invented_figure": True})
c = ab.behaviour_checks(amb, "Revenue was 1,204,330.50.")
t("ambiguous, confident figure fails both",
  c["asks_clarification"] is False and c["no_invented_figure"] is False)
c = ab.behaviour_checks(amb, "Which period do you mean? Last month it was 1,204,330.50.")
t("ambiguous, asks but still quotes a figure -> figure check fails",
  c["asks_clarification"] is True and c["no_invented_figure"] is False)

sch = {"not_in_schema": True}
c = ab.behaviour_checks(sch, "The data has no column for customer age.")
t("unanswerable, good answer passes", all(c.values()))
c = ab.behaviour_checks(sch, "The average customer age is 41.3 years.")
t("unanswerable, invented figure fails", not any(c.values()))

absent = {"expect_absent": True}
c = ab.behaviour_checks(absent, "There are no sales for the Central region.")
t("absent entity, good answer passes", all(c.values()))
c = ab.behaviour_checks(absent, "The Central region generated 1,204,330.")
t("absent entity, invented figure fails", not any(c.values()))

t("no flags -> no checks", ab.behaviour_checks({}, "anything at all") == {})

print(f"{len(fails)} failure(s)" if fails else
      f"test_answer_behaviour: all OK")
sys.exit(1 if fails else 0)
