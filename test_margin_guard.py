"""Unit tests for the margin guard (amount vs rate) and its recognition as a nudge."""
import sys

import chatbot_core as cc

RATE_SQL = "SELECT region, ROUND(SUM(profit)*100.0/SUM(unit_price*quantity),1) FROM sales GROUP BY region"
RATE_SQL2 = "SELECT ROUND(SUM(profit)*100.0 / SUM(unit_price * quantity),1) FROM sales"
AMOUNT_SQL = "SELECT region, ROUND(SUM(profit),2) FROM sales GROUP BY region ORDER BY 2 LIMIT 1"
fails = []


def t(name, got, exp):
    if got != exp:
        fails.append(name)
        print(f"FAIL {name}: got {got!r}")


# amount asked, rate formula used -> nudge
t("amount asked, rate sql", cc.margin_guard("In which region is the estimated margin the lowest?", RATE_SQL), cc.NUDGE_MARGIN_AMOUNT)
t("amount asked, rate sql (spaces)", cc.margin_guard("Which category has the highest margin?", RATE_SQL2), cc.NUDGE_MARGIN_AMOUNT)
t("amount asked, amount sql", cc.margin_guard("In which region is the estimated margin the lowest?", AMOUNT_SQL), None)
# rate asked
for q in ["Margin rate by sales channel", "What is the margin in percent by region?", "Margin % per category",
          "What share is the profit ratio?"]:
    t(f"rate asked, rate sql: {q}", cc.margin_guard(q, RATE_SQL), None)
    t(f"rate asked, no division: {q}", cc.margin_guard(q, AMOUNT_SQL), cc.NUDGE_MARGIN_RATE)
# unrelated questions are left alone
t("no margin, no profit", cc.margin_guard("Revenue by region", "SELECT region, SUM(sales) FROM sales GROUP BY region"), None)
t("percentage of something else", cc.margin_guard("What percentage of sales were paid by Credit Card?",
  "SELECT ROUND(100.0*SUM(CASE WHEN payment_method='Credit Card' THEN 1 ELSE 0 END)/COUNT(*),1) FROM sales"), None)
# nudges are recognised
t("is_nudge amount", cc.is_nudge(cc.NUDGE_MARGIN_AMOUNT), True)
t("is_nudge rate", cc.is_nudge(cc.NUDGE_MARGIN_RATE), True)
t("is_nudge real question", cc.is_nudge("Margin rate by channel"), False)
print(f"{len(fails)} failure(s)" if fails else "test_margin_guard: all OK")
sys.exit(1 if fails else 0)
