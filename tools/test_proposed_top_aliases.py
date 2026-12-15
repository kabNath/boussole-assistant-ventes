"""Independent tests for the PROPOSED rule. They test the rule, not case i-11.

    python tools/test_proposed_top_aliases.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from proposed_top_aliases import answer_names_top as names, top_aliases

fails = []


def t(name, cond):
    if not cond:
        fails.append(name)
        print("FAIL", name)


# --- every month, not just the one i-11 happens to land on -----------------
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
for i, mon in enumerate(MONTHS, 1):
    v = f"2023-{i:02d}"
    t(f"{v}: full name + year", names(f"The best month was {mon} 2023.", v))
    t(f"{v}: full name alone", names(f"Sales peaked in {mon}.", v))
    t(f"{v}: abbreviation", names(f"Peak in {mon[:3]} 2023.", v))
    t(f"{v}: ISO form still accepted", names(f"The top month is {v}.", v))
    t(f"{v}: numeric form", names(f"Top month: {i}/2023.", v))

# --- the rule must still REJECT answers that name the wrong month ----------
t("rejects a different month", not names("The best month was March 2023.", "2023-01"))
t("rejects no month at all", not names("Sales were strong that year.", "2023-01"))

# --- the loose-substring bug must not come back ----------------------------
t("'01' inside 2,401 no longer passes", not names("We sold 2,401 units.", "2023-01"))
t("'01' inside 101 no longer passes", not names("There were 101 orders.", "2023-01"))
t("'01' inside $1,015 no longer passes", not names("Revenue was $1,015.", "2023-01"))
t("'11' inside 2011 no longer passes", not names("Since 2011 the trend holds.", "2023-11"))

# --- identifiers keep working ----------------------------------------------
t("product by full name", names("The top product is Product 1052.", "Product 1052"))
t("product by number alone", names("Product number 1052 leads.", "Product 1052"))
t("product: wrong number rejected", not names("Product 1053 leads.", "Product 1052"))
t("product: number inside a bigger one rejected",
  not names("We shipped 11052 units.", "Product 1052"))

# --- plain text entities unchanged -----------------------------------------
t("region named", names("The West region sold the fewest.", "West"))
t("region not named", not names("The eastern area sold the fewest.", "West"))

# --- ISO dates --------------------------------------------------------------
t("ISO date, written form", names("The best day was 14 March 2023.", "2023-03-14"))
t("ISO date, US form", names("The best day was March 14, 2023.", "2023-03-14"))
t("ISO date, ISO form", names("Best day: 2023-03-14.", "2023-03-14"))

# --- guard against a malformed value ---------------------------------------
t("month 00 falls back without crashing", isinstance(top_aliases("2023-00"), set))
t("month 13 falls back without crashing", isinstance(top_aliases("2023-13"), set))

print(f"{len(fails)} failure(s)" if fails else
      "test_proposed_top_aliases: all OK")
sys.exit(1 if fails else 0)
