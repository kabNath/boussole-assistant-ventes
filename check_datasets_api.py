"""Integration checks for dataset selection, inspection and analytics.

Exercises the HTTP surface rather than the functions underneath, because the
failures that matter here are wiring failures: an endpoint that returns the
wrong dataset's numbers, or one that accepts an id it should refuse.

    python check_datasets_api.py
"""
import os
import sys

os.environ.setdefault("SALES_DB", "sales.db")

from fastapi.testclient import TestClient      # noqa: E402

import analytics                               # noqa: E402
import chatbot_core as cc                      # noqa: E402
import server                                  # noqa: E402

failures = []


def check(name, cond, detail=""):
    if not cond:
        failures.append(name)
        print("FAIL", name, f"({detail})" if detail else "")


c = TestClient(server.app)

# --- discovery -------------------------------------------------------------
d = c.get("/api/datasets").json()
ids = [x["id"] for x in d["datasets"]]
check("discovery finds the baseline", "sales.db" in ids, ids)
check("discovery finds the demo set", "demo/demo_sales.db" in ids, ids)
check("exactly one dataset is active", sum(x["is_active"] for x in d["datasets"]) == 1)
check("the demo set is flagged synthetic",
      all(x["synthetic"] for x in d["datasets"] if x["id"].startswith("demo/")))
check("the baseline is not flagged synthetic",
      not next(x for x in d["datasets"] if x["id"] == "sales.db")["synthetic"])

# --- selection changes what every endpoint reports --------------------------
before = c.get("/api/status").json()
r = c.post("/api/dataset", json={"id": "demo/demo_sales.db"})
check("selection succeeds", r.status_code == 200, r.text)
after = c.get("/api/status").json()
check("status names the active dataset", after["dataset"] == "demo/demo_sales.db", after)
check("row count follows the selection", after["rows"] != before["rows"],
      f"{before['rows']} -> {after['rows']}")
check("period follows the selection", after["date_max"] == "2024-12-31", after)
check("schema follows the selection",
      c.get("/api/schema").json()["rows"] == after["rows"])
check("preview follows the selection",
      c.get("/api/preview?limit=5").json()["total"] == after["rows"])

# --- the closed door -------------------------------------------------------
for bad in ["../../etc/passwd", "/etc/passwd", "sales.db/../../../etc/shadow",
            "nope.db", "", "demo/../sales.db"]:
    check(f"refuses id {bad!r}",
          c.post("/api/dataset", json={"id": bad}).status_code == 404)
check("the active dataset is unchanged after refusals",
      c.get("/api/status").json()["dataset"] == "demo/demo_sales.db")

# --- analytics are computed, not invented ----------------------------------
o = c.get("/api/analytics/overview").json()
check("overview names its dataset", o["dataset"] == "demo/demo_sales.db")
check("every KPI has a value", all(k["value"] is not None for k in o["headline"]["kpis"]))
check("a comparison kind is stated",
      o["headline"]["comparison_kind"] in ("preceding_window", "second_half_vs_first"))
check("the monthly series covers two years",
      len(o["revenue_by_month"]["points"]) == 24,
      len(o["revenue_by_month"]["points"]))
check("every response carries its SQL", "sql" in o["revenue_by_month"])

# The headline revenue must equal the sum of its own series, or the dashboard
# is showing two different totals for the same thing.
rev = next(k for k in o["headline"]["kpis"] if k["key"] == "revenue")["value"]
win = o["headline"]["window"]
series = c.get(f"/api/analytics/series?measure=revenue&grain=month"
               f"&start={win['start']}&end={win['end']}").json()
total = round(sum(p["y"] for p in series["points"]), 2)
check("headline revenue equals the sum of the series",
      abs(total - rev) < 0.05, f"{rev} vs {total}")

# Category breakdown must add up to the whole, within rounding.
whole = c.get("/api/analytics/by-dimension?dimension=category&measure=revenue").json()
full = c.get("/api/analytics/series?measure=revenue&grain=year").json()
check("category breakdown sums to the yearly totals",
      abs(sum(p["y"] for p in whole["points"]) - sum(p["y"] for p in full["points"])) < 0.05)

# --- validation ------------------------------------------------------------
check("unknown dimension is refused",
      c.get("/api/analytics/by-dimension?dimension=hack").status_code == 400)
check("unknown measure is refused",
      c.get("/api/analytics/series?measure=secrets").status_code == 400)
check("unknown grain is refused",
      c.get("/api/analytics/series?grain=century").status_code == 400)
check("options lists only allowed dimensions",
      set(c.get("/api/analytics/options").json()["dimensions"]) == set(analytics.DIMENSIONS))

# --- restore ---------------------------------------------------------------
c.post("/api/dataset", json={"id": "sales.db"})
check("selection can be restored", c.get("/api/status").json()["dataset"] == "sales.db")

print(f"{len(failures)} failure(s)" if failures else
      "check_datasets_api: all OK")
sys.exit(1 if failures else 0)
