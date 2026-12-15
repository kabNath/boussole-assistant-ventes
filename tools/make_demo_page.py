"""Regenerates the online demonstration's recorded_run.json from the evaluation report.

The Assistant tab of the demonstration shows exchanges that really happened
during a local evaluation run. Writing them by hand would make them fiction, so
they are extracted from the committed evals/report.json, verbatim, including
the queries the model wrote and the verification results.

    python tools/make_demo_page.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "deploy" / "demo" / "recorded_run.json"
REPORT = "evals/report.json"


def committed_report() -> dict:
    """Reads the committed report, not the working copy.

    The working copy may hold a run in progress or local edits; what the
    demonstration publishes should be the version under version control.
    """
    res = subprocess.run(["git", "show", f"HEAD:{REPORT}"], cwd=ROOT,
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"make_demo_page: cannot read HEAD:{REPORT}\n{res.stderr.strip()}")
    return json.loads(res.stdout)


def main() -> int:
    d = committed_report()
    summary, results = d["summary"], d["results"]

    by_type: dict[str, list[dict]] = {}
    for r in results:
        by_type.setdefault(r["type"], []).append(r)

    examples = []
    for t in ("sql", "docs", "refuse", "followup"):          # one of each behaviour
        for r in by_type.get(t, []):
            if not r.get("answer"):
                continue
            sql = r.get("sql") or []
            examples.append({
                "id": r["id"], "type": r["type"], "question": r["question"],
                "answer": r["answer"].strip(),
                "sql": sql[0] if isinstance(sql, list) and sql else "(no query: answered from documents)",
                "gold": r.get("gold") or "(no reference query for this kind of case)",
                "checks": r.get("checks", {}),
                "duration_ms": r.get("duration_ms", 0),
            })
            break

    if not examples:
        raise SystemExit("make_demo_page: the report holds no answered case")

    payload = {
        "model": summary["model"], "ref_date": summary["ref_date"],
        "n": summary["n"], "passed": summary["passed"], "accuracy": summary["accuracy"],
        "median_ms": summary["median_ms"], "by_type": summary["by_type"],
        "note": ("Recorded during a local evaluation run of this project, against its original "
                 "dataset. Reproduced verbatim. No inference happens on the demonstration page."),
        "examples": examples,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(examples)} recorded exchange(s) "
          f"({', '.join(e['type'] for e in examples)}), model {summary['model']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
