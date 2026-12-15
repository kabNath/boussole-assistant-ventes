"""Shows, for each failing case, what the model actually answered.

The decision on i-11 turns on one question that no amount of static reading can
settle: did qwen2.5:7b name the right month in words? run_evals already stores
the answer text in the report JSON; this just surfaces it next to the failed
checks and the SQL the model ran, so the verifier is judged against evidence.

    python tools/inspect_eval_answers.py evals/report_heldout2.json
    python tools/inspect_eval_answers.py evals/report_heldout2.json --id i-11
    python tools/inspect_eval_answers.py evals/report_heldout2.json --all
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--id", help="a single case id")
    ap.add_argument("--all", action="store_true", help="passing cases too")
    a = ap.parse_args()

    p = Path(a.report)
    if not p.exists():
        sys.exit(f"{p} does not exist — run the evaluation first.")
    d = json.loads(p.read_text(encoding="utf-8"))
    s = d.get("summary", {})
    print(f"model {s.get('model')} · {s.get('passed')}/{s.get('n')} "
          f"({s.get('accuracy')}%) · reference date {s.get('ref_date')}\n")

    for r in d.get("results", []):
        if a.id and r["id"] != a.id:
            continue
        if not a.all and not a.id and r.get("passed"):
            continue
        failed = [k for k, v in r.get("checks", {}).items() if not v]
        print("=" * 78)
        print(f"{r['id']}  {'PASS' if r.get('passed') else 'FAIL'}   {r['question']}")
        if failed:
            print(f"  failed checks : {failed}")
        if r.get("notes"):
            print(f"  notes         : {r['notes']}")
        print(f"  reference SQL : {r.get('gold')}")
        for q in r.get("sql", []):
            print(f"  model SQL     : {q}")
        print("  --- ANSWER AS WRITTEN BY THE MODEL ---")
        for line in (r.get("answer") or "(empty)").splitlines():
            print(f"    {line}")
        print()


if __name__ == "__main__":
    main()
