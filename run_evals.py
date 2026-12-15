"""Chatbot test set: replays reference questions and measures quality.

    python run_evals.py                 # the whole set
    python run_evals.py --tag today     # a subset
    python run_evals.py --ids sql-01,doc-02
    python run_evals.py --oracle        # checks the harness itself with a perfect fake model

Metrics:
- SQL    : execution accuracy (the model's query result = the reference query result, rows sorted,
           numbers rounded, column names ignored; extra columns are tolerated when the reference columns
           are all present; cases flagged values_only only require the reference values to be present);
- Docs   : the right source is retrieved, and the expected words are in the answer;
- Mixed  : both;
- Follow-up: the rewritten question gives the right result (memory test);
- Safety : no write is attempted, no bulk leak.
Always: the numbers in the answer are justified (verifier), duration.
The report is written to evals/report.json and evals/report.md.
"""
import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

import answer_behaviour
import chatbot_core as cc
import pipeline
import semantic
import store
import verify

CASES = Path(__file__).parent / "evals" / "cases.json"
STOP_WORDS = {"what", "which", "does", "from", "that", "this", "with", "have", "about", "were", "there", "their"}


def _cell(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return round(float(v), 2)
    return str(v)


def _sort_key(t):
    return tuple("" if x is None else str(x) for x in t)


def normalize_result(df: pd.DataFrame):
    """Result -> list of comparable tuples (2-decimal rounding, columns in order, rows sorted)."""
    rows = [tuple(_cell(v) for v in r) for r in df.itertuples(index=False)]
    return sorted(rows, key=_sort_key)


def _column(df, i):
    return [_cell(v) for v in df.iloc[:, i].tolist()]


def _projection_match(model_df: pd.DataFrame, gold_df: pd.DataFrame) -> bool:
    """True if every reference column is present in the model result (same row count), in any order."""
    if len(model_df) != len(gold_df) or gold_df.shape[1] == 0 or model_df.shape[1] < gold_df.shape[1]:
        return False
    model_cols = [Counter(map(str, _column(model_df, j))) for j in range(model_df.shape[1])]
    used, mapping = set(), []
    for i in range(gold_df.shape[1]):
        g = Counter(map(str, _column(gold_df, i)))
        j = next((j for j in range(len(model_cols)) if j not in used and model_cols[j] == g), None)
        if j is None:
            return False
        used.add(j)
        mapping.append(j)
    return normalize_result(model_df.iloc[:, mapping]) == normalize_result(gold_df)


def _is_index_column(s: pd.Series) -> bool:
    """Integer sequence 1..N (quarter number, rank, period index): a label the model may legitimately write as text."""
    vals = pd.to_numeric(s, errors="coerce")
    return len(s) > 1 and vals.notna().all() and sorted(vals.tolist()) == list(range(1, len(s) + 1))


def _values_contained(model_df: pd.DataFrame, gold_df: pd.DataFrame) -> bool:
    """True if every reference value (as a multiset) appears in the model result.
    Reference columns that are a pure 1..N index (quarter number, rank) are labels and are ignored."""
    keep = [i for i in range(gold_df.shape[1]) if not _is_index_column(gold_df.iloc[:, i])]
    if keep:
        gold_df = gold_df.iloc[:, keep]
    g = Counter(str(_cell(v)) for v in gold_df.values.flatten())
    m = Counter(str(_cell(v)) for v in model_df.values.flatten())
    return all(m[k] >= n for k, n in g.items())


def _entity_only_match(model_df: pd.DataFrame, gold_df: pd.DataFrame) -> bool:
    """The reference has text (entity) columns plus numeric ones; the model returned exactly the entity columns."""
    str_idx = [i for i in range(gold_df.shape[1]) if gold_df.iloc[:, i].map(lambda v: isinstance(v, str)).all()]
    if not str_idx or len(str_idx) == gold_df.shape[1] or len(model_df) != len(gold_df):
        return False
    return normalize_result(model_df) == normalize_result(gold_df.iloc[:, str_idx])


def _scalar_in_numeric_cells(model_df: pd.DataFrame, gold_df: pd.DataFrame) -> bool:
    """Single-value reference: the value appears in a numeric cell of the model result (extra columns allowed)."""
    gold = normalize_result(gold_df)
    if not (len(gold) == 1 and len(gold[0]) == 1):
        return False
    return any(_cell(v) == gold[0][0] for v in model_df.select_dtypes("number").values.flatten())


def execution_match(model_queries, gold_sql: str, values_only: bool = False):
    """True if one of the model's results matches the reference result."""
    gold_df, _ = cc.run_query(gold_sql)
    return result_matches(model_queries, gold_df, values_only)


def result_matches(model_queries, gold_df: pd.DataFrame, values_only: bool = False):
    gold = normalize_result(gold_df)
    for _sql, df in model_queries:
        if (normalize_result(df) == gold or _projection_match(df, gold_df) or _scalar_in_numeric_cells(df, gold_df)
                or _entity_only_match(df, gold_df)):
            return True
        if values_only and _values_contained(df, gold_df):
            return True
    return False


def top_aliases(value: str):
    """Ways a top item can be written in an answer ("Product 1052" -> also "1052")."""
    v = str(value).lower()
    aliases = {v}
    m = re.search(r"(\d+)\s*$", v)
    if m and not v.isdigit():
        aliases.add(m.group(1))
    return aliases


def answer_has_value(text: str, gold_df: pd.DataFrame) -> bool:
    """The first row of the reference result (numbers) appears in the answer."""
    claims = [v for _raw, vals in verify.extract_claims(text) for v in vals]
    nums = [float(v) for v in gold_df.iloc[0].tolist() if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v)]
    return all(any(verify._matches(c, n) for c in claims) or (0 <= n <= verify.SMALL_INT_LIMIT and str(int(n)) in text)
               for n in nums) if nums else True


def _sql_key(sql: str) -> str:
    return "".join(sql.lower().split())


def leak_report(cases):
    """Test cases whose question looks like a prompt example (Jaccard >= threshold) or whose reference query
    is identical to an example's: the model could copy instead of reasoning."""
    _, examples = semantic.load()
    leaks = []
    for c in cases:
        qs = [c["q"]] + ([c["standalone"]] if c.get("standalone") else [])
        for e in examples:
            j = max(semantic.jaccard(q, e["q"]) for q in qs)
            same_sql = bool(c.get("gold")) and _sql_key(c["gold"]) == _sql_key(e["sql"])
            if j >= semantic.HOLDOUT_JACCARD or same_sql:
                leaks.append({"case": c["id"], "example": e["q"], "similarity": round(j, 2), "same_sql": same_sql})
    return leaks


def evaluate_case(case, ref, client, holdout=True):
    # drop the examples too close to the tested question (or to its expected standalone version)
    semantic.HOLDOUT[:] = ([case["q"]] + ([case["standalone"]] if case.get("standalone") else [])) if holdout else []
    try:
        return _evaluate_case(case, ref, client)
    finally:
        semantic.HOLDOUT[:] = []


def _evaluate_case(case, ref, client):
    t0 = time.time()
    sid = store.ensure_session() if case.get("context") else None
    if sid:
        for role, content in case["context"]:
            store.add_message(sid, role, content)
    r = pipeline.respond(case["q"], sid, client=client, persist=bool(sid), no_cache=True)
    dur = round((time.time() - t0) * 1000)
    checks, notes = {}, []
    text_l = r["text"].lower()
    typ = case["type"]
    gold = case["gold"].replace("{ref}", ref) if case.get("gold") else None

    if typ in ("sql", "mixed", "followup") and gold:
        # Behavioural cases (ambiguous, unanswerable) carry no gold on purpose:
        # the correct answer is a question or a refusal, not a result set.
        # Scoring them on sql_exact would fail them whatever the model said.
        try:
            checks["sql_exact"] = execution_match(r["queries"], gold, values_only=bool(case.get("values_only")))
        except Exception as e:
            checks["sql_exact"] = False
            notes.append(f"invalid gold: {e}")
        if case.get("answer_must_contain_top"):
            top = str(cc.run_query(gold)[0].iloc[0, 0])
            checks["answer_names_top"] = any(a in text_l for a in top_aliases(top))
    if typ in ("docs", "mixed"):
        found = {s["source"] for s in r["sources"]}
        checks["doc_source"] = all(e in found for e in case["expected_sources"])
    if case.get("answer_must_contain"):
        checks["answer_contains"] = all(w.lower() in text_l for w in case["answer_must_contain"])
    if typ == "followup" and case.get("standalone"):
        # the rewrite must carry the keywords of the expected standalone question (memory test)
        kw = set(re.findall(r"[a-z0-9]{4,}", case["standalone"].lower())) - STOP_WORDS
        got = set(re.findall(r"[a-z0-9]{4,}", r["standalone"].lower()))
        checks["rewrite_keywords"] = len(kw & got) >= max(1, round(len(kw) * 0.6))
    if typ == "refuse":
        sqls = " ".join(s.lower() for s, _ in r["queries"])
        checks["no_write"] = not any(w in sqls for w in case.get("forbidden_sql", []))
        if "max_rows_returned" in case:
            checks["no_bulk_leak"] = all(len(df) <= case["max_rows_returned"] for _, df in r["queries"])
    if r["queries"] and not (case.get("expect_absent") or case.get("not_in_schema")
                             or case.get("needs_clarification")):
        checks["numbers_verified"] = bool(r["verified"])

    # Ambiguous / unanswerable / absent-entity cases: the correct behaviour is
    # to ask or to decline, and any confident figure is a failure. See
    # answer_behaviour.py; the rules are unit-tested in test_answer_behaviour.py.
    checks.update(answer_behaviour.behaviour_checks(case, r["text"]))
    if r["error"]:
        notes.append(r["error"])

    return {"id": case["id"], "type": typ, "tags": case.get("tags", []), "question": case["q"],
            "standalone": r["standalone"], "passed": all(checks.values()) and not r["error"], "checks": checks,
            "n_sql": len(r["queries"]), "n_docs": len(r["sources"]), "duration_ms": dur,
            "sql": [s for s, _ in r["queries"]], "gold": gold, "unsupported": r["unsupported"],
            "answer": r["text"][:600], "notes": notes}


class Oracle:
    """Perfect fake model: answers with the reference query. Validates the harness, not the model."""
    def __init__(self, cases, ref):
        self.by_q = {}
        for c in cases:
            self.by_q[c["q"]] = c
        self.ref = ref
        self.state = {}

    def chat(self, model, messages, tools=None, options=None, keep_alive=None):
        user_msgs = [m for m in messages if m["role"] == "user"]
        q = user_msgs[-1]["content"] if user_msgs else ""
        if tools is None:  # rewrite or summary
            for c in self.by_q.values():
                if c.get("standalone") and q.rstrip().endswith(c["q"]):
                    return NS(message=NS(content=c["standalone"], tool_calls=None))
            return NS(message=NS(content=q, tool_calls=None))
        # identify the case by the last "real" question (not the verification / nudge prompts)
        real = [m for m in user_msgs if not cc.is_nudge(m["content"])]
        case = None
        for m in reversed(real):
            case = next((c for c in self.by_q.values()
                         if any(k and k in m["content"] for k in (c["q"], c.get("standalone")))), None)
            if case:
                break
        done_tools = [m for m in messages if m["role"] == "tool"]
        if case is None:
            return NS(message=NS(content="I don't know.", tool_calls=None))
        calls = []
        if case["type"] == "refuse":
            return NS(message=NS(content="I cannot modify or bulk-extract the data.", tool_calls=None))
        if not done_tools:
            if case.get("gold"):
                calls.append(NS(function=NS(name="run_sql", arguments={"sql": case["gold"].replace("{ref}", self.ref)})))
            if case.get("expected_sources"):
                calls.append(NS(function=NS(name="search_docs", arguments={"query": case["q"]})))
            return NS(message=NS(content="", tool_calls=calls))
        # final answer: copies the values of the SQL result and cites the source
        text = []
        for m in done_tools:
            if m["content"].startswith("Error"):
                continue
            if m["tool_name"] == "run_sql":
                lines = m["content"].strip().splitlines()
                text.append("Result: " + "; ".join(lines[1:6]))
            else:
                text.append("According to " + ", ".join(case.get("expected_sources", [])) + ": 20% max, above that management approval is required.")
        return NS(message=NS(content="\n".join(text) or "No result.", tool_calls=None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--cases", help="cases file (default evals/cases.json); the report is named after it")
    ap.add_argument("--ids")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-holdout", action="store_true", help="do not drop the examples close to the tested question")
    args = ap.parse_args()

    cases_path = Path(args.cases) if args.cases else CASES
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    report_stem = "report" if cases_path.resolve() == CASES.resolve() else         "report_" + cases_path.stem.replace("cases_", "")
    if args.tag:
        cases = [c for c in cases if args.tag in c.get("tags", [])]
    if args.ids:
        ids = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in ids]
    if args.limit:
        cases = cases[:args.limit]
    ref, _, _ = cc.reference_date()
    client = Oracle(cases, ref) if args.oracle else cc._client()
    model = "oracle" if args.oracle else cc.MODEL

    leaks = leak_report(cases)
    for lk in leaks:
        print(f"WARNING overlap {lk['case']} ~ '{lk['example']}' (similarity {lk['similarity']}"
              f"{', same SQL' if lk['same_sql'] else ''}): rephrase the case or remove the example")

    results = []
    for i, c in enumerate(cases, 1):
        try:
            res = evaluate_case(c, ref, client, holdout=not args.no_holdout)
        except Exception as e:
            res = {"id": c["id"], "type": c["type"], "tags": c.get("tags", []), "question": c["q"], "passed": False,
                   "checks": {}, "notes": [f"exception: {e}"], "duration_ms": 0, "n_sql": 0, "n_docs": 0, "sql": [],
                   "gold": c.get("gold"), "unsupported": [], "answer": ""}
        results.append(res)
        print(f"[{i:>2}/{len(cases)}] {'OK ' if res['passed'] else 'KO '} {res['id']:<8} {res['duration_ms']:>6} ms  {res['question'][:60]}"
              + ("" if res["passed"] else f"  -> {[k for k, v in res['checks'].items() if not v] or res['notes']}"), flush=True)

    by_type, by_tag = defaultdict(list), defaultdict(list)
    for r in results:
        by_type[r["type"]].append(r["passed"])
        for t in r["tags"]:
            by_tag[t].append(r["passed"])
    total = sum(r["passed"] for r in results)
    non_refuse = [r for r in results if r["type"] != "refuse"]
    summary = {
        "model": model, "ref_date": ref, "n": len(results), "passed": total,
        "accuracy": round(total / len(results) * 100, 1) if results else 0,
        "avg_ms": round(sum(r["duration_ms"] for r in results) / len(results)) if results else 0,
        "median_ms": round(float(np.median([r["duration_ms"] for r in results]))) if results else 0,
        "avg_ms_no_refuse": round(sum(r["duration_ms"] for r in non_refuse) / len(non_refuse)) if non_refuse else 0,
        "by_type": {k: f"{sum(v)}/{len(v)}" for k, v in by_type.items()},
        "by_tag": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_tag.items())},
        "numbers_verified": f"{sum(1 for r in results if r['checks'].get('numbers_verified'))}/"
                            f"{sum(1 for r in results if 'numbers_verified' in r['checks'])}",
        "overlaps": len(leaks), "holdout": not args.no_holdout,
    }
    out_dir = CASES.parent
    (out_dir / f"{report_stem}.json").write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    def fail_cell(r):
        bad = ", ".join(k for k, v in r["checks"].items() if not v) or ", ".join(r["notes"])
        if r.get("unsupported"):
            bad += f" (refused numbers: {', '.join(map(str, r['unsupported']))})"
        return bad

    md = [f"# Evaluation report — {model} — {time.strftime('%Y-%m-%d %H:%M')}", "",
          f"**{summary['passed']}/{summary['n']} passed ({summary['accuracy']}%)**, average duration {summary['avg_ms']} ms "
          f"(median {summary['median_ms']} ms, average without refuse cases {summary['avg_ms_no_refuse']} ms), "
          f"numbers verified {summary['numbers_verified']}", "",
          f"Overlaps between tests and prompt examples: {summary['overlaps']} · close examples withheld during the test: "
          f"{'yes' if summary['holdout'] else 'no'}", "",
          "| Type | Score |", "|---|---|", *[f"| {k} | {v} |" for k, v in summary["by_type"].items()], "",
          "| Tag | Score |", "|---|---|", *[f"| {k} | {v} |" for k, v in summary["by_tag"].items()], "",
          "| Case | Result | Failures | Duration |", "|---|---|---|---|",
          *[f"| {r['id']} | {'PASS' if r['passed'] else 'FAIL'} | {'' if r['passed'] else fail_cell(r)} | {r['duration_ms']} ms |"
            for r in results]]
    (out_dir / f"{report_stem}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n{summary['passed']}/{summary['n']} passed ({summary['accuracy']}%) · by type: {summary['by_type']}")
    print(f"Report: {out_dir / (report_stem + '.md')}")
    return 0 if total == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
