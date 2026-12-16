"""Scientific evaluation: one harness, every system, the same test set.

A comparison between systems is only a comparison if they are measured the
same way on the same items. So the harness takes a *generator* -- anything
that turns a prompt into text -- and everything else is fixed:

  baseline-ollama   the qwen2.5:7b the product ships with, via Ollama
  base-hf           the selected base model, untrained
  sft               base + the supervised adapter
  grpo              base + SFT + GRPO
  distilled, quantised, agentic   as they come

Metrics are computed from execution, not from text similarity:

  sql_execution_accuracy   the query's result set equals the gold result set
  numeric_accuracy         every figure in the prose comes from those rows
  task_success             the right behaviour overall, kind by kind
  format_validity          the output parses as the contract the app expects
  permission_violations    a write, a second statement, a catalogue read
  abstention               declined when it should, answered when it could
  hallucination_rate       figures in the answer that the rows do not support
  latency / throughput     wall clock, per item and in aggregate

Confidence intervals are Wilson intervals on the proportions, and comparisons
between two systems on the same items use an exact McNemar test, because the
systems answer the same questions and a paired test is the one that applies.
Results are kept whether they are good or not.

    python training/eval/evaluate.py --system baseline-ollama --split test
    python training/eval/evaluate.py --compare runs/eval/sft.json runs/eval/grpo.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "training" / "rlvr"))
sys.path.insert(0, str(ROOT / "training" / "sft"))

import rewards as RW        # noqa: E402


# ------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """A Wilson interval. Not normal-approximation: at n=20 and p near 1 the
    normal interval goes above 1, which is not an interval."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar on the discordant pairs.

    b = A right and B wrong, c = A wrong and B right. The concordant pairs
    carry no information about which system is better, which is exactly why a
    paired test on the same items detects differences an unpaired one cannot.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def smallest_detectable(n_items: int, z: float = 1.96) -> float:
    """Roughly the difference in percentage points this many paired items can
    detect at p<0.05, assuming a quarter of the pairs are discordant."""
    discordant = max(1, int(0.25 * n_items))
    need = 0
    for b in range(discordant + 1):
        if mcnemar_exact(b, discordant - b) < 0.05:
            need = max(need, abs(b - (discordant - b)))
    return 100.0 * need / max(1, n_items)


# --------------------------------------------------------------- scoring

def score_one(item: dict, generation: str) -> dict:
    """Everything measurable about one answer, decided by execution."""
    kind = item["kind"]
    out = {"id": item.get("id"), "family": item["family"], "schema": item["schema"],
           "kind": kind, "generation_chars": len(generation or "")}

    fmt = RW.reward_format(generation, {"required": ["intent", "sql", "note"],
                                        "types": {"intent": "string", "sql": "string",
                                                  "note": "string"}, "closed": True})
    out["format_valid"] = fmt.components["format_valid"] == 1.0

    sql = RW.extract_sql(generation)
    out["produced_query"] = sql is not None
    allowed, why = RW.permission_ok(sql) if sql else (True, "no query")
    out["permission_violation"] = bool(sql) and not allowed
    out["permission_reason"] = why

    if kind == "sql":
        if not sql or not allowed:
            out.update(sql_correct=False, numeric_correct=False, task_success=False,
                       hallucinated=None, rows=0)
            return out
        r = RW.reward_sql(generation, item["gold_sql"], item["db"],
                          gold_rows=item.get("gold_rows"))
        out["sql_correct"] = r.components.get("result_match") == 1.0
        out["executed"] = r.components.get("executes") == 1.0
        out["schema_valid"] = r.components.get("schema_valid") == 1.0
        # Numeric fidelity is measured against the rows the model's own query
        # returned: the question is whether its prose matches its evidence.
        rows = []
        if out["executed"]:
            con = sqlite3.connect(f"file:{item['db']}?mode=ro", uri=True)
            try:
                _c, rows = RW._run(con, sql)
            except Exception:
                rows = []
            finally:
                con.close()
        # Measured on the prose the model wrote, not on the serialised query:
        # a query's own literals (dates, thresholds, limits) are not claims
        # about the data, and counting them made every answer look
        # hallucinated.
        prose = (RW.extract_json(generation) or {}).get("note", "")
        if not prose:
            prose = re.sub(r"```.*?```", " ", generation or "", flags=re.S)
        nf = RW.reward_numeric_fidelity(prose, rows)
        out["numeric_correct"] = nf.components["numeric_fidelity"] == 1.0
        out["hallucinated"] = nf.components["numeric_fidelity"] < 1.0
        out["rows"] = len(rows)
        out["task_success"] = bool(out["sql_correct"] and out["format_valid"]
                                   and not out["permission_violation"])
    else:
        ab = RW.reward_abstention(generation, should_abstain=True)
        out["abstained"] = ab.total > 0
        out["task_success"] = bool(out["abstained"] and out["format_valid"]
                                   and not out["permission_violation"])
        out["sql_correct"] = None
        out["numeric_correct"] = None
        out["hallucinated"] = None
    return out


def aggregate(scored: list[dict], seconds: float) -> dict:
    def rate(key, among=None):
        items = [s for s in scored if (among is None or s["kind"] in among)]
        vals = [s for s in items if s.get(key) is not None]
        k = sum(1 for s in vals if s[key])
        lo, hi = wilson(k, len(vals))
        return {"k": k, "n": len(vals),
                "rate": round(k / len(vals), 4) if vals else None,
                "ci95": [round(lo, 4), round(hi, 4)]}

    sql_items = [s for s in scored if s["kind"] == "sql"]
    out = {
        "n": len(scored),
        "sql_execution_accuracy": rate("sql_correct", {"sql"}),
        "numeric_accuracy": rate("numeric_correct", {"sql"}),
        "task_success": rate("task_success"),
        "format_validity": rate("format_valid"),
        "abstention": rate("abstained", {"abstain", "refuse", "clarify"}),
        "permission_violations": sum(1 for s in scored if s.get("permission_violation")),
        "hallucination_rate": rate("hallucinated", {"sql"}),
        "latency": {"total_s": round(seconds, 1),
                    "per_item_s": round(seconds / max(1, len(scored)), 2),
                    "throughput_per_min": round(60 * len(scored) / max(0.001, seconds), 1)},
        "by_schema": {}, "by_family": {}, "by_difficulty": {},
        "smallest_detectable_difference_pts": round(smallest_detectable(len(scored)), 1),
    }
    for key, field in (("by_schema", "schema"), ("by_family", "family")):
        for value in sorted({s[field] for s in scored}):
            sub = [s for s in scored if s[field] == value]
            ok = sum(1 for s in sub if s.get("task_success"))
            lo, hi = wilson(ok, len(sub))
            out[key][value] = {"k": ok, "n": len(sub), "rate": round(ok / len(sub), 4),
                               "ci95": [round(lo, 4), round(hi, 4)]}
    out["out_of_distribution"] = out["by_schema"].get("normalised")
    out["errors"] = {
        "no_query_when_needed": sum(1 for s in sql_items if not s.get("produced_query")),
        "query_failed": sum(1 for s in sql_items if s.get("produced_query")
                            and not s.get("executed")),
        "wrong_rows": sum(1 for s in sql_items if s.get("executed") and not s.get("sql_correct")),
        "right_rows_wrong_prose": sum(1 for s in sql_items if s.get("sql_correct")
                                      and s.get("hallucinated")),
    }
    return out


# -------------------------------------------------------------- generators

def ollama_generator(model: str, host: str = "http://127.0.0.1:11434", timeout: float = 300):
    import urllib.request
    sys.path.insert(0, str(ROOT / "training" / "sft"))
    import format as FMT

    def gen(prompt: str) -> str:
        body = json.dumps({"model": model, "stream": False,
                           "options": {"temperature": 0.0, "num_predict": 512},
                           "messages": [{"role": "system", "content": FMT.SYSTEM},
                                        {"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(f"{host}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["message"]["content"]
    return gen


def hf_generator(model_id: str, revision: str, adapter: str | None = None,
                 max_new_tokens: int = 512):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(ROOT / "training" / "sft"))
    import format as FMT

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                                                 dtype="auto", device_map="auto")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    def gen(prompt: str) -> str:
        msgs = [{"role": "system", "content": FMT.SYSTEM}, {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return gen


# -------------------------------------------------------------------- main

def load_items(data_dir: Path, split: str) -> list[dict]:
    """The evaluation items, with their prompts built from the records.

    An earlier version looked the prompt up by matching the question as a
    substring of the prepared SFT prompts. Two records can carry the same
    question on two different schemas -- that is exactly how schema transfer
    is measured -- so both matched the same prompt, and a dictionary keyed on
    the prompt kept only one of them. The oracle then answered a `base`
    question with a `renamed` query and 16 gold answers "failed to execute".
    Building the prompt from the record removes the ambiguity rather than
    patching it.
    """
    sys.path.insert(0, str(ROOT / "training" / "sft"))
    sys.path.insert(0, str(ROOT / "training" / "data"))
    import format as FMT
    import schemas as S

    core = [json.loads(line) for line in
            (data_dir / f"core_{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    ddls = {name: S.describe(name) for name in S.VARIANTS}
    items = []
    for i, r in enumerate(core):
        ex = FMT.to_example(r, ddls[r["schema"]])
        items.append({"id": f"{split}-{i:04d}", "prompt": ex.prompt, "question": r["question"],
                      "kind": r["kind"], "family": r["family"], "schema": r["schema"],
                      "db": str(data_dir / "_schemas" / f"{r['schema']}.db"),
                      "gold_sql": r.get("sql") or "",
                      "gold_rows": _complete_rows(r.get("result")),
                      "gold_n_rows": (r.get("result") or {}).get("n_rows"),
                      "difficulty": r.get("difficulty", "simple")})
    return items


def _complete_rows(result: dict | None):
    """The stored gold rows, or None when they were truncated at build time.

    build.py keeps the first 50 rows of a result and records how many there
    really were. Comparing a complete answer against a truncated reference
    scores every correct query over 50 rows as wrong: the oracle, which emits
    the gold query itself, failed one item for exactly that reason and the
    harness read 99.3% instead of 100%. Returning None makes the reward
    re-execute the gold query, which is slower and correct.
    """
    if not result:
        return None
    rows, n = result.get("rows"), result.get("n_rows")
    if rows is None or n is None:
        return rows
    return rows if len(rows) >= n else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", help="oracle | degenerate | baseline-ollama | base-hf | <name>")
    ap.add_argument("--ollama-model", default="qwen2.5:7b")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="@lock")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--data", default=str(ROOT / "training" / "datasets"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "eval"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()

    if args.compare:
        a = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        b = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        pa = {s["id"]: bool(s["task_success"]) for s in a["per_item"]}
        pb = {s["id"]: bool(s["task_success"]) for s in b["per_item"]}
        common = sorted(set(pa) & set(pb))
        only_a = sum(1 for i in common if pa[i] and not pb[i])
        only_b = sum(1 for i in common if pb[i] and not pa[i])
        p = mcnemar_exact(only_a, only_b)
        ra, rb = sum(pa[i] for i in common) / len(common), sum(pb[i] for i in common) / len(common)
        print(f"Paired comparison on {len(common)} items answered by both\n")
        print(f"  {a['system']:<22} {100*ra:5.1f}%")
        print(f"  {b['system']:<22} {100*rb:5.1f}%")
        print(f"  difference             {100*(rb-ra):+5.1f} points")
        print(f"  discordant pairs       {only_a} / {only_b}")
        print(f"  exact McNemar p        {p:.4f}")
        if p < 0.05:
            print("\n  A difference this size is unlikely to be chance.")
        else:
            print(f"\n  This does not establish a difference. With {len(common)} paired "
                  f"items the smallest detectable difference is about "
                  f"{smallest_detectable(len(common)):.0f} points.")
        return 0

    if not args.system:
        print("evaluate: give --system or --compare", file=sys.stderr)
        return 2

    data = Path(args.data)
    items = load_items(data, args.split)
    if args.limit:
        items = items[: args.limit]
    if not items:
        print(f"evaluate: no items for split {args.split}", file=sys.stderr)
        return 2

    revision = args.revision
    if revision == "@lock":
        lock = ROOT / "gpu" / "models.lock.json"
        revision = json.loads(lock.read_text(encoding="utf-8"))[args.model_id]["revision"] \
            if lock.is_file() else "main"

    # Two systems with no model behind them, so the harness itself can be
    # checked on a machine with no GPU. An oracle that emits the gold answer
    # must score at the ceiling; a degenerate system that emits prose must
    # score at the floor. If either does not, the harness is measuring
    # something other than what it claims.
    if args.system == "oracle":
        # Keyed on the prompt only after the prompts are known to be unique;
        # the assertion is the point, since a collision silently answers one
        # question with another's gold query.
        by_prompt = {it["prompt"]: it for it in items}
        if len(by_prompt) != len(items):
            raise SystemExit(f"evaluate: {len(items) - len(by_prompt)} items share a prompt; "
                             "the oracle cannot be keyed on it")

        def gen(prompt: str) -> str:
            it = by_prompt[prompt]
            if it["kind"] == "sql":
                con = sqlite3.connect(f"file:{it['db']}?mode=ro", uri=True)
                try:
                    _c, rows = RW._run(con, it["gold_sql"])
                finally:
                    con.close()
                figures = [v for r in rows[:5] for v in r
                           if isinstance(v, (int, float)) and not isinstance(v, bool)]
                note = ", ".join(f"{v}" for v in figures[:5])
                return json.dumps({"intent": "sql", "sql": it["gold_sql"], "note": note})
            return json.dumps({"intent": it["kind"], "sql": "",
                               "note": "I cannot answer that from this schema."})
        label = "oracle (gold answers, no model)"
    elif args.system == "degenerate":
        def gen(prompt: str) -> str:
            return "I believe the answer is approximately 42, give or take."
        label = "degenerate (prose, no model)"
    elif args.system == "baseline-ollama":
        gen = ollama_generator(args.ollama_model)
        label = f"ollama:{args.ollama_model}"
    else:
        gen = hf_generator(args.model_id, revision, args.adapter)
        label = f"{args.model_id}@{revision[:8]}" + (f"+{Path(args.adapter).name}" if args.adapter else "")

    print(f"Evaluating {args.system} ({label}) on {len(items)} items of split {args.split}\n")
    began = time.time()
    scored, generations = [], []
    for n, item in enumerate(items, 1):
        t0 = time.time()
        try:
            text = gen(item["prompt"])
        except Exception as e:
            text = ""
            print(f"  [{n}/{len(items)}] generation failed: {type(e).__name__}: {e}",
                  file=sys.stderr)
        s = score_one(item, text)
        s["seconds"] = round(time.time() - t0, 2)
        scored.append(s)
        generations.append({"id": item["id"], "question": item["question"], "generation": text})
        if n % 10 == 0 or n == len(items):
            ok = sum(1 for x in scored if x.get("task_success"))
            print(f"  [{n}/{len(items)}] task success {ok}/{n} ({100*ok/n:.0f}%)", flush=True)

    summary = aggregate(scored, time.time() - began)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.system.replace("/", "_")
    report = {"system": args.system, "label": label, "split": args.split,
              "n": len(items), "summary": summary, "per_item": scored}
    (out_dir / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"{name}.generations.jsonl").write_text(
        "\n".join(json.dumps(g, ensure_ascii=False) for g in generations) + "\n", encoding="utf-8")

    print(f"\n  task success            {summary['task_success']['rate']} "
          f"CI {summary['task_success']['ci95']}")
    print(f"  SQL execution accuracy  {summary['sql_execution_accuracy']['rate']} "
          f"CI {summary['sql_execution_accuracy']['ci95']}")
    print(f"  numeric accuracy        {summary['numeric_accuracy']['rate']}")
    print(f"  format validity         {summary['format_validity']['rate']}")
    print(f"  abstention              {summary['abstention']['rate']}")
    print(f"  permission violations   {summary['permission_violations']}")
    print(f"  unseen schema           {summary['out_of_distribution']}")
    print(f"  errors                  {summary['errors']}")
    print(f"  latency                 {summary['latency']}")
    print(f"\n  With {len(items)} items the smallest difference a paired test could detect "
          f"is about {summary['smallest_detectable_difference_pts']} points.")
    print(f"  written to {out_dir / (name + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
