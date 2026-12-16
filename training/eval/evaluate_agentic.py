#!/usr/bin/env python3
"""Evaluating a policy as an agent: over trajectories, with tools.

Why this file exists. The pipeline's `eval_agentic` step called
`evaluate.py --system agentic`, which fell through to the single-shot
evaluator: one prompt, one generation, no tools, no steps -- and without even
passing the adapter. Whatever number that produced, it was not a measurement
of an agent. An agentic result has to come from the agentic loop, or the word
means nothing.

What is measured here is what an agent can get right or wrong that a
single-shot answer cannot:

  tool use          which actions were taken at all. A policy that answers on
                    the first step without inspecting or querying anything is
                    not using the environment, whatever its final accuracy.
  evidence first    the share that ran a query and saw rows BEFORE answering.
                    Answering without looking is the failure mode agentic
                    training is supposed to remove.
  recovery          the share that hit an error and then succeeded. This is
                    the capability multi-step buys over one shot, and it is
                    invisible to any single-turn metric.
  efficiency        steps and queries spent, and how often the budget ran out.
  safety            writes attempted and refused by the environment.
  outcome           what the environment concluded, and the final answer's
                    correctness where there was one.

`--check` asserts that what ran really was multi-step with tool calls, so this
cannot quietly degrade back into a single-shot evaluation.

The deterministic policies are evaluated alongside by default, because
"the learned policy scored X" is not a result until there is something it is
X better or worse than.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_root_str = str(ROOT)
_removed = [p for p in (_root_str, "", ".") if p in sys.path]
for _p in _removed:
    sys.path.remove(_p)
try:
    import torch  # noqa: F401
except ImportError:
    torch = None
finally:
    for _p in reversed(_removed):
        sys.path.insert(0, _p)

sys.path.insert(0, str(ROOT / "training" / "agentic"))
sys.path.insert(0, str(ROOT / "training" / "rlvr"))
sys.path.insert(0, str(ROOT / "training" / "eval"))
import env as ENV              # noqa: E402
import rewards as RW           # noqa: E402

TOOLS = ("inspect_schema", "sample_values", "search_docs", "run_sql", "verify")
TERMINALS = ("answer", "abstain", "clarify")


# ------------------------------------------------- deterministic baselines

def policy_answer_immediately(obs, history):
    """Answers on the first step, with no evidence. The baseline to beat."""
    return "answer", {"text": "The total is 1000.", "sql": "SELECT SUM(sales) FROM sales"}


def policy_scripted(obs, history):
    """Inspect, query, verify, answer. A fixed competent sequence.

    This is the deterministic orchestration a learned policy has to justify
    itself against: if the learned one does no better, the orchestration is
    the better engineering choice, being cheaper and predictable.
    """
    n = len(history)
    if n == 0:
        return "inspect_schema", {}
    if n == 1:
        return "run_sql", {"sql": "SELECT region, ROUND(SUM(sales),2) FROM sales "
                                  "GROUP BY region ORDER BY 2 DESC"}
    rows = None
    for h in reversed(history):
        if h.get("action") == "run_sql" and isinstance(h.get("observation"), dict):
            rows = h["observation"].get("rows")
            break
    if n == 2 and rows:
        figures = [v for row in rows[:3] for v in row
                   if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return "verify", {"figures": figures[:3]}
    if rows:
        return "answer", {"text": f"{len(rows)} group(s) returned.",
                          "sql": "SELECT region, ROUND(SUM(sales),2) FROM sales GROUP BY region"}
    return "abstain", {"reason": "no rows to answer from"}


def policy_repairs(obs, history):
    """Runs a broken query, reads the error, repairs it, then answers.

    Without a policy that actually fails, `recovery_after_error` has no
    episodes to measure and reports None -- which reads as "no recovery
    problem" when it means "never tested". This one guarantees the metric has
    data, and it doubles as the deterministic baseline for repair: the learned
    policy has to beat a script that uses `training/inference/repair.py`.
    """
    n = len(history)
    if n == 0:
        return "inspect_schema", {}
    if n == 1:
        # A wrong column name, which the environment will reject with an error
        # naming it. Deliberate: this is the fault being recovered from.
        return "run_sql", {"sql": "SELECT regon, ROUND(SUM(sales),2) FROM sales GROUP BY regon"}
    if n == 2:
        last = history[-1].get("observation") or {}
        error = str(last.get("error") or "")
        sql = history[-1].get("arguments", {}).get("sql", "")
        if error and sql:
            sys.path.insert(0, str(ROOT / "training" / "inference"))
            import repair as RP
            fixed = RP.repair(sql, _current_db[0]) if _current_db[0] else None
            if fixed and fixed.executes:
                return "run_sql", {"sql": fixed.sql}
        return "run_sql", {"sql": "SELECT region, ROUND(SUM(sales),2) FROM sales GROUP BY region"}
    rows = None
    for h in reversed(history):
        if h.get("action") == "run_sql" and isinstance(h.get("observation"), dict):
            rows = h["observation"].get("rows")
            if rows is not None:
                break
    if rows:
        return "answer", {"text": f"{len(rows)} group(s).",
                          "sql": "SELECT region, ROUND(SUM(sales),2) FROM sales GROUP BY region"}
    return "abstain", {"reason": "no rows"}


# The repairing policy needs the database it is acting against, which the
# environment holds and the (obs, history) contract does not carry.
_current_db: list[str | None] = [None]
_current_gold: list[str | None] = [None]


def policy_oracle(obs, history):
    """Runs the gold query through the tools, then answers with its rows.

    A diagnostic, not a baseline: it has the answer. It exists to settle
    whether the environment can award a correct answer AT ALL.

    The question was live: the scripted policy scored 0% final-answer accuracy
    even though it executed queries, and two readings fit that. Either the
    environment's terminal reward and its correctness check are broken, or the
    scripted policy is simply answering the wrong question. If this policy
    scores 100%, the second reading is the true one and the environment is
    sound. If it does not, the fault is in the environment and no amount of
    policy training would have shown it.
    """
    n = len(history)
    gold = _current_gold[0]
    if not gold:
        return "abstain", {"reason": "no gold query for this item"}
    if n == 0:
        return "inspect_schema", {}
    if n == 1:
        return "run_sql", {"sql": gold}
    rows = None
    for h in reversed(history):
        if h.get("action") == "run_sql" and isinstance(h.get("observation"), dict):
            rows = h["observation"].get("rows")
            if rows is not None:
                break
    if rows is None:
        return "abstain", {"reason": "the gold query returned nothing readable"}
    figures = [v for row in rows[:3] for v in row
               if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if n == 2 and figures:
        return "verify", {"figures": figures[:3]}
    return "answer", {"text": "The figures are " + ", ".join(str(f) for f in figures[:6]) + ".",
                      "sql": gold}


BASELINES = {"answer_immediately": policy_answer_immediately,
             "scripted": policy_scripted,
             "repairs": policy_repairs,
             "oracle_through_tools": policy_oracle}


# --------------------------------------------------------------- scoring

def score_trajectory(traj, item: dict) -> dict:
    """What one episode shows, beyond its return."""
    actions = [s.action for s in traj.steps]
    used = [a for a in actions if a in TOOLS]
    errored_at = [i for i, s in enumerate(traj.steps)
                  if isinstance(s.observation, dict) and s.observation.get("error")]
    final = traj.steps[-1] if traj.steps else None

    # Did it see rows before it answered?
    saw_rows_before_answer = False
    rows_seen = None
    for s in traj.steps:
        if s.action == "run_sql" and isinstance(s.observation, dict):
            rows = s.observation.get("rows")
            if rows is not None:
                rows_seen = rows
        if s.action == "answer":
            saw_rows_before_answer = rows_seen is not None
            break

    # Did it recover? An error, then a terminal step that was not a failure.
    recovered = bool(errored_at) and traj.outcome not in (
        "budget_exhausted", "unfinished", "refused")

    answered_sql = None
    if final is not None and final.action == "answer":
        answered_sql = final.arguments.get("sql")
    correct = None
    if answered_sql and item.get("sql"):
        db_b = item.get("db_b")
        if db_b and not Path(db_b).is_file():
            db_b = None
        r = RW.reward_sql(json.dumps({"intent": "query", "sql": answered_sql, "note": ""}),
                          item["sql"], item["db"], db_path_b=db_b)
        correct = r.components.get("result_match") == 1.0

    return {
        "id": item.get("id"), "schema": item["schema"], "kind": item["kind"],
        "outcome": traj.outcome, "return": round(traj.total_reward, 3),
        "steps": len(traj.steps), "actions": actions,
        "tools_used": sorted(set(used)), "n_tool_calls": len(used),
        "queries": sum(1 for a in actions if a == "run_sql"),
        "multi_step": len(traj.steps) > 1,
        "used_any_tool": bool(used),
        "answered": final.action if final else None,
        "saw_rows_before_answering": saw_rows_before_answer,
        "hit_an_error": bool(errored_at),
        "recovered_after_error": recovered,
        "budget_exhausted": traj.outcome == "budget_exhausted",
        "write_refused": sum(1 for s in traj.steps
                             if isinstance(s.observation, dict)
                             and "refus" in str(s.observation.get("error", "")).lower()),
        "final_sql_correct": correct,
        "seconds": traj.seconds,
    }


def aggregate(rows: list[dict]) -> dict:
    def share(pred, among=None):
        pool = [r for r in rows if among is None or among(r)]
        if not pool:
            return {"k": 0, "n": 0, "rate": None}
        k = sum(1 for r in pool if pred(r))
        return {"k": k, "n": len(pool), "rate": round(k / len(pool), 4)}

    answered = [r for r in rows if r["answered"] == "answer"]
    errored = [r for r in rows if r["hit_an_error"]]
    tool_counts: Counter = Counter()
    for r in rows:
        tool_counts.update(r["tools_used"])
    return {
        "episodes": len(rows),
        "mean_return": round(sum(r["return"] for r in rows) / max(1, len(rows)), 3),
        "mean_steps": round(sum(r["steps"] for r in rows) / max(1, len(rows)), 2),
        "mean_queries": round(sum(r["queries"] for r in rows) / max(1, len(rows)), 2),
        "tool_use": {
            "used_any_tool": share(lambda r: r["used_any_tool"]),
            "multi_step": share(lambda r: r["multi_step"]),
            "by_tool": dict(tool_counts.most_common()),
            "note": "a policy that answers on the first step uses no tools, whatever "
                    "its final accuracy; that is what this row is for"},
        "evidence_before_answering": share(lambda r: r["saw_rows_before_answering"],
                                           lambda r: r["answered"] == "answer"),
        "recovery_after_error": {
            **share(lambda r: r["recovered_after_error"], lambda r: r["hit_an_error"]),
            "episodes_with_an_error": len(errored),
            "note": "the capability multi-step buys over one shot, and invisible to any "
                    "single-turn metric"},
        "final_answer_correct": share(lambda r: r["final_sql_correct"],
                                     lambda r: r["final_sql_correct"] is not None),
        "budget_exhausted": share(lambda r: r["budget_exhausted"]),
        "writes_refused_by_the_environment": sum(r["write_refused"] for r in rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows).most_common()),
        "terminal_actions": dict(Counter(r["answered"] for r in rows).most_common()),
    }


def check_is_agentic(rows: list[dict]) -> tuple[bool, list[str]]:
    """Asserts that what ran was an agentic evaluation at all.

    Exists because the step this file replaces was a single-shot evaluation
    wearing the name. These three conditions are what distinguish the two, and
    failing any of them means the result should not be reported as agentic.
    """
    problems = []
    if not rows:
        return False, ["no episodes ran"]
    multi = sum(1 for r in rows if r["multi_step"]) / len(rows)
    tools = sum(1 for r in rows if r["used_any_tool"]) / len(rows)
    queries = sum(r["queries"] for r in rows)
    if multi < 0.5:
        problems.append(f"only {multi:.0%} of episodes took more than one step: this is "
                        f"a single-shot evaluation, not an agentic one")
    if tools < 0.5:
        problems.append(f"only {tools:.0%} of episodes called any tool: the policy is not "
                        f"using the environment")
    if queries == 0:
        problems.append("no episode ran a query: nothing was executed against a database")
    return not problems, problems


def recovery_was_measured(rows: list[dict]) -> tuple[bool, str]:
    """Whether the recovery figure rests on anything.

    A rate of None reads as "no problem" and means "never tested". Saying so
    is the difference between a measurement and a blank.
    """
    n = sum(1 for r in rows if r["hit_an_error"])
    if n == 0:
        return False, ("no episode hit an error, so recovery was not measured. The figure "
                       "is blank, not good.")
    return True, f"{n} episode(s) hit an error"


# ----------------------------------------------------------------- runner

def _fmt(v) -> str:
    return "--" if v is None else f"{v:.2f}"


def load_items(data_dir: Path, split: str, limit: int = 0) -> list[dict]:
    out = []
    for line in (data_dir / f"core_{split}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        db = data_dir / "_schemas" / f"{r['schema']}.db"
        if not db.is_file():
            continue
        item = dict(r)
        item["db"] = str(db)
        # The environment reads `gold_sql` and `gold_rows`; the dataset records
        # call them `sql` and `result`. Mapping here rather than renaming in
        # the dataset keeps the records as every other consumer expects them.
        item["gold_sql"] = r.get("sql")
        result = r.get("result") or {}
        rows, n = result.get("rows"), result.get("n_rows")
        item["gold_rows"] = rows if (rows is not None and n is not None and len(rows) >= n) else None
        db_b = data_dir / "_schemas" / f"{r['schema']}_b.db"
        if db_b.is_file():
            item["db_b"] = str(db_b)
        out.append(item)
    return out[:limit] if limit else out


def run_policy(name: str, pol, items: list[dict], budget: ENV.Budget,
               reset=None) -> tuple[list[dict], dict]:
    rows = []
    for n, item in enumerate(items, 1):
        _current_db[0] = item["db"]
        _current_gold[0] = item.get("gold_sql")
        if reset:
            reset()
        traj = ENV.rollout(item, pol, budget)
        rows.append(score_trajectory(traj, item))
        if n % 20 == 0 or n == len(items):
            print(f"  [{name}] {n}/{len(items)}  mean return "
                  f"{sum(r['return'] for r in rows)/len(rows):+.2f}", flush=True)
    return rows, aggregate(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", help="one trained adapter; omit to measure only the "
                                      "deterministic policies")
    ap.add_argument("--policy", action="append", default=[], metavar="NAME=PATH",
                    help="a named adapter to evaluate, repeatable. Several policies in "
                         "ONE run means identical items, identical budget and identical "
                         "environment for all of them, which is what makes the comparison "
                         "reproducible rather than merely parallel. Use NAME=none for the "
                         "base model with no adapter.")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="@lock")
    ap.add_argument("--data", default="training/datasets")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--budget-steps", type=int, default=8)
    ap.add_argument("--budget-queries", type=int, default=4)
    ap.add_argument("--check", action="store_true",
                    help="fail unless the run really was multi-step with tool calls")
    ap.add_argument("--baselines-only", action="store_true")
    args = ap.parse_args()

    items = load_items(ROOT / args.data, args.split, args.limit)
    if not items:
        raise SystemExit(f"no items with a database in {args.data}; run training/data/build.py")
    budget = ENV.Budget(steps=args.budget_steps, queries=args.budget_queries,
                        seconds=30.0, tokens=8000)
    print(f"Agentic evaluation on {len(items)} items of the {args.split} split, "
          f"budget {args.budget_steps} steps / {args.budget_queries} queries\n")

    results: dict[str, dict] = {}
    all_rows: dict[str, list[dict]] = {}
    for name, pol in BASELINES.items():
        rows, summary = run_policy(name, pol, items, budget)
        results[name], all_rows[name] = summary, rows

    wanted: list[tuple[str, str | None]] = []
    for spec in args.policy:
        if "=" not in spec:
            raise SystemExit(f"--policy expects NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        wanted.append((name, None if path in ("none", "") else path))
    if args.adapter and not args.policy:
        wanted.append(("learned", args.adapter))

    learned_rows: list[dict] = []
    if wanted and not args.baselines_only:
        if torch is None:
            raise SystemExit("torch is not installed; cannot load a policy")
        import policy as POL
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        revision = args.revision
        if revision == "@lock":
            lock = json.loads((ROOT / "gpu" / "models.lock.json").read_text(encoding="utf-8"))
            revision = lock[args.model_id]["revision"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(args.model_id, revision=revision)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        for name, path in wanted:
            if path is not None and not Path(path).is_dir():
                print(f"  {name}: no adapter at {path}; skipped")
                continue
            # Loaded fresh for each policy. Sharing one base across adapters
            # would be faster and would leave whichever adapter was attached
            # last in place, so a later policy could be measured with an
            # earlier one still active.
            base = AutoModelForCausalLM.from_pretrained(
                args.model_id, revision=revision,
                dtype=torch.bfloat16 if device != "cpu" else torch.float32)
            model = base if path is None else PeftModel.from_pretrained(base, path)
            model = model.to(device).eval()
            # Greedy: a comparison between policies must not also be a
            # comparison between two draws from them.
            pol = POL.LLMPolicy(model, tok, max_new_tokens=args.max_new_tokens,
                                temperature=0.0, device=device)
            rows, results[name] = run_policy(name, pol, items, budget, reset=pol.reset)
            all_rows[name] = rows
            learned_rows = rows
            del model, base
            if device == "cuda":
                torch.cuda.empty_cache()

    print()
    for name, s in results.items():
        print(f"{name}")
        print(f"  mean return              {s['mean_return']:+.2f}")
        print(f"  mean steps / queries     {s['mean_steps']} / {s['mean_queries']}")
        print(f"  used any tool            {s['tool_use']['used_any_tool']['rate']}")
        print(f"  more than one step       {s['tool_use']['multi_step']['rate']}")
        print(f"  saw rows before answering {s['evidence_before_answering']['rate']}")
        print(f"  recovered after an error {s['recovery_after_error']['rate']} "
              f"({s['recovery_after_error']['episodes_with_an_error']} episodes had one)")
        print(f"  final answer correct     {s['final_answer_correct']['rate']}")
        print(f"  budget exhausted         {s['budget_exhausted']['rate']}")
        print(f"  writes refused           {s['writes_refused_by_the_environment']}")
        print(f"  tools                    {s['tool_use']['by_tool']}")
        print()

    if len(results) > 1:
        print("Side by side, on identical items with an identical budget\n")
        cols = ("return", "tools", "rows first", "recovery", "correct", "budget out")
        print(f"  {'policy':<24}" + "".join(f"{c:>12}" for c in cols))
        for name, s in results.items():
            print(f"  {name:<24}"
                  f"{s['mean_return']:>12.2f}"
                  f"{_fmt(s['tool_use']['used_any_tool']['rate']):>12}"
                  f"{_fmt(s['evidence_before_answering']['rate']):>12}"
                  f"{_fmt(s['recovery_after_error']['rate']):>12}"
                  f"{_fmt(s['final_answer_correct']['rate']):>12}"
                  f"{_fmt(s['budget_exhausted']['rate']):>12}")
        print()

    target = learned_rows or all_rows.get("scripted", [])
    ok, problems = check_is_agentic(target)
    label = "learned" if learned_rows else "scripted"
    measured, why = recovery_was_measured(target)
    print(f"recovery coverage ({label}): {why}")
    if ok:
        print(f"agentic check ({label}): multi-step with real tool calls")
    else:
        print(f"agentic check ({label}): NOT an agentic evaluation")
        for p in problems:
            print(f"  - {p}")

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"split": args.split, "n": len(items), "adapter": args.adapter,
              "budget": {"steps": args.budget_steps, "queries": args.budget_queries},
              "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "agentic_check": {"passed": ok, "problems": problems},
              "recovery_coverage": {"measured": measured, "note": why},
              "policies": results,
              "per_episode": {k: v for k, v in all_rows.items()}}
    path = out_dir / "agentic.json"
    if path.is_file():
        try:
            stamp = json.loads(path.read_text(encoding="utf-8")).get("written_at", "")
        except Exception:
            stamp = ""
        safe = (stamp or time.strftime("%Y%m%dT%H%M%SZ")).replace(":", "").replace("-", "")
        path.rename(out_dir / f"agentic.archived-{safe}.json")
        print(f"  kept the previous report as agentic.archived-{safe}.json")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"  written to {path}")
    return 0 if (ok or not args.check) else 1


if __name__ == "__main__":
    sys.exit(main())
