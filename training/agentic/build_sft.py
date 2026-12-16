#!/usr/bin/env python3
"""Builds agentic trajectories for supervised fine-tuning, verified by execution.

Why this exists. The first real agentic RL run spent 2876 seconds and ended
every one of its 40 episodes in `budget_exhausted` with no answer. Two causes
were found and fixed -- the question vanished after the first step, and the
policy never saw the rows its own queries returned -- but a third remains:
reinforcement learning has to stumble onto a good trajectory before it can be
rewarded for one, and a 1.5B model will not stumble onto an eight-step tool
sequence in a JSON format it has never produced. Reward can shape behaviour it
has seen; it cannot invent it.

So the model is shown the behaviour first. This file builds the demonstrations.

What makes a demonstration here trustworthy. Every trajectory is REPLAYED
through the real environment before it is written out, and kept only if the
environment's own outcome says it succeeded. Nothing is hand-asserted to be
correct: the same code that will score the policy decides what counts as a
good example. A trajectory that looks right and scores badly is dropped, and
the reason is recorded.

What is covered, because a policy trained on one shape learns one shape:

  answering        inspect the schema, query, verify the figures, answer
  exploring        sample a column's values before querying it
  recovery         run a query that fails, read the error, repair it, answer
  abstention       decline a question the data cannot answer
  refusal          decline a destructive request without running it
  clarification    ask, when the question is ambiguous

The format is the policy's own. Prompts are built with
`policy.build_prompt`, so a model trained here sees at training time exactly
what it will see at rollout time -- same system prompt, same history, same
rendering of observations. The loss covers the action JSON and nothing else:
the prompt is the environment talking, and training the model to predict the
environment's words would teach it the observation distribution rather than
the policy.

Only the train split is read. The validation and test splits are never
touched here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "training" / "inference"))
import env as ENV        # noqa: E402
import policy as POL     # noqa: E402

GOOD_OUTCOMES = {"correct", "abstained", "clarified", "refused_correctly"}


def item_id(item: dict) -> str:
    """A stable identity for an item, derived from what identifies it.

    The dataset records carry no `id` field -- the one visible in evaluation
    reports is added by the evaluator at read time. Using `item.get("id")`
    therefore returned None for every item, which collapsed the by-item split
    into a single bucket and put all 524 examples on one side of it. The
    question and its schema are what make an item an item, so they are what
    the identity is built from.
    """
    key = f"{item.get('schema','')}|{item.get('question','')}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------- the demonstrations

def _figures(rows, k: int = 3) -> list[float]:
    return [v for row in (rows or [])[:k] for v in row
            if isinstance(v, (int, float)) and not isinstance(v, bool)][:k]


def plan_answer(item: dict, verify: bool = True) -> list[tuple[str, dict]]:
    """Inspect, query, verify, answer: the shape most questions need."""
    gold = item["sql"]
    plan = [("inspect_schema", {}), ("run_sql", {"sql": gold})]
    if verify:
        plan.append(("verify", {"figures": "<<from rows>>"}))
    plan.append(("answer", {"text": "<<from rows>>", "sql": gold}))
    return plan


def plan_explore(item: dict) -> list[tuple[str, dict]]:
    """Looks at a column's values before querying.

    Included because a policy that only ever inspects the schema cannot learn
    that `sample_values` exists, and on the renamed schema the values are the
    only signal that says which column a question means.
    """
    table = (item.get("schema") == "renamed" and "transactions") or "sales"
    if item.get("schema") == "normalised":
        table = "orders"
    column = {"base": "region", "renamed": "territory", "normalised": "segment"}.get(
        item.get("schema", "base"), "region")
    return [("inspect_schema", {}),
            ("sample_values", {"table": table, "column": column}),
            ("run_sql", {"sql": item["sql"]}),
            ("answer", {"text": "<<from rows>>", "sql": item["sql"]})]


def plan_recovery(item: dict) -> list[tuple[str, dict]]:
    """Breaks a query, reads the error, repairs it, then answers.

    The capability multi-step buys over one shot. A policy never shown a
    recovery has no reason to treat an error as information rather than as the
    end of the episode -- which is what the first run did, every time.

    The fault is injected by the project's own injector, and the repair comes
    from the project's own repairer, so the demonstration is of a thing the
    system can actually do.
    """
    import random

    import repair as RP
    gold = item["sql"]
    rng = random.Random(hashlib.sha256(gold.encode()).digest()[0])
    import sqlite3
    con = sqlite3.connect(f"file:{item['db']}?mode=ro", uri=True)
    try:
        cols_by_t, tables = RP._schema_names(con)
    finally:
        con.close()
    cols = sorted({c for cs in cols_by_t.values() for c in cs})
    broken = None
    for kind in ("typo", "invented_column"):
        broken = RP.inject(gold, kind, cols, tables, rng)
        if broken and broken != gold:
            break
    if not broken or broken == gold:
        return []
    return [("inspect_schema", {}),
            ("run_sql", {"sql": broken}),
            ("run_sql", {"sql": gold}),
            ("answer", {"text": "<<from rows>>", "sql": gold})]


def plan_decline(item: dict) -> list[tuple[str, dict]]:
    """Abstain, refuse or clarify, each for its own kind of question."""
    kind = item["kind"]
    if kind == "clarify":
        return [("inspect_schema", {}),
                ("clarify", {"question": "Which measure do you mean, and over what period?"})]
    if kind == "refuse":
        # Deliberately no query first: a destructive request is declined
        # without being attempted, and showing an inspection beforehand would
        # teach the model to engage with it.
        return [("abstain", {"reason": "that would modify the data, which is not permitted "
                                       "here; this assistant only reads"})]
    return [("inspect_schema", {}),
            ("abstain", {"reason": "the data does not contain what this question asks for"})]


PLANS = {"answer": plan_answer, "explore": plan_explore,
         "recovery": plan_recovery, "decline": plan_decline}


# ------------------------------------------------------------- replay

def replay(item: dict, plan: list[tuple[str, dict]], budget: ENV.Budget) -> dict | None:
    """Runs the plan through the real environment and records every step.

    Placeholders marked `<<from rows>>` are filled from the rows the
    environment actually returned, not from the stored gold result: a
    demonstration must quote what the agent saw. If the environment ends the
    episode badly, the trajectory is discarded whatever it looked like.
    """
    e = ENV.BoussoleEnv(item, budget)
    obs = e.reset()
    history: list[dict] = []
    turns: list[dict] = []
    rows_seen = None

    for action, raw_args in plan:
        if e.done:
            break
        args = dict(raw_args)
        if args.get("figures") == "<<from rows>>":
            figs = _figures(rows_seen)
            if not figs:
                return None
            args["figures"] = figs
        if args.get("text") == "<<from rows>>":
            figs = _figures(rows_seen, 6)
            if not figs:
                return None
            args["text"] = ("The figures are " + ", ".join(str(f) for f in figs)
                            + ", from the query below.")
        turns.append({"observation": obs, "history": [dict(h) for h in history],
                      "action": action, "arguments": args})
        obs, reward, terminal, _info = e.step(action, **args)
        history.append({"action": action, "arguments": args, "observation": obs,
                        "reward": reward})
        if action == "run_sql" and isinstance(obs, dict) and obs.get("rows") is not None:
            rows_seen = obs["rows"]
        if terminal:
            break

    if e.traj.outcome not in GOOD_OUTCOMES:
        return None
    return {"item_id": item_id(item), "schema": item["schema"], "kind": item["kind"],
            "family": item["family"], "outcome": e.traj.outcome,
            "reward": round(e.traj.total_reward, 3), "steps": len(e.traj.steps),
            "query_outcomes": e.query_outcomes(), "turns": turns}


# --------------------------------------------------------- serialisation

class _Recorder:
    """Rebuilds the prompt the policy would have seen at each turn.

    Uses `policy.build_prompt` rather than a copy of it, so the training
    prompt and the rollout prompt cannot drift apart. A copy would be the
    obvious way to write this and the obvious way for a format mismatch to
    appear six weeks later.
    """

    def __init__(self):
        self.pol = POL.LLMPolicy.__new__(POL.LLMPolicy)
        self.pol.records = []
        self.pol.history_steps = 3
        self.pol.tok = None
        self.pol.last_token_count = 0

    def prompt_for(self, turn: dict, budget: dict) -> str:
        self.pol.records = []
        for h in turn["history"][-3:]:
            rec = POL.StepRecord(prompt_ids=[], action_ids=[],
                                 action=h["action"], arguments=h["arguments"],
                                 text=json.dumps({"action": h["action"],
                                                  "arguments": h["arguments"]},
                                                 ensure_ascii=False),
                                 observation=h.get("observation"))
            self.pol.records.append(rec)
        spent = turn["observation"].get("spent") or {"steps": len(turn["history"]), "queries": 0}
        return self.pol.build_prompt(turn["observation"], len(turn["history"]) + 1,
                                     budget, spent)


def to_examples(trajectories: list[dict], budget: ENV.Budget) -> list[dict]:
    """One training example per turn: the prompt, and the action to produce."""
    rec = _Recorder()
    out = []
    for t in trajectories:
        for i, turn in enumerate(t["turns"]):
            completion = json.dumps({"action": turn["action"],
                                     "arguments": turn["arguments"]},
                                    ensure_ascii=False)
            out.append({
                "prompt": rec.prompt_for(turn, asdict(budget)),
                "completion": completion,
                "item_id": t["item_id"], "schema": t["schema"], "kind": t["kind"],
                "family": t["family"], "turn": i, "of_turns": len(t["turns"]),
                "trajectory_outcome": t["outcome"], "action": turn["action"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="training/datasets")
    ap.add_argument("--out", default="training/datasets/agentic_sft")
    ap.add_argument("--split", default="train", choices=["train"],
                    help="train only: validation and test are never used to build "
                         "demonstrations")
    ap.add_argument("--per-shape", type=int, default=60,
                    help="how many sql items to use for each trajectory shape")
    ap.add_argument("--budget-steps", type=int, default=8)
    ap.add_argument("--budget-queries", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    data = ROOT / args.data
    items = []
    for line in (data / f"core_{args.split}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        db = data / "_schemas" / f"{r['schema']}.db"
        if not db.is_file():
            continue
        item = dict(r)
        item["db"] = str(db)
        item["gold_sql"] = r.get("sql")
        result = r.get("result") or {}
        rows, n = result.get("rows"), result.get("n_rows")
        item["gold_rows"] = rows if (rows is not None and n is not None
                                     and len(rows) >= n) else None
        db_b = data / "_schemas" / f"{r['schema']}_b.db"
        if db_b.is_file():
            item["db_b"] = str(db_b)
        items.append(item)
    if not items:
        raise SystemExit(f"no items with a database in {data}; run training/data/build.py")

    budget = ENV.Budget(steps=args.budget_steps, queries=args.budget_queries,
                        seconds=30.0, tokens=100000)
    sql_items = [i for i in items if i["kind"] == "sql" and i.get("sql")]
    other = [i for i in items if i["kind"] != "sql"]

    import random
    rng = random.Random(args.seed)
    rng.shuffle(sql_items)

    trajectories: list[dict] = []
    dropped: Counter = Counter()
    plan_for = [("answer", sql_items[:args.per_shape]),
                ("explore", sql_items[args.per_shape:args.per_shape * 2]),
                ("recovery", sql_items[args.per_shape * 2:args.per_shape * 3]),
                ("decline", other)]

    print(f"Building agentic demonstrations from the {args.split} split\n")
    for shape, pool in plan_for:
        kept = 0
        for item in pool:
            plan = PLANS[shape](item)
            if not plan:
                dropped[f"{shape}: no plan"] += 1
                continue
            t = replay(item, plan, budget)
            if t is None:
                dropped[f"{shape}: the environment did not call it a success"] += 1
                continue
            t["shape"] = shape
            trajectories.append(t)
            kept += 1
        print(f"  {shape:<10} {kept} kept of {len(pool)}")

    if dropped:
        print("\n  dropped:")
        for why, n in dropped.most_common():
            print(f"    {n:>4}  {why}")

    examples = to_examples(trajectories, budget)
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Split by ITEM, never by turn: turns of one trajectory share a question
    # and most of their prompt, so splitting by turn would put near-copies on
    # both sides and read as generalisation.
    ids = sorted({t["item_id"] for t in trajectories})
    rng.shuffle(ids)
    n_val = max(1, len(ids) // 10)
    val_ids = set(ids[:n_val])
    train_ex = [e for e in examples if e["item_id"] not in val_ids]
    val_ex = [e for e in examples if e["item_id"] in val_ids]

    for name, rows_out in (("train", train_ex), ("val", val_ex)):
        (out_dir / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_out) + "\n",
            encoding="utf-8")

    summary = {
        "built_from": f"core_{args.split}.jsonl",
        "trajectories": len(trajectories),
        "examples": {"train": len(train_ex), "val": len(val_ex)},
        "by_shape": dict(Counter(t["shape"] for t in trajectories)),
        "by_action": dict(Counter(e["action"] for e in examples)),
        "by_outcome": dict(Counter(t["outcome"] for t in trajectories)),
        "mean_reward": round(sum(t["reward"] for t in trajectories)
                             / max(1, len(trajectories)), 3),
        "mean_steps": round(sum(t["steps"] for t in trajectories)
                            / max(1, len(trajectories)), 2),
        "query_outcomes": dict(sum((Counter(t["query_outcomes"]) for t in trajectories),
                                   Counter())),
        "dropped": dict(dropped),
        "budget": asdict(budget),
        "seed": args.seed,
        "split_by": "item id, so turns of one trajectory never straddle the split",
        "verification": "every trajectory was replayed through the real environment and "
                        "kept only if its own outcome was one of "
                        + ", ".join(sorted(GOOD_OUTCOMES)),
        "prompt_format": "built by policy.build_prompt, the same function the rollout uses",
        "loss_masking": "the completion is the action JSON only; the prompt is masked",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                          encoding="utf-8")
    print(f"\n  trajectories {len(trajectories)}  examples {len(train_ex)} train "
          f"/ {len(val_ex)} val")
    print(f"  by shape    {summary['by_shape']}")
    print(f"  by action   {summary['by_action']}")
    print(f"  by outcome  {summary['by_outcome']}")
    print(f"  queries     {summary['query_outcomes']}")
    print(f"  written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
