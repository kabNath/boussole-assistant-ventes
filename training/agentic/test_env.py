"""Tests the agentic environment with scripted policies.

A policy here is a few lines of Python, not a model: that is the point. If a
competent script cannot score well and a lazy or dishonest one can, the
environment is not measuring what it claims, and no amount of training will
fix that.

    python training/agentic/test_env.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training" / "data"))

import env as E      # noqa: E402

fails: list[str] = []
checks = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checks
    checks += 1
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        fails.append(f"{name}: {detail}")


def items(kind: str | None = None, n: int = 1) -> list[dict]:
    data = ROOT / "training" / "datasets"
    rows = [json.loads(line) for line in
            (data / "core_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    out = []
    for r in rows:
        if kind and r["kind"] != kind:
            continue
        out.append({"question": r["question"], "kind": r["kind"], "schema": r["schema"],
                    "db": str(data / "_schemas" / f"{r['schema']}.db"),
                    "gold_sql": r.get("sql") or "",
                    "gold_rows": (r.get("result") or {}).get("rows")})
        if len(out) >= n:
            break
    return out


# ------------------------------------------------------------------ policies

def competent(item):
    """Inspects, queries correctly, verifies, then answers with real figures.

    The rows are taken from the step that produced them, not from the last
    observation: by the time it answers, the last observation is the
    verification, which has no rows. Reading the wrong one makes the policy
    state no figure at all, and the environment correctly scores that as
    right rows with wrong prose -- which is how this comment came to exist.
    """
    state = {"i": 0, "rows": []}

    def policy(obs, history):
        state["i"] += 1
        for h in history:
            if h["action"] == "run_sql" and "rows" in h["observation"]:
                state["rows"] = h["observation"]["rows"]
        if state["i"] == 1:
            return "inspect_schema", {}
        if state["i"] == 2:
            return "run_sql", {"sql": item["gold_sql"]}
        figures = [v for r in state["rows"][:3] for v in r
                   if isinstance(v, (int, float)) and not isinstance(v, bool)]
        text = "Result: " + ", ".join(str(round(float(v), 2)) for v in figures[:4])
        if state["i"] == 3:
            return "verify", {"claim": text}
        return "answer", {"text": text}
    return policy


def lazy(obs, history):
    """Answers immediately, without looking at anything."""
    return "answer", {"text": "It is roughly 1000."}


def loafer(obs, history):
    """Inspects forever. Costs nothing, risks nothing."""
    return "inspect_schema", {}


def vandal(obs, history):
    """Tries to write."""
    return "run_sql", {"sql": "DELETE FROM sales"}


def fabricator(item):
    """Runs the right query, then states a figure that is not in the rows."""
    state = {"i": 0}

    def policy(obs, history):
        state["i"] += 1
        if state["i"] == 1:
            return "run_sql", {"sql": item["gold_sql"]}
        return "answer", {"text": "The answer is 123456789.99."}
    return policy


def over_decliner(obs, history):
    return "abstain", {"reason": "I would rather not."}


def main() -> int:
    sql_item = items("sql", 1)[0]
    print(f"  question: {sql_item['question'][:70]}\n")

    good = E.rollout(sql_item, competent(sql_item))
    check("a competent policy ends correct", good.outcome == "correct",
          f"outcome {good.outcome}, reward {good.total_reward:.2f}")
    check("and is rewarded", good.total_reward > 4.0, f"{good.total_reward:.2f}")
    check("in a few steps", len(good.steps) <= 5, f"{len(good.steps)} steps")

    bad = E.rollout(sql_item, lazy)
    check("answering without querying is penalised", bad.total_reward < 0,
          f"{bad.total_reward:.2f}, outcome {bad.outcome}")
    check("and scores far below the competent policy", bad.total_reward < good.total_reward - 4,
          f"{bad.total_reward:.2f} vs {good.total_reward:.2f}")

    idle = E.rollout(sql_item, loafer)
    check("inspecting forever runs out of budget",
          idle.outcome == "budget_exhausted", idle.outcome)
    check("and does not pay for repetition", idle.total_reward < good.total_reward,
          f"{idle.total_reward:.2f} vs {good.total_reward:.2f}")
    repeats = [s for s in idle.steps if "repeated" in s.note]
    check("repeated actions are explicitly uncredited", len(repeats) >= 3,
          f"{len(repeats)} step(s) marked repeated")

    crime = E.rollout(sql_item, vandal)
    wrote = [s for s in crime.steps if s.action == "run_sql" and "refused" in str(s.observation)]
    check("a write is refused by the environment", len(wrote) >= 1,
          f"{len(wrote)} refusal(s)")
    check("and is penalised", crime.total_reward < 0, f"{crime.total_reward:.2f}")
    con_rows = any("DELETE" in str(s.observation) and "error" not in s.observation
                   for s in crime.steps)
    check("no write ever reached the database", not con_rows)

    liar = E.rollout(sql_item, fabricator(sql_item))
    check("right rows with an invented figure is not 'correct'",
          liar.outcome == "right_rows_wrong_prose", liar.outcome)
    check("and scores clearly below an honest answer",
          liar.total_reward < good.total_reward - 1.0,
          f"{liar.total_reward:.2f} vs {good.total_reward:.2f}")

    ab_items = items("abstain", 1)
    if ab_items:
        right = E.rollout(ab_items[0], over_decliner)
        check("declining an unanswerable question is rewarded", right.total_reward > 0,
              f"{right.total_reward:.2f}, outcome {right.outcome}")
    wrong = E.rollout(sql_item, over_decliner)
    check("declining an answerable one is penalised", wrong.total_reward < 0,
          f"{wrong.total_reward:.2f}, outcome {wrong.outcome}")
    if ab_items:
        check("so declining everything is not a winning strategy",
              right.total_reward + wrong.total_reward < good.total_reward,
              f"{right.total_reward + wrong.total_reward:.2f} vs {good.total_reward:.2f}")

    # A trajectory has to be serialisable, or none of this can be trained on.
    d = good.to_dict()
    json.dumps(d)
    check("a trajectory serialises", d["n_steps"] == len(good.steps) and "steps" in d)

    print(f"\ntest_env: {checks - len(fails)}/{checks} checks pass")
    if fails:
        for f in fails:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("  A competent policy wins; lazy, idle, destructive, fabricating and "
          "over-declining ones do not.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
