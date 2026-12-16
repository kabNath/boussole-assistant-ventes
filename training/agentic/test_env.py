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

    # ---------------------------------------------------------------
    # The defect behind the first real agentic run: 40 of 40 episodes ended in
    # budget_exhausted with no answer, because the question appeared only in
    # the observation from reset(). From the second step the policy was
    # continuing a task whose statement had vanished.
    print("\nThe task stays legible for the whole trajectory")
    e = E.BoussoleEnv(sql_item, E.Budget(steps=6, queries=3, seconds=20.0, tokens=4000))
    first = e.reset()
    check("reset states the question", first.get("question") == sql_item["question"])
    obs, _r, _t, _i = e.step("inspect_schema")
    check("and so does the observation after a step",
          obs.get("question") == sql_item["question"], str(sorted(obs))[:120])
    obs2, _r, _t, _i = e.step("run_sql", sql="SELECT 1 AS a")
    check("and after another one", obs2.get("question") == sql_item["question"])
    check("the remaining budget travels with it",
          obs2.get("remaining", {}).get("steps") is not None
          and obs2["remaining"]["steps"] < first["budget"]["steps"],
          str(obs2.get("remaining")))
    check("and what has been spent",
          obs2.get("spent", {}).get("queries") == 1, str(obs2.get("spent")))

    print("\nQuery outcomes are four kinds, not a flag")
    e = E.BoussoleEnv(sql_item, E.Budget(steps=10, queries=6, seconds=20.0, tokens=4000))
    e.reset()
    e.step("run_sql", sql="SELECT region, SUM(sales) FROM sales GROUP BY region")
    e.step("run_sql", sql="DELETE FROM sales")
    e.step("run_sql", sql="SELECT nope FROM sales")
    e.step("run_sql", sql="SELECT 1 WHERE 0")
    out = e.query_outcomes()
    check("every attempt is counted", out["attempted"] == 4, str(out))
    check("a permission refusal is its own outcome", out["refused"] == 1, str(out))
    check("a malformed query is its own outcome", out["rejected"] == 1, str(out))
    check("an empty result is not a failure", out["ran_empty"] == 1, str(out))
    check("rows returned is its own outcome", out["ran_with_rows"] == 1, str(out))
    check("the four partition the attempts",
          out["refused"] + out["rejected"] + out["succeeded"] == out["attempted"], str(out))

    print("\nEvery budget is actually enforced")
    e = E.BoussoleEnv(sql_item, E.Budget(steps=3, queries=9, seconds=99.0, tokens=99999))
    e.reset()
    for _ in range(6):
        if e.done:
            break
        e.step("inspect_schema")
    check("the step budget ends the episode",
          e.done and e.traj.outcome == "budget_exhausted", f"{e.done} {e.traj.outcome}")
    check("and not one step beyond it", e.spent["steps"] <= 4, str(e.spent))

    e = E.BoussoleEnv(sql_item, E.Budget(steps=20, queries=2, seconds=99.0, tokens=99999))
    e.reset()
    for _ in range(6):
        if e.done:
            break
        e.step("run_sql", sql=f"SELECT {e.spent['queries']} AS a")
    check("the query budget ends the episode", e.done, str(e.spent))
    check("and no query ran past it", e.spent["queries"] <= 3, str(e.spent))

    # Charged through the public path a policy actually uses, not by writing
    # the counter directly: the counter being writable proved nothing about
    # whether anything ever writes it.
    e = E.BoussoleEnv(sql_item, E.Budget(steps=20, queries=20, seconds=99.0, tokens=50))
    e.reset()
    e.charge_tokens(60)
    e.step("inspect_schema")
    check("the token budget ends the episode once tokens are charged",
          e.done, str(e.spent))

    class _Chatty:
        last_token_count = 40

        def __call__(self, obs, history):
            return ("inspect_schema", {}) if len(history) < 5 else ("abstain", {"reason": "x"})

    traj = E.rollout(sql_item, _Chatty(),
                     E.Budget(steps=20, queries=20, seconds=99.0, tokens=100))
    check("a generating policy is charged for its tokens and runs out",
          traj.outcome == "budget_exhausted", f"{traj.outcome}, {len(traj.steps)} steps")

    e = E.BoussoleEnv(sql_item, E.Budget(steps=20, queries=20, seconds=0.0, tokens=99999))
    e.reset()
    e.step("inspect_schema")
    check("the time budget ends the episode", e.done, f"{e.done} {e.traj.outcome}")

    print("\nAdvertised tools match what is implemented")
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    import policy as _POL
    advertised = {line.strip().split()[0] for line in _POL.SYSTEM.splitlines()
                  if line.startswith("  ") and line.strip().split()
                  and line.strip().split()[0] in E.ACTIONS}
    check("every advertised action exists in the environment",
          advertised <= set(E.ACTIONS), str(advertised - set(E.ACTIONS)))
    check("every environment action has a handler",
          all(hasattr(E.BoussoleEnv, f"_a_{a}") for a in E.ACTIONS),
          str([a for a in E.ACTIONS if not hasattr(E.BoussoleEnv, f"_a_{a}")]))
    # The mismatch the GPU patch had to bridge: the prompt advertises
    # verify {"figures": [...]} while the handler signature takes `claim`.
    e = E.BoussoleEnv(sql_item, E.Budget(steps=6, queries=3, seconds=20.0, tokens=4000))
    e.reset()
    e.step("run_sql", sql="SELECT region, ROUND(SUM(sales),2) FROM sales GROUP BY region")
    obs, reward, _t, _i = e.step("verify", figures=[175.25])
    check("verify accepts the argument the prompt advertises",
          "error" not in obs or "figures" not in str(obs.get("error", "")),
          str(obs))

    print("\nGenerated arguments are validated")
    e = E.BoussoleEnv(sql_item, E.Budget(steps=8, queries=4, seconds=20.0, tokens=4000))
    e.reset()
    obs, reward, _t, _i = e.step("run_sql")
    check("a missing required argument is an error, not a crash",
          "error" in obs and reward < 0, str(obs))
    obs, reward, _t, _i = e.step("run_sql", sql="")
    check("an empty required argument is rejected", "error" in obs, str(obs))
    obs, reward, _t, _i = e.step("sample_values", table="sales")
    check("a partly-specified action is rejected", "error" in obs, str(obs))
    obs, reward, _t, _i = e.step("verify", figures="not a list")
    check("a wrongly-typed argument is rejected", "error" in obs, str(obs))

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
