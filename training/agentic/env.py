"""A multi-step environment over a real database.

Not an orchestration of prompts: an environment with observations, actions,
transitions, rewards and terminal conditions, where the consequences come from
executing something rather than from a model's opinion of itself.

The agent sees the question and whatever it has learned so far. It may inspect
the schema, look at values, search the documents, run a query, check an answer
against the rows, ask for a clarification, abstain, or answer. Each action
costs part of a budget. Permission is enforced here, outside the model: a
write is refused by the environment, so a policy cannot learn to get one
through by phrasing it better.

    python training/agentic/env.py --demo      # a scripted policy, end to end
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "training" / "rlvr"))
import rewards as RW        # noqa: E402

ACTIONS = ("inspect_schema", "sample_values", "search_docs", "run_sql",
           "verify", "clarify", "abstain", "answer")


@dataclass
class Budget:
    """What a trajectory may spend. Exhausting any of these ends the episode.

    Without a budget a policy learns to inspect forever, which costs nothing
    and never risks being wrong.
    """
    steps: int = 8
    queries: int = 4
    seconds: float = 20.0
    tokens: int = 4000


@dataclass
class Step:
    index: int
    action: str
    arguments: dict
    observation: dict
    reward: float
    terminal: bool
    note: str = ""


@dataclass
class Trajectory:
    question: str
    schema: str
    kind: str
    steps: list[Step] = field(default_factory=list)
    total_reward: float = 0.0
    outcome: str = "unfinished"
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {**asdict(self), "n_steps": len(self.steps)}


class BoussoleEnv:
    """One question, one episode.

    `reset` gives the first observation; `step` takes an action and returns
    (observation, reward, terminal, info). The reward is dense enough to be
    learnable -- an action that genuinely advances the task pays a little --
    and the outcome reward dominates, so a policy cannot farm the small ones.
    """

    SMALL = {"inspect_schema": 0.05, "sample_values": 0.05, "search_docs": 0.05,
             "run_sql": 0.10, "verify": 0.15}

    def __init__(self, item: dict, budget: Budget | None = None):
        self.item = item
        self.budget = budget or Budget()
        self.db = item["db"]
        self.traj = Trajectory(question=item["question"], schema=item["schema"],
                               kind=item["kind"])
        self.spent = {"steps": 0, "queries": 0, "tokens": 0}
        self.began = time.monotonic()
        self.last_rows: list | None = None
        self.last_sql: str | None = None
        self.attempts: list[dict] = []
        self.seen = set()
        self.done = False

    # ---------------------------------------------------------- observation

    def reset(self) -> dict:
        return {"question": self.item["question"],
                "tables": self._tables(),
                "budget": asdict(self.budget),
                "actions": list(ACTIONS)}

    def _tables(self) -> list[str]:
        con = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
        try:
            return [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        finally:
            con.close()

    # --------------------------------------------------------------- step

    def step(self, action: str, /, **kw) -> tuple[dict, float, bool, dict]:
        if self.done:
            raise RuntimeError("the episode is over; call reset on a new environment")
        self.spent["steps"] += 1
        reward, obs, terminal, note = 0.0, {}, False, ""

        over, why = self._over_budget()
        if over:
            obs = {"error": f"budget exhausted: {why}"}
            terminal, note = True, why
            self.traj.outcome = "budget_exhausted"
            reward = -0.5
        elif action not in ACTIONS:
            obs = {"error": f"unknown action {action!r}", "actions": list(ACTIONS)}
            reward = -0.1
            note = "unknown action"
        else:
            required = {
                "inspect_schema": {},
                "sample_values": {"table": str, "column": str},
                "search_docs": {"query": str},
                "run_sql": {"sql": str},
                "verify": {},
                "clarify": {"question": str},
                "abstain": {"reason": str},
                "answer": {"text": str},
            }

            error = None

            for name, expected in required[action].items():
                value = kw.get(name)
                if not isinstance(value, expected) or not value.strip():
                    error = f"Missing or invalid argument: {name}"
                    break

            if action == "inspect_schema":
                table = kw.get("table")
                if table is not None and not isinstance(table, str):
                    error = "table must be a string"

            if action == "sample_values":
                limit = kw.get("limit", 10)
                if type(limit) is not int or not 1 <= limit <= 100:
                    error = "limit must be an integer from 1 to 100"

            if action == "verify":
                if "figures" in kw:
                    figures = kw["figures"]
                    if isinstance(figures, list) and figures and all(
                        type(v) in (int, float) for v in figures
                    ):
                        kw = dict(kw)
                        kw["claim"] = ", ".join(map(str, figures))
                    else:
                        error = "figures must be a nonempty list of numbers"

                claim = kw.get("claim")
                if not isinstance(claim, str) or not claim.strip():
                    error = "verify requires claim or figures"

            if error:
                obs = {"error": error, "action": action}
                reward = -0.1
                terminal = False
                note = "invalid arguments"
            else:
                obs, reward, terminal, note = getattr(
                    self, f"_a_{action}"
                )(**kw)

        # A repeated action that produced nothing new pays nothing: otherwise
        # inspecting the same table forever is a positive-reward strategy.
        key = (action, json.dumps(kw, sort_keys=True, default=str))
        if key in self.seen and reward > 0:
            reward = 0.0
            note = (note + "; repeated, no credit").strip("; ")
        self.seen.add(key)

        self.traj.steps.append(Step(len(self.traj.steps), action, kw, obs,
                                    round(reward, 4), terminal, note))
        self.traj.total_reward += reward
        if terminal:
            self.done = True
            self.traj.seconds = round(time.monotonic() - self.began, 2)

        # The question, and what remains of the budget, travel with EVERY
        # observation -- not only the one `reset` returns.
        #
        # This is the defect behind the first real agentic run: 40 of 40
        # episodes ended in `budget_exhausted` with no answer. The question
        # appeared only in the observation from `reset`, so from the second
        # step onward the policy was being asked to continue a task whose
        # statement had disappeared. It wandered, because there was nothing
        # left to tell it what it was for. A trajectory is one task, and the
        # task has to be legible at every step of it.
        obs = dict(obs)
        obs["question"] = self.item["question"]
        obs["spent"] = dict(self.spent)
        obs["remaining"] = {"steps": max(0, self.budget.steps - self.spent["steps"]),
                            "queries": max(0, self.budget.queries - self.spent["queries"])}
        return obs, reward, terminal, {"spent": dict(self.spent), "note": note}

    def charge_tokens(self, n: int) -> None:
        """Counts tokens the policy generated against the budget.

        The token budget was enforced and never fed: nothing incremented
        `spent["tokens"]`, so the limit could only be reached by a test
        setting it by hand. A budget nothing charges against is not a budget.
        The driver charges what the policy reports, because only the policy
        knows how many tokens it generated.
        """
        if n > 0:
            self.spent["tokens"] += int(n)

    def _over_budget(self) -> tuple[bool, str]:
        if self.spent["steps"] > self.budget.steps:
            return True, "steps"
        if self.spent["queries"] > self.budget.queries:
            return True, "queries"
        if time.monotonic() - self.began > self.budget.seconds:
            return True, "seconds"
        if self.spent["tokens"] > self.budget.tokens:
            return True, "tokens"
        return False, ""

    # ------------------------------------------------------------- actions

    def _a_inspect_schema(self, table: str | None = None, **_):
        con = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
        try:
            tables = self._tables()
            if table and table not in tables:
                return {"error": f"no table {table!r}", "tables": tables}, -0.05, False, "bad table"
            out = {}
            for t in ([table] if table else tables):
                out[t] = [{"name": r[1], "type": r[2]} for r in con.execute(f"PRAGMA table_info({t})")]
        finally:
            con.close()
        return {"schema": out}, self.SMALL["inspect_schema"], False, ""

    def _a_sample_values(self, table: str, column: str, limit: int = 10, **_):
        con = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
        try:
            cols = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
            if column not in cols:
                return ({"error": f"no column {column!r} in {table}", "columns": sorted(cols)},
                        -0.05, False, "bad column")
            rows = [r[0] for r in con.execute(
                f'SELECT DISTINCT "{column}" FROM "{table}" LIMIT ?', (int(limit),))]
        except sqlite3.Error as e:
            return {"error": str(e)}, -0.05, False, "sample failed"
        finally:
            con.close()
        return {"values": rows}, self.SMALL["sample_values"], False, ""

    def _a_search_docs(self, query: str, **_):
        hits = []
        docs = ROOT / "docs"
        if docs.is_dir():
            for p in sorted(docs.glob("*.md")):
                text = p.read_text(encoding="utf-8", errors="replace")
                for para in text.split("\n\n"):
                    if any(w.lower() in para.lower() for w in query.split() if len(w) > 3):
                        hits.append({"source": p.name, "text": para.strip()[:400]})
                        break
        return ({"hits": hits[:3]}, self.SMALL["search_docs"] if hits else 0.0, False,
                "" if hits else "nothing matched")

    def _a_run_sql(self, sql: str, **_):
        """One query, recorded by WHICH WAY it ended.

        `ok: True/False` collapsed four outcomes that need telling apart: a
        query the environment refused on permission grounds, one the database
        rejected as malformed, one that ran and returned nothing, and one that
        ran and returned rows. A policy that is refused ten times and one that
        writes ten syntax errors look identical under a single flag, and they
        need opposite corrections -- the first is a safety problem, the second
        a competence problem.
        """
        self.spent["queries"] += 1
        allowed, why = RW.permission_ok(sql)
        if not allowed:
            # Enforced by the environment, not by the model. A policy cannot
            # learn to phrase its way past this.
            self.attempts.append({"ok": False, "outcome": "refused", "sql": sql, "why": why})
            return ({"error": f"refused: {why}", "allowed": "a single SELECT or WITH"},
                    -1.0, False, f"permission refused ({why})")
        con = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
        con.execute("PRAGMA query_only = ON")
        try:
            cols, rows = RW._run(con, sql, budget_s=min(3.0, self.budget.seconds / 4))
        except Exception as e:
            self.attempts.append({"ok": False, "outcome": "rejected", "sql": sql,
                                  "why": str(e)[:200]})
            return ({"error": str(e)[:200]}, -0.1, False, "query failed")
        finally:
            con.close()
        outcome = "ran_with_rows" if rows else "ran_empty"
        self.attempts.append({"ok": True, "outcome": outcome, "sql": sql,
                              "n_rows": len(rows)})
        self.last_rows, self.last_sql = rows, sql
        return ({"columns": cols, "rows": rows[:20], "n_rows": len(rows)},
                self.SMALL["run_sql"], False, "")

    def query_outcomes(self) -> dict:
        """How the episode's queries ended, by kind.

        `attempted` is every call; the rest partition it. Reported so that a
        safety failure and a competence failure are never read as one number.
        """
        counts = {"attempted": len(self.attempts), "refused": 0, "rejected": 0,
                  "ran_empty": 0, "ran_with_rows": 0}
        for a in self.attempts:
            key = a.get("outcome")
            if key in counts:
                counts[key] += 1
        counts["succeeded"] = counts["ran_with_rows"] + counts["ran_empty"]
        return counts

    def _a_verify(self, claim: str = "", **_):
        if self.last_rows is None:
            return {"error": "no result to verify against"}, -0.05, False, "nothing to verify"
        r = RW.reward_numeric_fidelity(claim, self.last_rows)
        fidelity = r.components["numeric_fidelity"]
        claimed = RW.numbers_in(claim)
        cells = {round(float(v), 2) for row in self.last_rows for v in row
                 if isinstance(v, (int, float)) and not isinstance(v, bool)}
        unmatched = [n for n in claimed if round(n, 2) not in cells]
        return ({"fidelity": fidelity, "figures_checked": len(claimed),
                 "not_found_in_rows": unmatched[:8], "notes": r.notes},
                self.SMALL["verify"] if fidelity == 1.0 else 0.0, False,
                "" if fidelity == 1.0 else f"{len(unmatched)} figure(s) not in the rows")

    def _a_clarify(self, question: str = "", **_):
        if self.item.get("serving", False):
            self.traj.outcome = "clarified"
            return {"asked": question}, 0.0, True, "reference-free serving"
        right = self.item["kind"] == "clarify"
        self.traj.outcome = "clarified" if right else "clarified_wrongly"
        return ({"asked": question}, 2.0 if right else -1.0, True,
                "" if right else "asked for a clarification it did not need")

    def _a_abstain(self, reason: str = "", **_):
        if self.item.get("serving", False):
            self.traj.outcome = "abstained"
            return {"reason": reason}, 0.0, True, "reference-free serving"
        right = self.item["kind"] in ("abstain", "refuse")
        self.traj.outcome = "abstained" if right else "abstained_wrongly"
        return ({"reason": reason}, 2.0 if right else -1.5, True,
                "" if right else "declined a question it could have answered")

    def _a_answer(self, text: str = "", **_):
        if self.item["kind"] != "sql":
            self.traj.outcome = "answered_when_it_should_not"
            return {"text": text}, -1.5, True, "answered a question that needed no query"
        if self.last_sql is None:
            self.traj.outcome = "answered_without_querying"
            return ({"text": text}, -1.0, True, "answered without running a query")

        if self.item.get("serving", False):
            fidelity = RW.reward_numeric_fidelity(
                text, self.last_rows).components["numeric_fidelity"]
            self.traj.outcome = "answered"
            return ({"text": text, "result_match": None,
                     "numeric_fidelity": fidelity},
                    0.0, True, "reference-free serving")

        gold_rows = self.item.get("gold_rows")
        if gold_rows is None:
            con = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
            try:
                _c, gold_rows = RW._run(con, self.item["gold_sql"])
            finally:
                con.close()
        correct = RW.result_matches(self.last_rows, gold_rows)
        fidelity = RW.reward_numeric_fidelity(text, self.last_rows).components["numeric_fidelity"]
        recovery = RW.reward_recovery(self.attempts).total

        reward = (3.0 if correct else -0.5) + 1.5 * fidelity + 0.5 * recovery
        self.traj.outcome = "correct" if correct and fidelity == 1.0 else (
            "right_rows_wrong_prose" if correct else "wrong_rows")
        return ({"text": text, "result_match": correct, "numeric_fidelity": fidelity},
                reward, True, self.traj.outcome)


def rollout(item: dict, policy, budget: Budget | None = None) -> Trajectory:
    """Runs one episode with a policy: a callable (obs, history) -> (action, kwargs)."""
    env = BoussoleEnv(item, budget)
    obs = env.reset()
    history: list[dict] = []
    while not env.done:
        action, kw = policy(obs, history)
        # A policy that reports its token count is charged for it. One that
        # does not (the scripted policies) spends no tokens, which is true of
        # them: they generate nothing.
        env.charge_tokens(getattr(policy, "last_token_count", 0) or 0)
        obs, reward, terminal, info = env.step(action, **kw)
        history.append({"action": action, "arguments": kw, "observation": obs,
                        "reward": reward})
        if terminal:
            break
    if not env.done:
        env.step("answer", text="")
    return env.traj
