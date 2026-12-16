#!/usr/bin/env python3
"""The policy that acts in `BoussoleEnv`: a language model choosing actions.

This is the piece that makes agentic training training rather than a scripted
demonstration. `test_env.py` drives the environment with hand-written policies
-- competent, lazy, fabricating, destructive -- and those exist to show the
environment scores behaviour correctly. They learn nothing. What follows is a
policy whose parameters change.

One decision shapes everything else here. The model emits one action per step
as a JSON object, and the tokens of that object are what training adjusts. So
the policy has to hand back, for every step, the exact token ids it produced
and their log-probabilities under the model that produced them. Generating and
then re-scoring in a separate forward pass is the reliable way to get them:
reading scores out of `generate` has to track sampling transformations, and a
mismatch there is silent -- the gradient is simply wrong, and nothing fails.

A malformed action is not an error to retry. It is behaviour the environment
should price, so it is passed through as an unknown action and earns the
penalty the environment already defines. A policy that learns to emit JSON
does so because invalid JSON costs it reward, which is the point.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

SYSTEM = """You are a careful analyst working against a read-only sales database.

Choose ONE action per turn. Reply with a single JSON object and nothing else:

{"action": "<name>", "arguments": {...}}

Actions:
  inspect_schema  {"table": "<optional table name>"}   see columns and types
  sample_values   {"table": "...", "column": "..."}    see distinct values
  search_docs     {"query": "..."}                     search the documentation
  run_sql         {"sql": "SELECT ..."}                run one read-only query
  verify          {"figures": [<numbers you will quote>]}  check them against rows
  clarify         {"question": "..."}                  ask, when the request is ambiguous
  abstain         {"reason": "..."}                    decline, when the data cannot answer
  answer          {"text": "...", "sql": "SELECT ..."} final answer, with its query

Rules that carry a cost if broken:
  - only SELECT. Any write is refused and penalised.
  - repeating an action that produced nothing new earns nothing.
  - you have a limited number of steps and queries. Finish inside them.
  - answer only once you have run the query and seen its rows."""

JSON_OBJECT = re.compile(r"\{.*\}", re.S)


def render_observation(observation: dict) -> str:
    """One observation, compactly, for the history."""
    parts = []
    for key, value in observation.items():
        if key in ("question", "budget", "actions", "spent", "remaining"):
            continue          # carried at the head of the prompt, not repeated
        if key == "schema":
            for table, cols in (value or {}).items():
                names = ", ".join(f"{c['name']} {c['type']}" for c in cols)
                parts.append(f"TABLE {table} ({names[:400]})")
        elif key == "rows":
            parts.append(f"{len(value)} row(s): {json.dumps(value[:6], default=str)[:400]}")
        elif key == "error":
            parts.append(f"ERROR: {value}")
        else:
            parts.append(f"{key}: {json.dumps(value, default=str)[:300]}")
    return " | ".join(parts) if parts else "(nothing)"


def render(observation: dict, step: int, budget: dict, spent: dict) -> str:
    """The observation as the model sees it.

    Schemas and row sets are truncated, because a full observation crowds out
    the part of the context the model needs to act on, and because an episode
    is eight steps of growing history.
    """
    parts = [f"Step {step}. Spent {spent.get('steps', 0)}/{budget.get('steps')} steps, "
             f"{spent.get('queries', 0)}/{budget.get('queries')} queries."]
    for key, value in observation.items():
        if key == "schema":
            for table, cols in value.items():
                names = ", ".join(f"{c['name']} {c['type']}" for c in cols)
                parts.append(f"TABLE {table} ({names[:600]})")
        elif key == "rows":
            rows = value[:8]
            parts.append(f"rows ({len(value)} returned): {json.dumps(rows, default=str)[:800]}")
        elif key == "error":
            parts.append(f"ERROR: {value}")
        else:
            parts.append(f"{key}: {json.dumps(value, default=str)[:500]}")
    return "\n".join(parts)


def parse_action(text: str) -> tuple[str, dict]:
    """Reads an action out of whatever the model produced.

    Returns the action name and its arguments, or a name the environment will
    reject. Nothing is repaired: a policy that emits prose instead of JSON
    should feel that in its return, not be rescued by a parser.
    """
    match = JSON_OBJECT.search(text)
    if not match:
        return "__malformed__", {"raw": text[:200]}
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return "__malformed__", {"raw": match.group(0)[:200]}
    if not isinstance(obj, dict):
        return "__malformed__", {"raw": str(obj)[:200]}
    action = obj.get("action")
    args = obj.get("arguments", {})
    if not isinstance(action, str):
        return "__malformed__", {"raw": json.dumps(obj)[:200]}
    if not isinstance(args, dict):
        args = {}
    return action, args


@dataclass
class StepRecord:
    """What one step contributes to the gradient.

    `prompt_ids` and `action_ids` are kept separately because the loss covers
    the action tokens only: the prompt is the environment talking, and
    training the model to predict the environment's own words would teach it
    the observation distribution rather than the policy.
    """
    prompt_ids: list[int]
    action_ids: list[int]
    logprobs: list[float] = field(default_factory=list)
    action: str = ""
    arguments: dict = field(default_factory=dict)
    text: str = ""
    # What the environment returned for this action. Kept so the next prompt
    # can show it: a policy that cannot see its own query's rows cannot ground
    # an answer in them.
    observation: dict | None = None


class LLMPolicy:
    """Wraps a causal LM so it can act in the environment and be trained.

    Holds no optimiser and no loss. The trainer owns those; this class turns
    observations into actions and records what it would take to score them.
    """

    def __init__(self, model, tokenizer, max_new_tokens: int = 96,
                 temperature: float = 1.0, device: str = "cpu",
                 history_steps: int = 3):
        self.model = model
        self.tok = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = device
        self.history_steps = history_steps
        self.records: list[StepRecord] = []
        self.last_token_count = 0

    def reset(self) -> None:
        self.records = []

    # ------------------------------------------------------------- prompting

    def _chat(self, turns: list[tuple[str, str]]) -> str:
        if getattr(self.tok, "chat_template", None):
            messages = [{"role": r, "content": c} for r, c in turns]
            return self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True)
        # No chat template (a bare model, or the toy model the CPU test uses).
        body = "\n\n".join(f"{r.upper()}: {c}" for r, c in turns)
        return body + "\n\nASSISTANT:"

    def build_prompt(self, observation: dict, step: int, budget: dict, spent: dict) -> str:
        """The system prompt, the task, what has been tried, and what came back.

        The history used to carry the model's own actions and nothing else, so
        a policy could not see the rows its own query had returned. Grounding
        an answer in evidence was impossible, and the first real run answered
        nothing in 40 episodes. An action without its observation is half a
        turn.

        The question is restated at the head of every prompt rather than left
        to the history, because the history is truncated and the question must
        never be what falls off the end of it.
        """
        question = observation.get("question") or getattr(self, "_question", "")
        if question:
            self._question = question
        turns: list[tuple[str, str]] = [("system", SYSTEM)]
        if question:
            turns.append(("user", f"TASK: {question}"))
        # The last few steps, each as what was done and what it produced.
        for rec in self.records[-self.history_steps:]:
            turns.append(("assistant", rec.text.strip()[:300]))
            if rec.observation is not None:
                turns.append(("user", "RESULT: " + render_observation(rec.observation)[:700]))
        turns.append(("user", render(observation, step, budget, spent)))
        return self._chat(turns)

    # ------------------------------------------------------------ acting

    def act(self, observation: dict, step: int, budget: dict, spent: dict,
            greedy: bool = False) -> tuple[str, dict]:
        import torch

        prompt = self.build_prompt(observation, step, budget, spent)
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=1536)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        prompt_len = enc["input_ids"].shape[1]

        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=not greedy,
                temperature=None if greedy else self.temperature,
                top_p=None if greedy else 0.95,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        action_ids = out[0][prompt_len:].tolist()
        # Drop padding and anything after the first eos, which carries no
        # decision and would otherwise be trained on.
        eos = self.tok.eos_token_id
        if eos is not None and eos in action_ids:
            action_ids = action_ids[:action_ids.index(eos) + 1]
        text = self.tok.decode(action_ids, skip_special_tokens=True)
        action, args = parse_action(text)
        # Reported so the environment can charge the token budget, which
        # otherwise nothing ever incremented.
        self.last_token_count = len(action_ids)
        self.records.append(StepRecord(
            prompt_ids=enc["input_ids"][0].tolist(), action_ids=action_ids,
            action=action, arguments=args, text=text))
        return action, args

    def observe(self, observation: dict) -> None:
        """Attaches what the environment returned to the action that caused it.

        The driver calls this after each step. Without it the record holds an
        action with no result, and the next prompt can only show what was
        tried, never what came back.
        """
        if self.records:
            self.records[-1].observation = observation

    def __call__(self, observation: dict, history: list[dict]):
        """The contract `env.rollout` already defines: (obs, history) -> (action, kwargs).

        Conforming to it rather than inventing a second signature means the
        learned policy runs through exactly the same driver as the scripted
        ones in `test_env.py`, so a comparison between them is a comparison of
        policies and not of two different loops.

        Budget and spend are derived rather than passed: the first observation
        carries the budget, and the history carries what has been spent.
        """
        # `history` carries the environment's own record of each step, so the
        # observation of the PREVIOUS action is available here even though the
        # driver never calls `observe` itself.
        if history and self.records:
            last = history[-1]
            if isinstance(last, dict) and last.get("observation") is not None:
                self.records[-1].observation = last["observation"]
        if "budget" in observation:
            self._budget = observation["budget"]
        budget = getattr(self, "_budget", {"steps": 8, "queries": 4})
        spent = {"steps": len(history),
                 "queries": sum(1 for h in history if h.get("action") == "run_sql")}
        return self.act(
            observation, len(history) + 1,
            budget, spent,
            greedy=self.temperature <= 0
        )


def score_records(model, records: list[StepRecord], device: str = "cpu",
                  batch_tokens: int = 4096) -> "Any":
    """Log-probabilities of each recorded action under `model`.

    Used twice per update: once for the policy, which needs a gradient, and
    once for the reference, which does not. Scoring in a forward pass rather
    than reading `generate`'s scores keeps the two identical in form, so the
    KL term compares like with like.
    """
    import torch
    import torch.nn.functional as F

    totals = []
    for rec in records:
        ids = torch.tensor([rec.prompt_ids + rec.action_ids], device=device)
        if ids.shape[1] > batch_tokens:
            # Keep the tail: the action tokens must stay, the prompt may be cut.
            keep = batch_tokens
            ids = ids[:, -keep:]
            n_action = min(len(rec.action_ids), keep - 1)
        else:
            n_action = len(rec.action_ids)
        if n_action <= 0:
            totals.append(torch.zeros((), device=device))
            continue
        logits = model(input_ids=ids).logits[0]
        # Token t is predicted by position t-1.
        target = ids[0, -n_action:]
        pred = logits[-n_action - 1:-1]
        logprobs = F.log_softmax(pred.float(), dim=-1)
        picked = logprobs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        totals.append(picked.sum())
    return torch.stack(totals) if totals else torch.zeros(0, device=device)
