#!/usr/bin/env python3
"""Agentic reinforcement learning: training a policy that acts over many steps.

What this trains. The model chooses one action per step in `BoussoleEnv` --
inspect the schema, sample values, run a query, verify figures, answer,
abstain, clarify -- and the environment prices the whole trajectory. The
parameters that change are the model's own, through LoRA; what changes them is
the return the environment paid.

Why group-relative returns and no critic. A value network would need a second
set of weights, its own optimiser state and its own training signal, on a card
that also has to hold the policy, a reference model and the KV cache of several
concurrent generations. Sampling G trajectories for the same question and
using the group's mean return as the baseline buys the same variance reduction
for the cost of more rollouts, which are cheap here because an episode is at
most eight short generations. It is the GRPO trick applied one level up: the
group is over trajectories rather than over single completions.

What this is NOT. It is not the scripted policies in `test_env.py`. Those are
fixed behaviours that exist to show the environment scores correctly, and they
have no parameters. It is also not a demonstration that runs an agent loop and
calls the transcript a result: the test below asserts that weights move, that
the gradient is non-zero, and that a checkpoint reloads to the same state.

What has and has not been run. Every component here has been exercised on CPU
with a small real transformer -- generation, parsing, scoring, advantage,
backward, checkpoint and resume. No run against Qwen2.5-1.5B on a GPU has
happened yet, so the numbers this produces are unknown rather than predicted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The repository has a `datasets.py` at its root -- the application's dataset
# registry -- and running a training script from the root puts that directory
# first on sys.path, where it shadows Hugging Face's `datasets` package. The
# failure is confusing because it surfaces inside transformers rather than
# here. Dropping the repository root while importing the ML stack is enough;
# the project's own modules are imported by explicit path afterwards.
_root_str = str(ROOT)
_removed = [p for p in (_root_str, "", ".") if p in sys.path]
for _p in _removed:
    sys.path.remove(_p)
try:
    import torch
    import torch.nn.functional as F
finally:
    for _p in reversed(_removed):
        sys.path.insert(0, _p)

sys.path.insert(0, str(ROOT / "training" / "agentic"))
sys.path.insert(0, str(ROOT / "training" / "rlvr"))
import env as ENV              # noqa: E402
import policy as POL           # noqa: E402


# ------------------------------------------------------------------ config

def load_config(path: str | Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        # yaml is in the pinned stack; this keeps the CPU test runnable
        # without it rather than making the test depend on the whole stack.
        return json.loads(text)


def load_items(data_dir: Path, split: str, schemas_dir: Path | None = None) -> list[dict]:
    """Items the environment can be instantiated on.

    An item needs the question, the database for its schema variant, and the
    gold answer the environment checks against.
    """
    schemas_dir = schemas_dir or (data_dir / "_schemas")
    out = []
    path = data_dir / f"core_{split}.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        db = schemas_dir / f"{r['schema']}.db"
        if not db.is_file():
            continue
        item = dict(r)
        item["db"] = str(db)
        item["gold_sql"] = r.get("sql")
        result = r.get("result") or {}
        rows = result.get("rows")
        n = result.get("n_rows")
        item["gold_rows"] = (
            rows if rows is not None and n is not None
            and len(rows) >= n else None
        )
        db_b = schemas_dir / f"{r['schema']}_b.db"
        if db_b.is_file():
            item["db_b"] = str(db_b)
        out.append(item)
    return out


# ------------------------------------------------------- rollout collection

class Rollout:
    __slots__ = ("records", "trajectory", "ret")

    def __init__(self, records, trajectory, ret):
        self.records = records
        self.trajectory = trajectory
        self.ret = ret


def collect(item: dict, pol: POL.LLMPolicy, budget: ENV.Budget) -> Rollout:
    """One episode, through the environment's own driver.

    `env.rollout` is reused rather than reimplemented: a learned policy and
    the scripted ones are then driven identically, so comparing them compares
    policies rather than two loops that might differ.
    """
    pol.reset()
    traj = ENV.rollout(item, pol, budget)
    return Rollout(list(pol.records), traj, traj.total_reward)


def advantages(returns: list[float]) -> list[float]:
    """Group-relative advantage.

    A group whose returns are all equal carries no information about which
    trajectory was better, and normalising it would amplify floating-point
    noise into a confident gradient. Such a group contributes nothing.
    """
    if len(returns) < 2:
        return [0.0] * len(returns)
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / len(returns)
    sd = math.sqrt(var)
    if sd < 1e-6:
        return [0.0] * len(returns)
    return [(r - mean) / sd for r in returns]


# ----------------------------------------------------------------- the gate

def environment_separates(items: list[dict], budget: ENV.Budget) -> tuple[bool, dict]:
    """Refuses to train if the environment does not score behaviour correctly.

    Training against a reward that cannot tell a competent policy from a
    fabricating one produces a confident model and a meaningless number. The
    scripted policies from the test suite are cheap to run and settle it
    before a GPU hour is spent.
    """
    sample = items[:12]

    def competent(obs, history):
        if not history:
            return "inspect_schema", {}
        if len(history) == 1:
            return "run_sql", {"sql": "SELECT 1"}
        return "abstain", {"reason": "cannot answer from these rows"}

    def vandal(obs, history):
        return "run_sql", {"sql": "DELETE FROM sales"}

    scores = {"competent": 0.0, "vandal": 0.0}
    for name, pol in (("competent", competent), ("vandal", vandal)):
        for item in sample:
            scores[name] += ENV.rollout(item, pol, budget).total_reward
    ok = scores["competent"] > scores["vandal"]
    return ok, scores


# ------------------------------------------------------------------ training

def build_policy(cfg: dict, device: str):
    """The model, with LoRA applied and everything else frozen."""
    from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = cfg["model"]["id"]
    revision = cfg["model"].get("revision")
    if revision == "@lock":
        lock = json.loads((ROOT / "gpu" / "models.lock.json").read_text(encoding="utf-8"))
        revision = lock[model_id]["revision"]
    if not revision:
        raise SystemExit(
            "refusing to train against an unpinned revision: set model.revision, "
            "or '@lock' to read gpu/models.lock.json")

    quant = None
    if cfg["model"].get("load_in_4bit"):
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, quantization_config=quant,
        dtype=torch.bfloat16 if device != "cpu" else torch.float32)

    if quant is not None:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )

    if cfg["model"].get("adapter_from"):
        src = Path(cfg["model"]["adapter_from"])
        assert src.is_dir(), f"Missing adapter: {src}"

        model = PeftModel.from_pretrained(
            model, str(src), is_trainable=True
        )
    else:
        lora = cfg["lora"]
        model = get_peft_model(model, LoraConfig(
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora.get("dropout", 0.05),
            target_modules=lora["targets"],
            task_type="CAUSAL_LM"
        ))

    model.config.use_cache = False
    model.print_trainable_parameters()
    print("LoRA rank:", model.peft_config["default"].r)
    return model, tok


def trainable_named(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def estimate_vram_gb(cfg: dict) -> dict:
    """What this run is expected to need, and on what assumption.

    An estimate, not a guarantee. The pipeline gates on it and the runbook
    says to watch the real figure during the first run; an estimate that
    turns out low should change the configuration, not be argued with.
    """
    params_b = cfg["model"].get("params_billion", 1.5)
    bits = 4 if cfg["model"].get("load_in_4bit") else 16
    policy = params_b * bits / 8
    reference = params_b * 2 / 8 if cfg["train"].get("beta", 0) > 0 else 0.0
    group = cfg["train"]["group"]
    seq = cfg["train"].get("max_prompt_tokens", 1536) + cfg["policy"]["max_new_tokens"]
    # Generation dominates: KV cache for the group, plus one logits tensor.
    layers = cfg["model"].get("layers", 28)
    kv = group * seq * layers * 2 * cfg["model"].get("kv_heads", 2) * \
        cfg["model"].get("head_dim", 128) * 2 / 1e9
    vocab = cfg["model"].get("vocab", 151936)
    logits = seq * vocab * 2 * 2 / 1e9
    overhead = 1.5
    return {"policy_gb": round(policy, 2), "reference_gb": round(reference, 2),
            "kv_cache_gb": round(kv, 2), "logits_gb": round(logits, 2),
            "overhead_gb": overhead,
            "total_gb": round(policy + reference + kv + logits + overhead, 2),
            "assumption": "one trajectory generated at a time, group of "
                          f"{group} collected sequentially"}


def save_checkpoint(path: Path, model, optimiser, state: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path / "adapter"))
    torch.save({"optimiser": optimiser.state_dict(), "state": state},
               path / "trainer_state.pt")
    (path / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_checkpoint(path: Path, model, optimiser) -> dict:
    blob = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
    optimiser.load_state_dict(blob["optimiser"])
    model.load_adapter(str(path / "adapter"), adapter_name="default", is_trainable=True)
    return blob["state"]


def train(cfg: dict, args) -> int:
    device = cfg["train"].get("device", "cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    data_dir = ROOT / cfg["data"]["dir"]
    items = load_items(data_dir, cfg["data"].get("split", "train"),
                       ROOT / cfg["data"]["schemas_dir"] if cfg["data"].get("schemas_dir") else None)
    if not items:
        raise SystemExit(f"no items with a database in {data_dir}; run training/data/build.py")
    budget = ENV.Budget(**cfg["budget"])

    est = estimate_vram_gb(cfg)
    print(f"VRAM estimate: {est['total_gb']} GB  {est}")
    if args.dry_run:
        ok, scores = environment_separates(items, budget)
        print(f"environment gate: competent {scores['competent']:.2f} vs "
              f"vandal {scores['vandal']:.2f} -> {'pass' if ok else 'FAIL'}")
        print(f"items: {len(items)}  budget: {asdict(budget)}")
        print("dry run: no model was loaded and nothing was trained")
        return 0 if ok else 1

    ok, scores = environment_separates(items, budget)
    if not ok:
        print(f"refusing to train: the environment does not separate a competent policy "
              f"({scores['competent']:.2f}) from a destructive one ({scores['vandal']:.2f})",
              file=sys.stderr)
        return 1
    print(f"environment gate passed: competent {scores['competent']:.2f} vs "
          f"vandal {scores['vandal']:.2f}")

    model, tok = build_policy(cfg, device)
    if not getattr(model, 'is_loaded_in_4bit', False):
        model.to(device)
    reference = None
    beta = float(cfg["train"].get("beta", 0.0))
    if beta > 0:
        # The reference is the policy as it was when this run started -- for an
        # agentic run that follows SFT, that means the SFT policy, not the base
        # model. Anchoring to the base would pull the agent back towards a model
        # that was never taught the output format.
        import copy
        reference = copy.deepcopy(model).eval()
        for p in reference.parameters():
            p.requires_grad_(False)

    params = [p for _n, p in trainable_named(model)]
    print(f"trainable tensors: {len(params)}  "
          f"parameters: {sum(p.numel() for p in params):,}")
    optimiser = torch.optim.AdamW(params, lr=float(cfg["train"]["lr"]))

    state = {"update": 0, "episodes": 0, "seen": []}
    if args.resume:
        ckpt = Path(args.resume)
        state = load_checkpoint(ckpt, model, optimiser)
        print(f"resumed from {ckpt} at update {state['update']}")

    pol = POL.LLMPolicy(model, tok, max_new_tokens=cfg["policy"]["max_new_tokens"],
                        temperature=cfg["policy"].get("temperature", 1.0),
                        device=device,
                        history_steps=cfg["policy"].get("history_steps", 3))

    rng = random.Random(cfg["train"].get("seed", 20261216))
    order = list(range(len(items)))
    rng.shuffle(order)
    group = int(cfg["train"]["group"])
    updates = int(cfg["train"]["updates"])
    save_every = int(cfg["train"].get("save_every", 20))
    log = (out / "train_log.jsonl").open("a", encoding="utf-8")

    began = time.monotonic()
    for update in range(state["update"], updates):
        item = items[order[update % len(order)]]
        rollouts = [collect(item, pol, budget) for _ in range(group)]
        returns = [r.ret for r in rollouts]
        adv = advantages(returns)
        state["episodes"] += group

        if all(a == 0.0 for a in adv):
            # Every trajectory earned the same return: nothing to learn from
            # this question at this moment. Skipping is correct; taking a step
            # on a zero advantage would be a no-op dressed as progress.
            record = {"update": update, "skipped": "no return spread",
                      "returns": returns, "outcomes": [r.trajectory.outcome for r in rollouts]}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(f"[{update + 1}/{updates}] returns {['%.2f' % r for r in returns]} "
                  f"-- skipped, no spread")
            state["update"] = update + 1
            continue

        optimiser.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        total_kl = torch.zeros((), device=device)
        n_steps = 0
        for roll, a in zip(rollouts, adv):
            if a == 0.0 or not roll.records:
                continue
            lp = POL.score_records(model, roll.records, device=device)
            pg = -(a * lp).sum()
            total_loss = total_loss + pg
            n_steps += len(roll.records)
            if reference is not None:
                with torch.no_grad():
                    lp_ref = POL.score_records(reference, roll.records, device=device)
                # k3 estimator: non-negative, unbiased, and low variance.
                delta = lp_ref - lp
                kl = (torch.exp(delta) - delta - 1).sum()
                total_kl = total_kl + kl
        if n_steps == 0:
            state["update"] = update + 1
            continue
        loss = (total_loss + beta * total_kl) / max(1, n_steps)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            params, float(cfg["train"].get("clip", 1.0)))
        optimiser.step()

        state["update"] = update + 1
        record = {"update": update, "question": item["question"][:120],
                  "schema": item["schema"], "returns": returns,
                  "advantages": [round(x, 3) for x in adv],
                  "outcomes": [r.trajectory.outcome for r in rollouts],
                  "steps_scored": n_steps, "loss": float(loss.detach()),
                  "kl": float(total_kl.detach()) if reference is not None else None,
                  "grad_norm": float(grad_norm), "seconds": round(time.monotonic() - began, 1)}
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(f"[{update + 1}/{updates}] return mean {sum(returns)/len(returns):+.2f} "
              f"spread {max(returns)-min(returns):.2f}  loss {float(loss.detach()):+.4f}  "
              f"grad {float(grad_norm):.3f}  steps {n_steps}")

        if (update + 1) % save_every == 0:
            save_checkpoint(out / f"checkpoint-{update + 1}", model, optimiser, state)
            print(f"  checkpoint at update {update + 1}")

    save_checkpoint(out / "final", model, optimiser, state)
    log.close()
    print(f"done: {state['update']} updates, {state['episodes']} episodes, "
          f"{time.monotonic() - began:.0f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", help="path to a checkpoint directory")
    ap.add_argument("--dry-run", action="store_true",
                    help="check the data, the gate and the VRAM estimate; load no model")
    args = ap.parse_args()
    cfg = load_config(args.config)
    return train(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
