"""GRPO on verifiable rewards.

The policy proposes a query, the query is executed, and the reward is what
execution says. No judge model, no preference labels, no reward model that can
be fooled by confident prose: every component is a property an adversary would
have to actually satisfy, and training/rlvr/test_rewards.py is 47 generations
written to collect reward without doing the task.

    python training/grpo/train_grpo.py --config training/configs/grpo_main.yaml --dry-run
    python training/grpo/train_grpo.py --config training/configs/grpo_main.yaml

Memory on 24 GB is dominated by generation, not by the weights. GRPO samples
G completions per prompt and keeps a reference model for the KL term, so the
budget is roughly: quantised policy + reference + G x batch sequences of KV
cache + logits. The configuration keeps G small and the sequences short, and
`--dry-run` prints the estimate before anything loads.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "training" / "rlvr"))
sys.path.insert(0, str(ROOT / "training" / "sft"))

import rewards as RW        # noqa: E402

LOG = logging.getLogger("grpo")


def load_prompts(data_dir: Path, schemas_dir: Path, split: str = "train") -> list[dict]:
    """Prompts, with everything the reward needs to judge an answer.

    An RLVR prompt is not a question: it is a question plus the means of
    checking the answer. Carrying the gold result and the database path with
    each prompt is what lets the reward be computed without a second lookup
    and without a judge.

    The prompt is built from the record rather than matched against prepared
    text: the same question exists on two schemas by design, and matching by
    substring pairs a question with another schema's query.
    """
    sys.path.insert(0, str(ROOT / "training" / "sft"))
    sys.path.insert(0, str(ROOT / "training" / "data"))
    import format as FMT
    import schemas as S

    core = [json.loads(line) for line in
            (data_dir / f"core_{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    ddls = {name: S.describe(name) for name in S.VARIANTS}
    out = []
    for r in core:
        ex = FMT.to_example(r, ddls[r["schema"]])
        out.append({
            "prompt": ex.prompt,
            "question": r["question"],
            "kind": r["kind"],
            "schema": r["schema"],
            "db": str(schemas_dir / f"{r['schema']}.db"),
            "db_b": str(schemas_dir / f"{r['schema']}_b.db"),
            "gold_sql": r.get("sql") or "",
            # None when the stored rows were truncated, so the reward
            # re-executes rather than comparing against a partial reference.
            "gold_rows": (lambda res: (res or {}).get("rows")
                          if (res or {}).get("rows") is not None
                          and (res or {}).get("n_rows") is not None
                          and len((res or {}).get("rows")) >= (res or {}).get("n_rows")
                          else None)(r.get("result")),
            "family": r["family"],
        })
    return out


def make_reward_fn(weights: dict | None = None):
    """The reward TRL calls, one scalar per completion.

    Written so the same function serves the trainer and the offline tests: it
    takes the completions and the per-prompt metadata TRL passes through, and
    returns a list of floats.
    """
    def reward_fn(completions, **kwargs) -> list[float]:
        kinds = kwargs.get("kind", [])
        dbs = kwargs.get("db", [])
        golds = kwargs.get("gold_sql", [])
        gold_rows = kwargs.get("gold_rows", [])
        out = []
        for i, gen in enumerate(completions):
            text = gen if isinstance(gen, str) else gen[-1].get("content", "")
            kind = kinds[i] if i < len(kinds) else "sql"
            # Structure is rewarded for every kind: the application parses JSON.
            r = RW.reward_format(text, {"required": ["intent", "sql", "note"],
                                        "types": {"intent": "string", "sql": "string",
                                                  "note": "string"}, "closed": True},
                                 weights)
            if kind == "sql":
                dbs_b = kwargs.get("db_b", [])
                db_b = dbs_b[i] if i < len(dbs_b) and Path(dbs_b[i]).is_file() else None
                r = RW.combine(r, RW.reward_sql(text, golds[i], dbs[i],
                                                gold_rows=gold_rows[i] if i < len(gold_rows) else None,
                                                weights=weights, db_path_b=db_b))
            else:
                # Declining is only worth rewarding because answering is too;
                # otherwise the cheapest policy is to decline everything.
                obj = RW.extract_json(text) or {}
                correct = (
                    obj.get("intent") == kind
                    and obj.get("sql") == ""
                    and isinstance(obj.get("note"), str)
                    and bool(obj["note"].strip())
                )
                decision = RW.Reward()
                decision.add(
                    "abstention", float(correct),
                    (weights or {}).get("abstention", 2.0),
                    "correct decision" if correct else "wrong decision",
                )
                r = RW.combine(r, decision)
            out.append(float(r.total))
        return out
    return reward_fn


def estimate_vram_gb(cfg: dict) -> dict:
    params_b = float(cfg["model"].get("params_billion", 1.5))
    bits = 4 if cfg["model"].get("load_in_4bit") else 16
    policy = params_b * bits / 8
    reference = policy if cfg["grpo"].get("beta", 0.04) > 0 else 0.0
    g = cfg["grpo"]["num_generations"]
    batch = cfg["train"]["per_device_train_batch_size"]
    seq = cfg["grpo"]["max_prompt_length"] + cfg["grpo"]["max_completion_length"]
    layers = cfg["model"].get("layers", 28)
    kv_heads = cfg["model"].get("kv_heads", 2)
    head_dim = cfg["model"].get("head_dim", 128)
    # KV cache for every sampled sequence at once: this is what actually OOMs.
    kv = g * batch * seq * layers * kv_heads * head_dim * 2 * 2 / 1e9
    vocab = cfg["model"].get("vocab", 151936)
    logits = g * batch * cfg["grpo"]["max_completion_length"] * vocab * 2 / 1e9
    total = policy + reference + kv + logits + 2.0
    return {"policy_gb": round(policy, 2), "reference_gb": round(reference, 2),
            "kv_cache_gb": round(kv, 2), "logits_gb": round(logits, 2),
            "overhead_gb": 2.0, "total_gb": round(total, 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "training" / "sft"))
    from train_sft import load_config, seed_everything, setup_logging   # noqa: E402

    cfg = load_config(Path(args.config))
    out = Path(cfg["output_dir"])
    setup_logging(out, cfg.get("log_level", "INFO"))
    seed_everything(cfg.get("seed", 20261216))

    budget = estimate_vram_gb(cfg)
    LOG.info("estimated VRAM: %s", budget)
    if budget["total_gb"] > cfg.get("vram_budget_gb", 24) * 0.92:
        LOG.warning("within 8%% of the budget (%.1f of %.0f GB). Lower num_generations or "
                    "max_completion_length before lowering the batch: generation dominates.",
                    budget["total_gb"], cfg.get("vram_budget_gb", 24))

    data_dir = Path(cfg["data"]["dir"])
    schemas_dir = Path(cfg["data"].get("schemas_dir", data_dir / "_schemas"))
    prompts = load_prompts(data_dir, schemas_dir, cfg["data"].get("split", "train"))
    if cfg["data"].get("limit"):
        prompts = prompts[: int(cfg["data"]["limit"])]
    LOG.info("prompts: %d (%d with a gold query)", len(prompts),
             sum(1 for p in prompts if p["gold_sql"]))
    if not prompts:
        raise SystemExit("train_grpo: no prompt could be assembled; run training/sft/prepare.py")

    # The first instance is required: without it the reward cannot be computed
    # at all. The second is a quality check -- it catches a query that is right
    # on one database by coincidence -- and its absence weakens the reward
    # rather than preventing it. The GPU patch treated both as fatal, which
    # would refuse to train on a machine where instance B could not be built,
    # with a message that does not say the run was possible.
    missing = sorted({p["db"] for p in prompts if not Path(p["db"]).is_file()})
    if missing:
        raise SystemExit(f"train_grpo: the schema databases the reward needs are missing: "
                         f"{missing[:3]}. Run training/data/build.py")
    missing_b = sorted({p["db_b"] for p in prompts
                        if p.get("db_b") and not Path(p["db_b"]).is_file()})
    if missing_b:
        LOG.warning("the second data instance is absent (%s and %d more): a query that is "
                    "right on one database by coincidence will not be detected, and the "
                    "result_match_b component of the reward will not fire. Run "
                    "training/data/build.py to build it.",
                    missing_b[0], max(0, len(missing_b) - 1))

    reward_fn = make_reward_fn(cfg.get("reward_weights"))

    # The reward is exercised on real data before a single token is generated.
    # A reward function that errors on the first batch wastes the booking.
    probe = [json.dumps({"intent": "sql", "sql": p["gold_sql"], "note": ""}) for p in prompts[:8]]
    scores = reward_fn(probe, kind=[p["kind"] for p in prompts[:8]],
                       db=[p["db"] for p in prompts[:8]],
                       gold_sql=[p["gold_sql"] for p in prompts[:8]],
                       gold_rows=[p["gold_rows"] for p in prompts[:8]])
    LOG.info("reward on gold answers: min %.2f mean %.2f max %.2f",
             min(scores), sum(scores) / len(scores), max(scores))
    junk = reward_fn(["I think it is about 42." for _ in prompts[:8]],
                     kind=[p["kind"] for p in prompts[:8]], db=[p["db"] for p in prompts[:8]],
                     gold_sql=[p["gold_sql"] for p in prompts[:8]],
                     gold_rows=[p["gold_rows"] for p in prompts[:8]])
    LOG.info("reward on empty prose:  min %.2f mean %.2f max %.2f",
             min(junk), sum(junk) / len(junk), max(junk))
    if sum(scores) <= sum(junk):
        raise SystemExit("train_grpo: the reward does not separate gold answers from prose. "
                         "Fix the reward before training on it.")
    LOG.info("the reward separates gold from prose by %.2f on average",
             (sum(scores) - sum(junk)) / len(scores))

    if args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        (out / "dry_run.json").write_text(json.dumps({
            "config": args.config, "vram_estimate": budget, "prompts": len(prompts),
            "reward_gold_mean": sum(scores) / len(scores),
            "reward_prose_mean": sum(junk) / len(junk),
            "separation": (sum(scores) - sum(junk)) / len(scores),
            "families": sorted({p["family"] for p in prompts}),
        }, indent=2) + "\n", encoding="utf-8")
        LOG.info("dry run complete; nothing was loaded onto a device")
        return 0

    from datasets import Dataset
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from format import SYSTEM
    from trl import GRPOConfig, GRPOTrainer

    model_id = cfg["model"]["id"]
    revision = cfg["model"].get("revision")
    if revision == "@lock":
        lock = json.loads((ROOT / "gpu" / "models.lock.json").read_text(encoding="utf-8"))
        revision = lock[model_id]["revision"]

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"
    records = []
    for p in prompts:
        rec = {k: v for k, v in p.items() if k != "gold_rows"}
        rec["prompt"] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": p["prompt"]},
        ]
        records.append(rec)

    lengths = [
        len(tokenizer.apply_chat_template(
            r["prompt"], tokenize=True,
            add_generation_prompt=True))
        for r in records
    ]
    LOG.info("maximum prompt length: %d", max(lengths))
    assert max(lengths) <= cfg["grpo"]["max_prompt_length"], (
        "Prompt exceeds configured token budget"
    )
    ds = Dataset.from_list(records)
    gcfg = GRPOConfig(
        output_dir=str(out),
        num_generations=cfg["grpo"]["num_generations"],
        loss_type="grpo",
        generation_batch_size=cfg["train"]["per_device_train_batch_size"] * cfg["train"].get("gradient_accumulation_steps", 4),
        max_completion_length=cfg["grpo"]["max_completion_length"],
        beta=cfg["grpo"].get("beta", 0.04),
        temperature=cfg["grpo"].get("temperature", 0.9),
        per_device_train_batch_size=cfg["train"]["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["train"].get("gradient_accumulation_steps", 4),
        gradient_checkpointing=cfg["train"].get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=float(cfg["train"].get("learning_rate", 1e-6)),
        lr_scheduler_type=cfg["train"].get("lr_scheduler_type", "constant_with_warmup"),
        warmup_ratio=cfg["train"].get("warmup_ratio", 0.05),
        max_steps=cfg["train"].get("max_steps", -1),
        num_train_epochs=cfg["train"].get("epochs", 1),
        bf16=cfg["train"].get("bf16", True),
        logging_steps=cfg["train"].get("logging_steps", 1),
        save_steps=cfg["train"].get("save_steps", 25),
        save_total_limit=cfg["train"].get("save_total_limit", 3),
        seed=cfg.get("seed", 20261216),
        report_to=cfg.get("report_to", []),
    )
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=quant,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
    )

    base = prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    model = PeftModel.from_pretrained(
        base,
        cfg["model"]["adapter_from"],
        is_trainable=True,
    )

    model.config.use_cache = False
    model.print_trainable_parameters()

    assert getattr(model, "is_loaded_in_4bit", False)
    LOG.info("SFT adapter: %s", cfg["model"]["adapter_from"])
    LOG.info("LoRA rank: %s", model.peft_config["default"].r)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
        args=gcfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=None,
    )
    model.set_adapter("default")

    if gcfg.beta > 0:
        assert "ref" in model.peft_config, (
            "TRL did not create the expected SFT reference adapter"
        )

    trainable = {
        n: p for n, p in model.named_parameters() if p.requires_grad
    }
    assert trainable, "No trainable parameters"
    assert all(".default." in n for n in trainable)

    before = {
        n: p.detach().cpu().clone()
        for n, p in trainable.items()
    }

    resume = args.resume
    if resume == "auto":
        from transformers.trainer_utils import get_last_checkpoint
        resume = get_last_checkpoint(str(out))

    result = trainer.train(resume_from_checkpoint=resume)

    changed = sum(
        not torch.equal(before[n], p.detach().cpu())
        for n, p in trainable.items()
    )
    LOG.info("Updated adapter tensors: %d/%d", changed, len(before))
    assert changed > 0, "Training did not update the adapter"

    model.save_pretrained(
        str(out / "adapter"),
        selected_adapters=["default"],
    )
    tokenizer.save_pretrained(str(out / "adapter"))
    trainer.save_state()

    (out / "metrics.json").write_text(
        json.dumps(result.metrics, indent=2, default=str)
    )
    LOG.info("adapter written to %s", out / "adapter")
    return 0


if __name__ == "__main__":
    sys.exit(main())
