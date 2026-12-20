"""Supervised fine-tuning with LoRA or QLoRA, for the RTX 4090.

Everything that can be decided without a GPU is decided here and checked by
`--dry-run`, which builds the dataset, the tokenisation, the masking, the LoRA
configuration and the training arguments and then stops. A run that fails on
the GPU for a reason a laptop could have caught is a wasted booking.

    python training/sft/train_sft.py --config training/configs/sft_smoke.yaml --dry-run
    python training/sft/train_sft.py --config training/configs/sft_main.yaml
    python training/sft/train_sft.py --config training/configs/sft_main.yaml --resume auto

Memory, on 24 GB: a 1-3B model in 4-bit with LoRA on the attention and MLP
projections, a sequence length of 1024 and gradient checkpointing leaves room
for a batch of 4 with accumulation. The configuration files carry the numbers;
`--dry-run` prints the estimate and `preflight.sh` checks the real free VRAM
before anything loads.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

LOG = logging.getLogger("sft")


def load_config(path: Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
            return yaml.safe_load(text)
        except ImportError:
            raise SystemExit("train_sft: pyyaml is needed for YAML configs; "
                             "pip install pyyaml, or use a .json config") from None
    return json.loads(text)


def setup_logging(out: Path, level: str = "INFO") -> None:
    out.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s %(message)s")
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    fh = logging.FileHandler(out / "train.log", encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def estimate_vram_gb(cfg: dict) -> dict:
    """A rough memory budget, printed before anything is loaded.

    Deliberately rough and deliberately printed: the point is to notice that a
    configuration cannot fit before spending twenty minutes finding out.
    """
    params_b = float(cfg["model"].get("params_billion", 1.5))
    bits = 4 if cfg["model"].get("load_in_4bit") else (8 if cfg["model"].get("load_in_8bit") else 16)
    weights = params_b * bits / 8
    lora_frac = 0.01
    optimiser = params_b * lora_frac * 12          # AdamW moments, fp32, adapters only
    seq = cfg["train"]["max_seq_length"]
    batch = cfg["train"]["per_device_train_batch_size"]
    layers = cfg["model"].get("layers", 28)
    hidden = cfg["model"].get("hidden", 1536)
    vocab = cfg["model"].get("vocab", 151936)
    acts = batch * seq * hidden * layers * 2 / 1e9
    if cfg["train"].get("gradient_checkpointing", True):
        acts *= 0.2
    # The logits are the term people forget and then OOM on: one value per
    # vocabulary entry per position, and the same again for the softmax
    # gradient. At a 152k vocabulary that is larger than the quantised weights.
    logits = batch * seq * vocab * 2 * 2 / 1e9
    total = weights + optimiser + acts + logits + 1.5
    return {"weights_gb": round(weights, 2), "optimiser_gb": round(optimiser, 2),
            "activations_gb": round(acts, 2), "logits_gb": round(logits, 2),
            "overhead_gb": 1.5, "total_gb": round(total, 2)}


def build_datasets(cfg: dict, tokenizer):
    from datasets import Dataset
    import format as FMT

    data_dir = Path(cfg["data"]["dir"])
    max_len = cfg["train"]["max_seq_length"]

    def load(split: str):
        path = data_dir / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        if cfg["data"].get("limit"):
            rows = rows[: int(cfg["data"]["limit"])]
        return rows

    def encode(rows):
        feats = []
        for r in rows:
            enc = FMT.mask_labels(tokenizer, r["prompt"], r["completion"], max_len)
            if sum(1 for x in enc["labels"] if x != -100) == 0:
                continue        # truncated past the completion: it would teach nothing
            feats.append(enc)
        return Dataset.from_list(feats)

    train_rows, val_rows = load("train"), load("val")
    # The masking assumption is verified against this tokeniser, not assumed.
    ok, why = FMT.check_masking(tokenizer, train_rows[0]["prompt"], train_rows[0]["completion"],
                                max_len)
    if not ok:
        raise SystemExit(f"train_sft: prompt masking is wrong for this tokeniser -- {why}")
    LOG.info("masking verified against the tokeniser: %s", why)
    return encode(train_rows), encode(val_rows), len(train_rows), len(val_rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="build everything except the model and stop")
    ap.add_argument("--resume", default=None,
                    help="a checkpoint directory, or 'auto' for the latest in the output")
    ap.add_argument("--output", default=None, help="override the config's output directory")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    out = Path(args.output or cfg["output_dir"])
    setup_logging(out, cfg.get("log_level", "INFO"))
    seed_everything(cfg.get("seed", 20261216))

    LOG.info("configuration %s", args.config)
    LOG.info("output %s", out)
    budget = estimate_vram_gb(cfg)
    LOG.info("estimated VRAM: %s", budget)
    if budget["total_gb"] > cfg.get("vram_budget_gb", 24) * 0.92:
        LOG.warning("the estimate is within 8%% of the budget (%.1f of %.0f GB). "
                    "Lower max_seq_length or the batch size, or raise gradient accumulation.",
                    budget["total_gb"], cfg.get("vram_budget_gb", 24))

    try:
        from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                                  Trainer, TrainingArguments)
    except ImportError as e:
        raise SystemExit(f"train_sft: the training stack is not installed ({e}). "
                         "Run gpu/bootstrap.sh on the server.") from e

    model_id = cfg["model"]["id"]
    revision = cfg["model"].get("revision")
    if revision == "@lock":
        # The exact commit is resolved once, by gpu/bootstrap.sh, and written
        # to a lock file. Reading it here means a configuration can be shared
        # and still name one immutable set of weights.
        lock = ROOT / "gpu" / "models.lock.json"
        if not lock.is_file():
            raise SystemExit(f"train_sft: {lock} is missing. Run gpu/bootstrap.sh first; "
                             "it resolves the model revision and writes the lock.")
        entry = json.loads(lock.read_text(encoding="utf-8")).get(model_id)
        if not entry or not entry.get("revision"):
            raise SystemExit(f"train_sft: {model_id} is not in {lock}")
        revision = entry["revision"]
        LOG.info("revision resolved from the lock file: %s", revision)
    if not revision:
        # A model id without a pinned revision is a moving target, and a run
        # that cannot be reproduced is not an experiment.
        raise SystemExit("train_sft: model.revision must be pinned in the configuration")

    LOG.info("tokeniser %s @ %s", model_id, revision)
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision,
                                                  trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    except Exception as e:
        # A dry run is worth doing on a machine with no access to the model
        # hub: most of what it catches -- a renamed training argument, a LoRA
        # target that does not exist, a configuration that cannot fit in the
        # budget -- needs no weights. Without a tokeniser it checks everything
        # except the data, and says so.
        if not args.dry_run:
            raise
        LOG.warning("the tokeniser could not be fetched (%s: %s); the dry run will "
                    "check everything except the data", type(e).__name__, str(e)[:120])

    if tokenizer is not None:
        train_ds, val_ds, n_train, n_val = build_datasets(cfg, tokenizer)
        LOG.info("data: %d train (%d usable), %d val (%d usable)",
                 n_train, len(train_ds), n_val, len(val_ds))
    else:
        train_ds = val_ds = None
        n_train = n_val = 0

    # bf16 needs a device that has it. Asking for it on a CPU raises, which
    # would make a dry run impossible anywhere but the server -- and a check
    # you can only run on the server checks nothing in advance.
    want_bf16 = cfg["train"].get("bf16", True)
    use_bf16 = want_bf16
    try:
        import torch as _t
        if want_bf16 and not (_t.cuda.is_available() and _t.cuda.is_bf16_supported()):
            if not args.dry_run:
                raise SystemExit("train_sft: bf16 was requested but this device does not "
                                 "support it. Run on the GPU, or set train.bf16: false.")
            LOG.warning("bf16 is unavailable here; the dry run builds the arguments without it")
            use_bf16 = False
    except ImportError:
        use_bf16 = False

    targs = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=cfg["train"].get("epochs", 2),
        max_steps=cfg["train"].get("max_steps", -1),
        per_device_train_batch_size=cfg["train"]["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["train"].get("per_device_eval_batch_size", 1),
        gradient_accumulation_steps=cfg["train"].get("gradient_accumulation_steps", 8),
        gradient_checkpointing=cfg["train"].get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=float(cfg["train"].get("learning_rate", 2e-4)),
        lr_scheduler_type=cfg["train"].get("lr_scheduler_type", "cosine"),
        warmup_ratio=cfg["train"].get("warmup_ratio", 0.03),
        weight_decay=cfg["train"].get("weight_decay", 0.0),
        max_grad_norm=cfg["train"].get("max_grad_norm", 1.0),
        bf16=use_bf16,
        optim=cfg["train"].get("optim", "paged_adamw_8bit"),
        logging_steps=cfg["train"].get("logging_steps", 5),
        eval_strategy=cfg["train"].get("eval_strategy", "steps"),
        eval_steps=cfg["train"].get("eval_steps", 50),
        save_strategy=cfg["train"].get("save_strategy", "steps"),
        save_steps=cfg["train"].get("save_steps", 50),
        save_total_limit=cfg["train"].get("save_total_limit", 3),
        load_best_model_at_end=cfg["train"].get("load_best_model_at_end", True),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=cfg.get("seed", 20261216),
        data_seed=cfg.get("seed", 20261216),
        report_to=cfg.get("report_to", []),
        remove_unused_columns=False,
    )

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    lcfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"].get("dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg["lora"]["target_modules"],
    )
    LOG.info("LoRA r=%d alpha=%d on %s", lcfg.r, lcfg.lora_alpha, lcfg.target_modules)

    if args.dry_run:
        if train_ds is not None:
            sample = train_ds[0]
            LOG.info("first example: %d tokens, %d supervised",
                     len(sample["input_ids"]), sum(1 for x in sample["labels"] if x != -100))
        (out / "dry_run.json").write_text(json.dumps({
            "config": args.config, "model": model_id, "revision": revision,
            "tokenizer_available": tokenizer is not None,
            "vram_estimate": budget, "bf16_requested": want_bf16,
            "bf16_used_here": use_bf16,
            "n_train": len(train_ds) if train_ds is not None else None,
            "n_val": len(val_ds) if val_ds is not None else None,
            "training_arguments": {k: v for k, v in targs.to_dict().items()
                                   if not k.startswith("_")},
            "lora": {"r": lcfg.r, "alpha": lcfg.lora_alpha, "targets": lcfg.target_modules},
        }, indent=2, default=str) + "\n", encoding="utf-8")
        LOG.info("dry run complete; nothing was loaded onto a device")
        if tokenizer is None:
            LOG.warning("the data path was NOT checked: no tokeniser. Re-run this on the "
                        "server, where the model hub is reachable.")
        return 0

    quant = None
    if cfg["model"].get("load_in_4bit"):
        import torch
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg["model"].get("quant_type", "nf4"),
            bnb_4bit_use_double_quant=cfg["model"].get("double_quant", True),
            bnb_4bit_compute_dtype=torch.bfloat16)

    LOG.info("loading %s @ %s", model_id, revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, quantization_config=quant,
        dtype="bfloat16" if cfg["train"].get("bf16", True) else "auto",
        device_map=cfg["model"].get("device_map", "auto"), trust_remote_code=False)
    if quant is not None:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg["train"].get("gradient_checkpointing", True),
            gradient_checkpointing_kwargs={"use_reentrant": False})
    adapter_from = cfg["model"].get("adapter_from")
    if adapter_from:
        # Continue training an adapter that already exists, instead of
        # attaching a fresh one. The agentic SFT run starts from the
        # supervised policy, and attaching a new LoRA would discard it while
        # appearing to work -- the same defect the GRPO patch fixed, where
        # `peft_config` beside an adapter path silently created a new adapter
        # at the config's rank.
        #
        # The rank comes from the saved adapter, not from this config, so an
        # adapter trained at r=32 keeps r=32 whatever the config says.
        from peft import PeftModel
        src = Path(adapter_from)
        if not src.is_dir():
            raise SystemExit(
                f"model.adapter_from does not exist: {src}. This run continues an existing "
                f"adapter; train that one first, or remove adapter_from to start fresh.")
        model = PeftModel.from_pretrained(model, str(src), is_trainable=True)
        saved_rank = model.peft_config["default"].r
        if saved_rank != cfg["lora"]["r"]:
            LOG.warning("the saved adapter has rank %d and this config says %d; keeping the "
                        "saved rank, because changing it would mean discarding the adapter",
                        saved_rank, cfg["lora"]["r"])
        LOG.info("continuing the adapter at %s, rank %d", src, saved_rank)
    else:
        model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    LOG.info("trainable %s of %s parameters (%.3f%%)", f"{trainable:,}", f"{total:,}",
             100 * trainable / total)
    if trainable == 0:
        raise SystemExit("train_sft: no parameter is trainable; check lora.target_modules")

    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      eval_dataset=val_ds, data_collator=collator)

    resume = args.resume
    if resume == "auto":
        ckpts = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        resume = str(ckpts[-1]) if ckpts else None
        LOG.info("resuming from %s", resume or "scratch")

    began = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    LOG.info("trained in %.1f min", (time.time() - began) / 60)

    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    metrics = {**result.metrics, "eval": trainer.evaluate()}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n",
                                      encoding="utf-8")
    (out / "run.json").write_text(json.dumps({
        "model": model_id, "revision": revision, "config": args.config,
        "seed": cfg.get("seed"), "trainable_parameters": trainable,
        "vram_estimate": budget, "adapter": str(adapter_dir),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=2) + "\n", encoding="utf-8")
    LOG.info("adapter written to %s", adapter_dir)
    LOG.info("metrics %s", json.dumps(metrics, default=str)[:400])
    return 0


if __name__ == "__main__":
    sys.exit(main())
