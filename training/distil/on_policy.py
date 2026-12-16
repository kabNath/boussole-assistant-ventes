#!/usr/bin/env python3
"""On-policy distillation: a teacher correcting the student's own generations.

The distinction this file turns on. Supervised distillation trains the student
on text the teacher produced: a fixed corpus, generated once, scored by
cross-entropy. The student never sees a correction for the mistakes it
actually makes, because the corpus contains the teacher's trajectory, not the
student's. On-policy distillation inverts that: the STUDENT generates, and the
teacher supplies a learning signal on those tokens. The student is corrected
where it actually goes wrong.

Both are implemented here, because the comparison is the evidence that the
on-policy part did anything. `--mode supervised` is the baseline; `--mode
on_policy` is the method. Reporting only the second would leave a reader
unable to tell distillation from more fine-tuning.

## What is feasible on one 24 GB card, and what is not

The signal for on-policy distillation is the teacher's distribution over the
student's tokens. That requires the teacher's logits for a forced sequence,
which in turn requires three things:

1. **The teacher in the same process.** An Ollama endpoint will not do. Its
   API returns generated text and, in some versions, a few top logprobs for
   tokens IT chose -- not a full distribution, and not for an arbitrary forced
   sequence. Token-level KL cannot be computed from it. If the only teacher
   available is behind such an API, this file refuses the on-policy mode and
   says so rather than silently computing something weaker.

2. **A shared tokenizer.** KL between two distributions is only defined over
   the same support. Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct share a
   vocabulary of 151,936, which is what makes this pairing work at all. A
   teacher from another family, or another Qwen generation, may not: the check
   below compares vocabularies and refuses on a mismatch instead of producing
   a number that means nothing.

3. **Room for both.** In NF4, a 7B teacher is roughly 3.5 GB and a 1.5B
   student roughly 0.75 GB, leaving most of the card to activations. A 27B
   teacher is roughly 13.5 GB in NF4, and the estimate below puts the whole
   27B configuration at about 17 GB on a 24 GB card -- which is not a refusal
   but is not comfortable either, since the estimate omits fragmentation and
   the optimiser's transient peaks. The first draft of this file asserted that
   27B would not fit; the arithmetic says otherwise, so the claim has been
   replaced by the estimate and a budget check. Run the 7B teacher first
   because it is known to fit, and treat 27B as something to measure rather
   than to assume either way.

So the method implemented is **token-level reverse-KL distillation on
student-sampled sequences**, with a 7B local teacher. Reverse KL
(KL(student || teacher)) is mode-seeking: it makes the student commit to one
of the teacher's good options rather than spreading mass across all of them,
which suits a task whose output is a single structured query. Forward KL is
available for comparison, since which one works better here is a measurement
and not something to assert.

## What has been run

Every mechanism here has been exercised on CPU with two small real
transformers -- generation, teacher scoring, the KL, the backward pass, the
checkpoint. No run against Qwen2.5-7B has happened, so nothing here reports a
distillation result.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# See the note in train_agentic.py: the repository's own `datasets.py` shadows
# Hugging Face's `datasets` when a script runs from the repository root.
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

sys.path.insert(0, str(ROOT / "training" / "sft"))


# ------------------------------------------------------------- feasibility

def vocab_of(tokenizer) -> int:
    return len(tokenizer) if hasattr(tokenizer, "__len__") else tokenizer.vocab_size


def check_pairing(student_tok, teacher_tok) -> tuple[bool, str]:
    """Whether a token-level signal between these two is even defined.

    Compares the vocabularies and a few round-trips. A mismatch is not
    something to work around with a mapping table: the resulting KL would be
    between distributions over different symbols, which is not a divergence at
    all.
    """
    sv, tv = vocab_of(student_tok), vocab_of(teacher_tok)
    if sv != tv:
        return False, (f"vocabularies differ: student {sv}, teacher {tv}. Token-level "
                       f"distillation is undefined between different supports; use "
                       f"--mode supervised, or a teacher from the student's family.")
    probes = ['{"intent": "query", "sql": "SELECT SUM(sales) FROM sales", "note": "x"}',
              "SELECT region, ROUND(SUM(sales),2) FROM sales GROUP BY region",
              "總計", "L'écart est de 2,3 points"]
    for text in probes:
        if student_tok(text)["input_ids"] != teacher_tok(text)["input_ids"]:
            return False, (f"the two tokenizers disagree on {text[:40]!r}: same vocabulary "
                           f"size, different segmentation. Token-level KL would compare "
                           f"distributions over tokens that do not correspond.")
    return True, f"tokenizers agree, vocabulary {sv}"


def estimate_vram_gb(cfg: dict) -> dict:
    """What holding both models and training one is expected to cost."""
    s_b = cfg["student"].get("params_billion", 1.5)
    t_b = cfg["teacher"].get("params_billion", 7.0)
    s_bits = 4 if cfg["student"].get("load_in_4bit") else 16
    t_bits = 4 if cfg["teacher"].get("load_in_4bit") else 16
    student = s_b * s_bits / 8
    teacher = t_b * t_bits / 8
    seq = cfg["train"].get("max_prompt_tokens", 1024) + cfg["train"]["max_new_tokens"]
    vocab = cfg["student"].get("vocab", 151936)
    # Two logits tensors of the generated span, one per model, in bf16, plus
    # the softmax that the KL needs. This is what actually dominates: a full
    # distribution over 151,936 tokens is not a small object.
    span = cfg["train"]["max_new_tokens"]
    logits = 2 * span * vocab * 2 / 1e9
    softmax = 2 * span * vocab * 4 / 1e9
    kv = seq * 2 * cfg["student"].get("layers", 28) * 2 * 128 * 2 / 1e9
    overhead = 2.0
    total = student + teacher + logits + softmax + kv + overhead
    return {"student_gb": round(student, 2), "teacher_gb": round(teacher, 2),
            "logits_gb": round(logits, 2), "softmax_gb": round(softmax, 2),
            "kv_cache_gb": round(kv, 2), "overhead_gb": overhead,
            "total_gb": round(total, 2),
            "assumption": f"both models resident, KL over {span} generated tokens, "
                          f"vocabulary {vocab}, one sequence at a time"}


# ---------------------------------------------------------------- the loss

def distillation_loss(student_logits, teacher_logits, mask, direction: str = "reverse",
                      temperature: float = 1.0):
    """KL between the two distributions, over the student's own tokens.

    `reverse` is KL(student || teacher): mode-seeking, so the student commits
    to one of the teacher's good options. `forward` is KL(teacher || student):
    mass-covering, so the student keeps probability on everything the teacher
    allows. Which suits this task is a measurement, which is why both are here
    and neither is hardcoded.

    `mask` selects the generated tokens. Including the prompt would train the
    student to imitate the teacher's view of the environment's own words.
    """
    t = max(1e-6, temperature)
    s_log = F.log_softmax(student_logits.float() / t, dim=-1)
    t_log = F.log_softmax(teacher_logits.float() / t, dim=-1)
    if direction == "forward":
        # sum_x p_teacher(x) * (log p_teacher(x) - log p_student(x))
        per_token = (t_log.exp() * (t_log - s_log)).sum(-1)
    else:
        per_token = (s_log.exp() * (s_log - t_log)).sum(-1)
    per_token = per_token * mask
    denom = mask.sum().clamp(min=1.0)
    # Temperature squared keeps the gradient scale comparable across
    # temperatures, as in the original distillation formulation.
    return (per_token.sum() / denom) * (t * t)


# --------------------------------------------------------------- the loop

def load_model(spec: dict, device: str, trainable: bool):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = spec["id"]
    revision = spec.get("revision")
    if revision == "@lock":
        lock = json.loads((ROOT / "gpu" / "models.lock.json").read_text(encoding="utf-8"))
        revision = lock[model_id]["revision"]
    if not revision:
        raise SystemExit(f"refusing to load {model_id} at an unpinned revision")
    quant = None
    if spec.get("load_in_4bit"):
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, quantization_config=quant,
        dtype=torch.bfloat16 if device != "cpu" else torch.float32)
    if not trainable:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model, tok


def generate_on_policy(student, tok, prompt: str, cfg: dict, device: str):
    """The student's own continuation, which is what distinguishes this method."""
    enc = tok(prompt, return_tensors="pt", truncation=True,
              max_length=cfg["train"].get("max_prompt_tokens", 1024))
    enc = {k: v.to(device) for k, v in enc.items()}
    n_prompt = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = student.generate(**enc, max_new_tokens=cfg["train"]["max_new_tokens"],
                               do_sample=True,
                               temperature=cfg["train"].get("sample_temperature", 1.0),
                               top_p=0.95,
                               pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return out[0], n_prompt


def step_on_policy(student, teacher, tok, prompt: str, cfg: dict, device: str):
    ids, n_prompt = generate_on_policy(student, tok, prompt, cfg, device)
    if ids.shape[0] <= n_prompt:
        return None
    batch = ids.unsqueeze(0)
    mask = torch.zeros(batch.shape[1] - 1, device=device)
    mask[n_prompt - 1:] = 1.0

    s_logits = student(input_ids=batch).logits[0, :-1]
    with torch.no_grad():
        t_logits = teacher(input_ids=batch).logits[0, :-1]
    loss = distillation_loss(s_logits, t_logits, mask,
                             direction=cfg["train"].get("direction", "reverse"),
                             temperature=cfg["train"].get("temperature", 1.0))
    return loss, int(mask.sum().item())


def step_supervised(student, teacher, tok, prompt: str, cfg: dict, device: str):
    """The baseline: cross-entropy on text the TEACHER generated.

    Kept so the on-policy result has something to be compared against. The
    student never sees its own mistakes here, which is the whole difference.
    """
    enc = tok(prompt, return_tensors="pt", truncation=True,
              max_length=cfg["train"].get("max_prompt_tokens", 1024))
    enc = {k: v.to(device) for k, v in enc.items()}
    n_prompt = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = teacher.generate(**enc, max_new_tokens=cfg["train"]["max_new_tokens"],
                               do_sample=False,
                               pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if out.shape[1] <= n_prompt:
        return None
    labels = out.clone()
    labels[:, :n_prompt] = -100            # the prompt is not a target
    loss = student(input_ids=out, labels=labels).loss
    return loss, int((labels != -100).sum().item())


def save_checkpoint(path: Path, model, optimiser, state: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path / "adapter"))
    torch.save({"optimiser": optimiser.state_dict(), "state": state},
               path / "trainer_state.pt")
    (path / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_prompts(cfg: dict) -> list[str]:
    import format as FMT  # training/sft/format.py: the same prompt the SFT run used
    data = ROOT / cfg["data"]["dir"] / f"{cfg['data'].get('split', 'train')}.jsonl"
    prompts = []
    for line in data.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        prompts.append(rec.get("prompt") or FMT.to_example(rec)["prompt"])
    return prompts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["on_policy", "supervised"], default="on_policy")
    ap.add_argument("--dry-run", action="store_true",
                    help="check feasibility and the VRAM estimate; load no weights")
    ap.add_argument("--resume")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = cfg["train"].get("device", "cuda" if torch.cuda.is_available() else "cpu")
    est = estimate_vram_gb(cfg)
    print(f"VRAM estimate ({args.mode}): {est['total_gb']} GB")
    for k, v in est.items():
        print(f"  {k}: {v}")

    teacher_api = cfg["teacher"].get("via")
    if args.mode == "on_policy" and teacher_api and teacher_api != "transformers":
        print(f"\nrefusing: the teacher is reachable only via {teacher_api!r}, which does not "
              f"expose a full distribution over a forced token sequence. On-policy "
              f"distillation needs the teacher's logits for the STUDENT's tokens. Load the "
              f"teacher with transformers, or run --mode supervised.", file=sys.stderr)
        return 1

    budget = float(cfg["train"].get("vram_budget_gb", 24.0))
    if est["total_gb"] > budget:
        print(f"\nrefusing: the estimate ({est['total_gb']} GB) exceeds the budget "
              f"({budget} GB). Lower max_new_tokens, quantise the teacher, or choose a "
              f"smaller one. The estimate omits fragmentation and optimiser peaks, so "
              f"treat a figure close to the budget as over it.", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"\ndry run: nothing was loaded and nothing was trained "
              f"(mode {args.mode}, teacher {cfg['teacher']['id']})")
        return 0

    from peft import LoraConfig, get_peft_model
    student, s_tok = load_model(cfg["student"], device, trainable=True)
    teacher, t_tok = load_model(cfg["teacher"], device, trainable=False)

    ok, why = check_pairing(s_tok, t_tok)
    print(f"\ntokenizer pairing: {why}")
    if not ok:
        return 1

    lora = cfg["lora"]
    student = get_peft_model(student, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora.get("dropout", 0.05),
        target_modules=lora["targets"], task_type="CAUSAL_LM"))
    if cfg["student"].get("adapter_from"):
        student.load_adapter(cfg["student"]["adapter_from"], adapter_name="default",
                             is_trainable=True)
    student.to(device)
    teacher.to(device)

    params = [p for p in student.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params):,}")
    optimiser = torch.optim.AdamW(params, lr=float(cfg["train"]["lr"]))
    state = {"step": 0}
    if args.resume:
        blob = torch.load(Path(args.resume) / "trainer_state.pt", map_location="cpu",
                          weights_only=False)
        optimiser.load_state_dict(blob["optimiser"])
        state = blob["state"]
        student.load_adapter(str(Path(args.resume) / "adapter"), adapter_name="default",
                             is_trainable=True)
        print(f"resumed at step {state['step']}")

    prompts = load_prompts(cfg)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "train_log.jsonl").open("a", encoding="utf-8")
    steps = int(cfg["train"]["steps"])
    accum = int(cfg["train"].get("grad_accum", 1))
    fn = step_on_policy if args.mode == "on_policy" else step_supervised

    began = time.monotonic()
    optimiser.zero_grad(set_to_none=True)
    for step in range(state["step"], steps):
        prompt = prompts[step % len(prompts)]
        result = fn(student, teacher, s_tok, prompt, cfg, device)
        if result is None:
            continue
        loss, n_tokens = result
        (loss / accum).backward()
        if (step + 1) % accum == 0:
            gn = torch.nn.utils.clip_grad_norm_(params, float(cfg["train"].get("clip", 1.0)))
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
        else:
            gn = torch.tensor(0.0)
        state["step"] = step + 1
        rec = {"step": step, "mode": args.mode, "loss": float(loss.detach()),
               "tokens": n_tokens, "grad_norm": float(gn),
               "seconds": round(time.monotonic() - began, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[{step + 1}/{steps}] loss {float(loss.detach()):.4f}  tokens {n_tokens}")
        if (step + 1) % int(cfg["train"].get("save_every", 50)) == 0:
            save_checkpoint(out / f"checkpoint-{step + 1}", student, optimiser, state)

    save_checkpoint(out / "final", student, optimiser, state)
    log.close()
    print(f"done: {state['step']} steps in {time.monotonic() - began:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
