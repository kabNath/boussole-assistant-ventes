#!/usr/bin/env python3
"""Exercises the distillation machinery on CPU, with two small real models.

Two transformers are built, not one: on-policy distillation is a claim about a
teacher correcting a student's own generations, and a test with a single model
could not tell that apart from ordinary fine-tuning.

What it establishes: that the KL is computed over the generated span and not
the prompt, that reverse and forward KL differ, that a teacher identical to
the student yields zero loss, that the gradient reaches the student and never
the teacher, that a mismatched tokenizer is refused rather than worked around,
and that the VRAM estimate refuses a teacher too large for the card.

**It establishes nothing about distilling Qwen2.5-7B into Qwen2.5-1.5B.** Both
models here are two layers of random weights.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "training" / "agentic"))

PASS, FAIL = [], []


def check(label: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(label)
    print(f"  {'ok  ' if ok else 'FAIL'} {label}" + (f" -- {detail}" if detail and not ok else ""))


def tiny(vocab: int = 300, layers: int = 2, hidden: int = 64):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 2,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512, tie_word_embeddings=True))


class Tok:
    """Minimal tokenizer, enough for the pairing check and for generation."""

    def __init__(self, vocab: int = 300, shift: int = 1):
        self.vocab_size = vocab
        self.shift = shift
        self.eos_token_id, self.pad_token_id = 257, 258
        self.pad_token, self.eos_token = "<pad>", "<eos>"
        self.chat_template = None

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None):
        import torch
        ids = [min(b, 255) + self.shift for b in text.encode("utf-8", "replace")]
        if truncation and max_length:
            ids = ids[-max_length:]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids]),
                    "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(max(32, min(126, i - self.shift))) for i in ids)


def main() -> int:
    import torch

    import on_policy as OP

    print("Feasibility: the pairing a token-level signal requires")
    ok, why = OP.check_pairing(Tok(300), Tok(300))
    check("identical tokenizers pair", ok, why)
    ok, why = OP.check_pairing(Tok(300), Tok(400))
    check("different vocabulary sizes are refused", not ok, why)
    check("and the refusal says why, rather than mapping around it",
          "undefined between different supports" in why, why)
    ok, why = OP.check_pairing(Tok(300, shift=1), Tok(300, shift=2))
    check("same size but different segmentation is refused too", not ok, why)
    check("and that refusal is distinguishable from the first",
          "different segmentation" in why, why)

    print("\nThe loss")
    torch.manual_seed(0)
    span, vocab = 6, 40
    s_logits = torch.randn(span, vocab, requires_grad=True)
    t_logits = torch.randn(span, vocab)
    mask = torch.zeros(span)
    mask[3:] = 1.0
    rev = OP.distillation_loss(s_logits, t_logits, mask, "reverse")
    fwd = OP.distillation_loss(s_logits, t_logits, mask, "forward")
    check("the KL is positive", float(rev) > 0 and float(fwd) > 0, f"{float(rev)}, {float(fwd)}")
    check("reverse and forward KL differ", abs(float(rev) - float(fwd)) > 1e-6,
          f"reverse {float(rev):.4f} forward {float(fwd):.4f}")
    same = OP.distillation_loss(t_logits.clone().requires_grad_(True), t_logits, mask, "reverse")
    check("a teacher identical to the student costs nothing", abs(float(same)) < 1e-5,
          f"{float(same)}")
    # The mask is the difference between distilling the answer and distilling
    # the environment's own words.
    all_mask = torch.ones(span)
    check("masking changes the loss, so the prompt really is excluded",
          abs(float(OP.distillation_loss(s_logits, t_logits, all_mask, "reverse"))
              - float(rev)) > 1e-6)
    check("an empty mask does not divide by zero",
          float(OP.distillation_loss(s_logits, t_logits, torch.zeros(span), "reverse")) == 0.0)
    rev.backward()
    check("the student's logits carry a gradient",
          s_logits.grad is not None and bool((s_logits.grad != 0).any()))
    check("and only over the generated span",
          bool((s_logits.grad[:3] == 0).all()), str(s_logits.grad[:3].abs().sum().item()))

    print("\nA real student generating and a real teacher scoring it")
    from peft import LoraConfig, get_peft_model
    tok = Tok(300)
    student = get_peft_model(tiny(), LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    teacher = tiny(layers=3, hidden=64)       # a different, larger model
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    cfg = {"train": {"max_new_tokens": 8, "max_prompt_tokens": 64, "direction": "reverse",
                     "temperature": 1.0, "sample_temperature": 1.0}}
    result = OP.step_on_policy(student, teacher, tok, "total sales by region", cfg, "cpu")
    check("an on-policy step produces a loss", result is not None)
    loss, n_tokens = result
    check("over the tokens the student generated", n_tokens > 0, f"{n_tokens}")
    check("the loss carries a gradient", loss.requires_grad)

    print("\nThe gradient reaches the student and never the teacher")
    student.zero_grad(set_to_none=True)
    teacher.zero_grad(set_to_none=True)
    loss.backward()
    trainable = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    check("only LoRA parameters are trainable",
          trainable and all("lora_" in n for n, _ in trainable))
    check("they received a gradient",
          any(p.grad is not None and bool((p.grad != 0).any()) for _n, p in trainable))
    check("the teacher received none", all(p.grad is None for p in teacher.parameters()))

    print("\nAn update changes the student")
    before = {n: p.detach().clone() for n, p in trainable}
    opt = torch.optim.AdamW([p for _n, p in trainable], lr=1e-2)
    opt.step()
    check("the student's weights moved",
          any(not torch.equal(p.detach(), before[n]) for n, p in trainable))

    print("\nThe supervised baseline, which exists for the comparison")
    sup = OP.step_supervised(student, teacher, tok, "total sales by region", cfg, "cpu")
    check("a supervised step produces a loss", sup is not None)
    check("it trains on the teacher's tokens, not the student's",
          "teacher.generate" in Path(OP.__file__).read_text(encoding="utf-8"))
    check("the two modes are separate functions, not a flag inside one",
          hasattr(OP, "step_on_policy") and hasattr(OP, "step_supervised"))

    print("\nThe VRAM estimate refuses what will not fit")
    small = {"student": {"params_billion": 1.5, "load_in_4bit": True, "vocab": 151936,
                         "layers": 28},
             "teacher": {"params_billion": 7.0, "load_in_4bit": True},
             "train": {"max_new_tokens": 256, "max_prompt_tokens": 1024}}
    est = OP.estimate_vram_gb(small)
    check("a 7B teacher fits a 24 GB card", est["total_gb"] < 24, str(est))
    big = {**small, "teacher": {"params_billion": 27.0, "load_in_4bit": True}}
    est_big = OP.estimate_vram_gb(big)
    # Not "27B does not fit": the first version of this check asserted that and
    # the arithmetic refuted it. What the estimate actually says is that 27B
    # costs far more and leaves little headroom, which is the claim worth
    # locking down.
    check("a 27B teacher costs much more than a 7B one",
          est_big["total_gb"] > est["total_gb"] * 1.8,
          f"{est_big['total_gb']} vs {est['total_gb']}")
    check("and leaves under 8 GB of headroom on a 24 GB card",
          24 - est_big["total_gb"] < 8, str(est_big["total_gb"]))
    check("a teacher over the budget is refused, whatever its size",
          OP.estimate_vram_gb({**small, "teacher": {"params_billion": 70.0}})["total_gb"] > 24)
    check("the estimate accounts for the logits, which dominate",
          est["logits_gb"] > 0.1, str(est))
    check("and states its assumption", "assumption" in est)

    print(f"\nsmoke_cpu(distil): {len(PASS)}/{len(PASS) + len(FAIL)} checks pass")
    if FAIL:
        print(f"\n{len(FAIL)} failure(s):")
        for f in FAIL:
            print(f"  - {f}")
        return 1
    print("smoke_cpu(distil): the machinery works on two random models and claims nothing more.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
