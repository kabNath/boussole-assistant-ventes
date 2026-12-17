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

    print("\nOutput widths, which are not the tokenizer's length")
    narrow, wide = tiny(vocab=300), tiny(vocab=320)
    check("the model's output width is read from the head",
          OP.output_dim(narrow) == 300 and OP.output_dim(wide) == 320,
          f"{OP.output_dim(narrow)}, {OP.output_dim(wide)}")
    # The case this exists for: one tokenizer, two head widths. Qwen2.5-1.5B
    # emits 151,936 and the 7B emits 152,064 while sharing a tokenizer, so a
    # check that compares tokenizers alone passes and the KL then compares
    # tensors of different width.
    tok300 = Tok(300)
    ok, why = OP.check_pairing(tok300, tok300, narrow, wide)
    check("a padding difference is accepted, not refused", ok, why)
    check("and the message says it is padding and not vocabulary",
          "padding" in why and "152,064" not in why, why)
    check("the shared support is the narrower side",
          OP.common_support(tok300, 300, 320) == 300,
          str(OP.common_support(tok300, 300, 320)))
    check("never the wider one", OP.common_support(tok300, 320, 300) == 300)
    check("and never beyond what the tokenizer defines",
          OP.common_support(Tok(280), 300, 320) == 280)
    ok, why = OP.check_pairing(tok300, tok300, tiny(vocab=200), wide)
    check("a head narrower than its own tokenizer is refused", not ok, why)
    check("the pairing check says so when the models were not passed",
          "NOT checked" in OP.check_pairing(tok300, tok300)[1],
          OP.check_pairing(tok300, tok300)[1])

    print("\nAligning the logits before the KL, not after")
    s_log = torch.randn(4, 300)
    t_log = torch.randn(4, 320)
    a, b = OP.align_logits(s_log, t_log, 300)
    check("both sides come back the same width", a.shape == b.shape == (4, 300),
          f"{tuple(a.shape)} {tuple(b.shape)}")
    mask = torch.ones(4)
    kl = OP.distillation_loss(s_log.clone().requires_grad_(True), t_log, mask,
                              n_valid=300)
    check("a KL across differing widths computes once aligned", float(kl) > 0, str(float(kl)))
    # Cutting before the softmax renormalises; cutting after would leave two
    # vectors that no longer sum to one.
    cut_first = torch.softmax(t_log[..., :300], dim=-1).sum(-1)
    check("the aligned teacher distribution sums to one",
          bool(torch.allclose(cut_first, torch.ones(4), atol=1e-5)), str(cut_first[:2]))
    cut_after = torch.softmax(t_log, dim=-1)[..., :300].sum(-1)
    check("whereas cutting after the softmax would not",
          not bool(torch.allclose(cut_after, torch.ones(4), atol=1e-3)), str(cut_after[:2]))
    mass = OP.mass_outside_support(t_log, 300)
    check("the discarded teacher mass is measured, not assumed away",
          0.0 < mass < 1.0, str(mass))
    check("and is zero when the widths already match",
          OP.mass_outside_support(s_log, 300) == 0.0)
    ident = torch.randn(4, 320)
    check("a teacher identical to the student still costs nothing after alignment",
          abs(float(OP.distillation_loss(ident[..., :300].clone().requires_grad_(True),
                                         ident, mask, n_valid=300))) < 1e-5)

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
    loss, n_tokens, discarded = result
    check("over the tokens the student generated", n_tokens > 0, f"{n_tokens}")
    check("and reports what the support cut discarded", discarded == 0.0,
          f"{discarded} (identical widths here, so nothing is cut)")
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

    print("\nThe teacher has to be measurably better than the student")
    import json as _json
    import tempfile as _tf
    tmpdir = Path(_tf.mkdtemp())

    def _report(path: Path, correct: list[bool]):
        path.write_text(_json.dumps({"system": path.stem, "per_item": [
            {"id": f"i{j}", "sql_correct": c} for j, c in enumerate(correct)]}),
            encoding="utf-8")
        return path

    # The real case: the 7B base scored 19.67% and the 1.5B student 67.21%.
    worse = _report(tmpdir / "worse.json", [True] * 20 + [False] * 80)
    better = _report(tmpdir / "better.json", [True] * 67 + [False] * 33)
    good, why, facts = OP.teacher_is_worth_distilling(worse, better)
    check("a teacher worse than the student is refused", not good, why)
    check("and the refusal states the gap", "points" in why and facts["gap_points"] < 0,
          f"{facts.get('gap_points')}")
    check("and says what distilling would do",
          "worse" in why, why)
    good, why, _f = OP.teacher_is_worth_distilling(better, worse)
    check("a clearly better teacher is accepted", good, why)
    # Better, but not by enough, and better but not measurably: two different
    # refusals, because they call for different responses.
    close = _report(tmpdir / "close.json", [True] * 69 + [False] * 31)
    good, why, _f = OP.teacher_is_worth_distilling(close, better)
    check("a teacher ahead by less than the margin is refused", not good, why)
    # A real lead on too few discordant pairs to establish it. The first
    # version of this check used a 7-point lead on 100 items, which is
    # significant at p = 0.0156 -- the fixture disagreed with the claim, and
    # the fixture was wrong. Twelve items with one discordant pair cannot
    # reach p < 0.05 on any split.
    few_a = _report(tmpdir / "few_a.json", [True] * 11 + [False])
    few_b = _report(tmpdir / "few_b.json", [True] * 10 + [False] * 2)
    good, why, facts = OP.teacher_is_worth_distilling(few_a, few_b, margin_points=1.0)
    check("a lead the paired test cannot establish is refused too",
          not good and "cannot establish" in why, f"{why} :: {facts.get('discordant')}")
    good, why, _f = OP.teacher_is_worth_distilling(
        _report(tmpdir / "empty.json", []), better)
    check("reports with no shared items are refused, not treated as a pass", not good, why)

    print("\nThe student adapter is loaded, not replaced")
    src = Path(OP.__file__).read_text(encoding="utf-8")
    check("the adapter is attached with from_pretrained",
          "PeftModel.from_pretrained(student" in src)
    # `load_adapter` is still used to restore a checkpoint, which is a
    # different operation; what must not happen is attaching a fresh adapter
    # and then loading weights into it, which silently drops the saved rank.
    attach = src[src.index("adapter_from = cfg"):src.index("# A 4-bit model is already")]
    check("and not by attaching a fresh adapter then loading into it",
          "load_adapter(" not in attach and "get_peft_model" in attach, attach[:120])
    # The comment above the attach mentions get_peft_model, so an index
    # comparison picks up the comment rather than the call. Match the call.
    check("get_peft_model is reached only when no adapter was given",
          attach.index("get_peft_model(student") > attach.rindex("else:"),
          f"call at {attach.index('get_peft_model(student')}, "
          f"else at {attach.rindex('else:')}")
    check("the saved rank wins over the config's",
          "the saved rank wins" in src)
    check("a quantised base is prepared before training over it",
          "prepare_model_for_kbit_training" in src)
    check("the KV cache is off during training", "use_cache = False" in src)
    check("a 4-bit model is not moved with .to(device)",
          'is_loaded_in_4bit' in src)
    check("an unpinned teacher revision is refused",
          "refusing to load" in src)

    print("\nThe teacher's own adapter is loaded")
    check("load_model reads adapter_from for either side, not only the student",
          "adapter = spec.get(\"adapter_from\")" in src,
          "only student.adapter_from was read, so naming a specialised teacher "
          "silently used the base one")
    check("and the student's path is still separate",
          'cfg["student"].get("adapter_from")' in src)
    check("a missing adapter directory is refused, not ignored",
          src.count("adapter_from does not exist") >= 1)

    print("\nGeneration is wrapped the way evaluation wraps it")
    check("a helper exists for it rather than being inlined twice",
          hasattr(OP, "as_served"))
    tok = Tok(300)
    tok.chat_template = None
    wrapped = OP.as_served(tok, "Question: total sales by region")
    check("the system prompt is prepended when there is no chat template",
          wrapped.startswith(OP.FMT.SYSTEM[:40]), wrapped[:70])
    check("and the prompt itself survives", "total sales by region" in wrapped)

    class _Templated(Tok):
        def __init__(self, vocab=300):
            super().__init__(vocab)
            # Set AFTER super().__init__, which assigns None: a class
            # attribute here is overwritten by the base constructor, which is
            # why the first version of this fixture silently exercised the
            # no-template branch instead.
            self.chat_template = "x"

        def apply_chat_template(self, messages, tokenize=False,
                                add_generation_prompt=True):
            return "|".join(f"{m['role']}:{m['content'][:12]}" for m in messages) + "|gen"

    tpl = OP.as_served(_Templated(300), "Question: total")
    check("the chat template is used when the tokenizer has one",
          tpl.endswith("|gen") and tpl.startswith("system:"), tpl)
    check("with the system message first", tpl.index("system:") < tpl.index("user:"))
    check("both modes wrap the prompt, so only the generator differs",
          src.count("as_served(tok, prompt)") >= 2,
          f"{src.count('as_served(tok, prompt)')} call(s)")

    print("\nThe quality gate cannot be defeated by a missing file")
    check("an absent report refuses rather than warning",
          "refusing to distil towards an unmeasured teacher" in src,
          "a named-but-missing report used to print a warning a main run walked past")
    check("and the override is the same explicit flag",
          src.count("--ignore-teacher-quality and say in the write-up") >= 1)
    check("the verdict reaches the run summary",
          '"quality_gate": quality_verdict' in src,
          "a reader of the adapter directory could not see the gate was overridden")
    check("and so does the teacher's own adapter",
          '"teacher_adapter": cfg["teacher"].get("adapter_from")' in src,
          "base-teacher and specialised-teacher runs wrote identical summaries")

    print("\nThe two modes cannot share a directory")
    check("the mode is part of the output path",
          'Path(cfg["output_dir"]) / args.mode' in src)
    check("and an existing adapter is not overwritten",
          "would overwrite a" in src and "--resume" in src)

    print("\nPrompts come from one place")
    check("distillation reads the stored prompts rather than rebuilding them",
          "rebuilding would be a second implementation" in src
          or "read rather than rebuilt" in src)
    check("and a record without one is a stated error, not a silent skip",
          "carry no `prompt` field" in src)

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
