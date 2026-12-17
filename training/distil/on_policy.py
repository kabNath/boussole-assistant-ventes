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
import format as FMT  # noqa: E402


# ------------------------------------------------------------- feasibility

def vocab_of(tokenizer) -> int:
    return len(tokenizer) if hasattr(tokenizer, "__len__") else tokenizer.vocab_size


def output_dim(model) -> int:
    """The model's actual output width, which is not the tokenizer's length.

    This distinction is the whole reason the first version of the pairing
    check was wrong. Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct share one
    tokenizer, so comparing `len(tokenizer)` says they agree -- and their
    output heads are 151,936 and 152,064 wide. Both are padded past the last
    real token for alignment, by different amounts. A KL computed over the raw
    logits compares tensors of different width: at best it raises, at worst a
    broadcast quietly pairs token i of one with token i of the other past the
    point where that correspondence holds.
    """
    for attr in ("lm_head", "get_output_embeddings"):
        head = getattr(model, attr, None)
        if callable(head) and attr == "get_output_embeddings":
            head = head()
        if head is not None and hasattr(head, "out_features"):
            return int(head.out_features)
        if head is not None and hasattr(head, "weight"):
            return int(head.weight.shape[0])
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "vocab_size", None):
        return int(cfg.vocab_size)
    raise ValueError("cannot determine the model's output width")


def common_support(student_tok, student_dim: int, teacher_dim: int) -> int:
    """How many leading logits the two models can be compared over.

    The tokenizer's length is the number of tokens that mean anything; every
    position past it is padding whose weights were never trained toward a
    symbol. So the comparable support is the tokenizer's length, bounded by
    whichever head is narrower -- never the wider head, and never the
    difference split between them.
    """
    return min(vocab_of(student_tok), student_dim, teacher_dim)


def align_logits(student_logits, teacher_logits, n_valid: int):
    """Both tensors cut to the shared support, so the KL is over one alphabet.

    Cutting and then taking log_softmax renormalises each distribution over
    the support that remains, which is the correct handling: the alternative,
    normalising over the full head and then cutting, leaves two distributions
    that no longer sum to one and a divergence that is not one.
    """
    return student_logits[..., :n_valid], teacher_logits[..., :n_valid]


def mass_outside_support(teacher_logits, n_valid: int) -> float:
    """How much probability the teacher put where the student cannot follow.

    Truncating to the shared support discards this mass, and renormalising
    redistributes it. If it is tiny the alignment costs nothing; if it is not,
    the KL is being computed against a reshaped teacher and that has to be
    known rather than discovered later. Reported, never silently accepted.
    """
    import torch
    if teacher_logits.shape[-1] <= n_valid:
        return 0.0
    probs = torch.softmax(teacher_logits.float(), dim=-1)
    return float(probs[..., n_valid:].sum(-1).mean())


def identical_token_ids(student_tok, teacher_tok, sample_special: bool = True
                        ) -> tuple[bool, str]:
    """Every id maps to the same string in both, and the special ids agree.

    Checked exhaustively rather than by sampling: the vocabularies are around
    150,000 entries, decoding them takes a second, and a single id that means
    one thing to the student and another to the teacher silently corrupts the
    KL at exactly the position where it differs.

    Special tokens are checked separately and by name. They are the ones most
    likely to differ between releases of the same family -- a chat template
    adding a role marker, say -- and the ones whose disagreement does the most
    damage, because they appear in every sequence.
    """
    sv, tv = vocab_of(student_tok), vocab_of(teacher_tok)
    if sv != tv:
        return False, f"vocabulary sizes differ: {sv} against {tv}"

    s_vocab = student_tok.get_vocab() if hasattr(student_tok, "get_vocab") else None
    t_vocab = teacher_tok.get_vocab() if hasattr(teacher_tok, "get_vocab") else None
    if s_vocab is not None and t_vocab is not None:
        if s_vocab != t_vocab:
            only_s = set(s_vocab) - set(t_vocab)
            only_t = set(t_vocab) - set(s_vocab)
            moved = [k for k in (set(s_vocab) & set(t_vocab))
                     if s_vocab[k] != t_vocab[k]]
            return False, (
                f"the token-to-id maps differ: {len(only_s)} token(s) only in the "
                f"student, {len(only_t)} only in the teacher, {len(moved)} at different "
                f"ids. Examples: {sorted(moved)[:5] or sorted(only_s | only_t)[:5]}. "
                f"A KL indexed by id would compare different symbols.")
    else:
        # No vocabulary mapping available: fall back to decoding every id.
        for i in range(min(sv, tv)):
            if student_tok.decode([i]) != teacher_tok.decode([i]):
                return False, (f"id {i} decodes to "
                               f"{student_tok.decode([i])!r} for the student and "
                               f"{teacher_tok.decode([i])!r} for the teacher")

    if sample_special:
        names = ("pad_token", "eos_token", "bos_token", "unk_token", "sep_token",
                 "cls_token", "mask_token")
        for name in names:
            s_tokv, t_tokv = getattr(student_tok, name, None), getattr(teacher_tok, name, None)
            s_id = getattr(student_tok, f"{name}_id", None)
            t_id = getattr(teacher_tok, f"{name}_id", None)
            if (s_tokv, s_id) != (t_tokv, t_id):
                return False, (f"{name} differs: student {s_tokv!r}/{s_id} against "
                               f"teacher {t_tokv!r}/{t_id}. Special tokens appear in every "
                               f"sequence, so a disagreement here affects every position.")
        s_extra = set(getattr(student_tok, "additional_special_tokens", []) or [])
        t_extra = set(getattr(teacher_tok, "additional_special_tokens", []) or [])
        if s_extra != t_extra:
            return False, (f"the additional special tokens differ: only in the student "
                           f"{sorted(s_extra - t_extra)[:5]}, only in the teacher "
                           f"{sorted(t_extra - s_extra)[:5]}")
    return True, f"all {sv} token ids and every special token agree"


def check_pairing(student_tok, teacher_tok, student_model=None, teacher_model=None
                  ) -> tuple[bool, str]:
    """Whether a token-level signal between these two is even defined.

    Checks three things, in order of how quietly they fail: that the
    tokenizers define the same symbols, that they segment text identically,
    and -- the one the first version missed -- what width each MODEL actually
    emits.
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

    # Equal size and equal segmentation on a handful of probes still leaves
    # room for two vocabularies that assign DIFFERENT ids to the same string
    # somewhere the probes do not reach. The KL indexes by id, so one
    # disagreement anywhere in the range is enough to make the comparison
    # wrong, and nothing would report it. The whole mapping is checked.
    same, why = identical_token_ids(student_tok, teacher_tok)
    if not same:
        return False, why
    if student_model is None or teacher_model is None:
        return True, (f"tokenizers agree, vocabulary {sv}. The models' output widths were "
                      f"NOT checked -- pass both models to check that.")

    sd, td = output_dim(student_model), output_dim(teacher_model)
    n_valid = common_support(student_tok, sd, td)
    if n_valid < sv * 0.98:
        return False, (f"the shared support is only {n_valid} of {sv} tokens: one of these "
                       f"heads is narrower than the tokenizer it was trained with, which "
                       f"is not a padding difference.")
    detail = (f"tokenizers agree, vocabulary {sv}; output widths student {sd}, "
              f"teacher {td}; comparing the leading {n_valid} logits")
    if sd != td:
        detail += (f". The {abs(sd - td)}-column difference is head padding past the last "
                   f"real token, not extra vocabulary, so it is cut from both sides rather "
                   f"than mapped")
    return True, detail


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


# ------------------------------------------------- is the teacher any good?

def teacher_is_worth_distilling(teacher_report: str | Path, student_report: str | Path,
                                margin_points: float = 5.0,
                                expect_quantisation: str | None = None
                                ) -> tuple[bool, str, dict]:
    """Refuses to distil from a teacher that does not beat the student.

    This gate exists because the assumption it tests turned out false here. On
    122 validation items, Qwen2.5-7B with no fine-tuning scored 19.67% SQL
    accuracy; the fine-tuned 1.5B student scored 67.21%. Distilling the
    student towards that teacher would teach it to be worse, and every
    mechanical check in this file -- tokenizers, supports, gradients, memory
    -- would have passed while it happened. "Bigger model, better teacher" is
    a hypothesis, and on a task the student was fine-tuned for and the teacher
    was not, it is usually wrong.

    The comparison is paired on the items both answered, and the margin has to
    clear `margin_points` AND be significant. A teacher that is better but not
    measurably so is not worth the cost of holding it in memory.
    """
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "training" / "eval"))
    import evaluate as EV

    t = json.loads(Path(teacher_report).read_text(encoding="utf-8"))
    st = json.loads(Path(student_report).read_text(encoding="utf-8"))

    # The teacher must have been measured in the precision the distillation
    # will hold it in. A BF16 figure describes a different model from the NF4
    # one that goes in the loop, and gating on it would gate on something
    # that does not run.
    if expect_quantisation:
        got = t.get("quantisation")
        if got is None:
            return False, (f"the teacher report does not record the precision it was "
                           f"measured in. Re-measure with "
                           f"--quantisation {expect_quantisation}; a figure from an "
                           f"unknown precision cannot gate a run."), {}
        if got != expect_quantisation:
            return False, (f"the teacher was measured as {got} but the distillation holds "
                           f"it as {expect_quantisation}. Quantisation costs accuracy, and "
                           f"how much is a measurement: re-measure with "
                           f"--quantisation {expect_quantisation}."), {}
    tp = {x["id"]: bool(x.get("sql_correct")) for x in t["per_item"]
          if x.get("sql_correct") is not None}
    sp = {x["id"]: bool(x.get("sql_correct")) for x in st["per_item"]
          if x.get("sql_correct") is not None}
    common = sorted(set(tp) & set(sp))
    if not common:
        return False, "the two reports share no items, so nothing can be compared", {}
    t_rate = sum(tp[i] for i in common) / len(common)
    s_rate = sum(sp[i] for i in common) / len(common)
    teacher_only = sum(1 for i in common if tp[i] and not sp[i])
    student_only = sum(1 for i in common if sp[i] and not tp[i])
    pv = EV.mcnemar_exact(teacher_only, student_only)
    lo, hi = EV.diff_ci(teacher_only, student_only, len(common))
    gap = 100 * (t_rate - s_rate)
    facts = {"items": len(common),
             "teacher_accuracy": round(t_rate, 4), "student_accuracy": round(s_rate, 4),
             "gap_points": round(gap, 2),
             "discordant": {"teacher_only": teacher_only, "student_only": student_only},
             "p_exact": pv, "ci95_points": [round(100 * lo, 1), round(100 * hi, 1)],
             "teacher_report": str(teacher_report), "student_report": str(student_report),
             "teacher_quantisation": t.get("quantisation"),
             "student_quantisation": st.get("quantisation")}
    if gap < margin_points:
        return False, (f"the teacher scores {100*t_rate:.2f}% and the student "
                       f"{100*s_rate:.2f}% on {len(common)} shared items -- a gap of "
                       f"{gap:+.2f} points, under the {margin_points:.0f} required. "
                       f"Distilling towards it would teach the student to be worse."), facts
    if pv >= 0.05:
        return False, (f"the teacher leads by {gap:+.2f} points but the paired test cannot "
                       f"establish it (p = {pv:.3f}, 95% CI [{100*lo:+.1f}, {100*hi:+.1f}] "
                       f"points on {teacher_only}/{student_only} discordant pairs). An "
                       f"unmeasured advantage does not justify holding a second model in "
                       f"memory."), facts
    return True, (f"the teacher leads by {gap:+.2f} points, p = {pv:.4f}, 95% CI "
                  f"[{100*lo:+.1f}, {100*hi:+.1f}] on {len(common)} shared items"), facts


# ---------------------------------------------------------------- the loss

def distillation_loss(student_logits, teacher_logits, mask, direction: str = "reverse",
                      temperature: float = 1.0, n_valid: int | None = None):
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
    # Cut to the shared support BEFORE the softmax, so each distribution is
    # normalised over the alphabet it is actually compared on. Normalising
    # first and cutting afterwards leaves two vectors that no longer sum to
    # one, and a divergence between them is not a divergence.
    if n_valid is None:
        n_valid = min(student_logits.shape[-1], teacher_logits.shape[-1])
    student_logits, teacher_logits = align_logits(student_logits, teacher_logits, n_valid)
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

    # `adapter_from` is honoured here, for the teacher as well as the student.
    #
    # Only `student.adapter_from` was ever read, so a config naming a
    # specialised teacher adapter was silently ignored and the BASE teacher
    # used instead. That is the worst shape a defect can take here: the run
    # would have succeeded, the logs would have named the fine-tuned teacher,
    # and the distillation would have been from a model scoring 21.31%
    # instead of 88.52%. Nothing would have reported it.
    adapter = spec.get("adapter_from")
    if adapter and not trainable:
        from peft import PeftModel
        src = Path(adapter)
        if not src.is_dir():
            raise SystemExit(f"adapter_from does not exist: {src}")
        model = PeftModel.from_pretrained(model, str(src))
        print(f"  {model_id}: adapter {src}, rank {model.peft_config['default'].r}")
    if not trainable:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model, tok


def as_served(tok, prompt: str) -> str:
    """The prompt as the model is actually prompted at evaluation time.

    `evaluate.py` wraps the stored prompt in a chat template with
    `format.SYSTEM` as the system message. Generation here did not, so the
    student was sampled from a prompt shaped differently from the one it is
    measured on -- and on-policy distillation is defined over the student's
    own distribution, so sampling from the wrong prompt corrects the wrong
    behaviour.

    Worth recording, because it is larger than this function: SFT trains on
    the RAW `prompt + completion`, with no template and no system message at
    all. Training and evaluation therefore already disagree. Changing
    training would invalidate every adapter measured so far, so it is not
    changed here; this aligns generation with EVALUATION, which is what the
    reported numbers describe. The divergence is written up rather than
    quietly closed.
    """
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "system", "content": FMT.SYSTEM},
             {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
    return f"{FMT.SYSTEM}\n\n{prompt}"


def generate_on_policy(student, tok, prompt: str, cfg: dict, device: str):
    """The student's own continuation, which is what distinguishes this method."""
    prompt = as_served(tok, prompt)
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


def step_on_policy(student, teacher, tok, prompt: str, cfg: dict, device: str,
                   n_valid: int | None = None):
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
                             temperature=cfg["train"].get("temperature", 1.0),
                             n_valid=n_valid)
    discarded = 0.0
    if n_valid is not None:
        with torch.no_grad():
            discarded = mass_outside_support(t_logits[mask.bool()], n_valid)
    return loss, int(mask.sum().item()), discarded


def step_supervised(student, teacher, tok, prompt: str, cfg: dict, device: str,
                    n_valid: int | None = None):
    # The same wrapping as the on-policy path, so the only difference between
    # the two modes is which model generates -- not how the prompt is built.
    """The baseline: cross-entropy on text the TEACHER generated.

    Kept so the on-policy result has something to be compared against. The
    student never sees its own mistakes here, which is the whole difference.
    """
    enc = tok(as_served(tok, prompt), return_tensors="pt", truncation=True,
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
    # No support question here: cross-entropy indexes the target token, it does
    # not compare two distributions. Returned as 0.0 so both modes have one
    # shape and the caller needs no branch.
    return loss, int((labels != -100).sum().item()), 0.0


def save_checkpoint(path: Path, model, optimiser, state: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path / "adapter"))
    torch.save({"optimiser": optimiser.state_dict(), "state": state},
               path / "trainer_state.pt")
    (path / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_prompts(cfg: dict) -> list[str]:
    """The prompts the SFT run was trained on, read rather than rebuilt.

    The stored `prompt` field is exactly what `format.to_example` produced
    when the dataset was built, so reading it is what keeps SFT, distillation
    and evaluation on one format. Rebuilding would be a second implementation
    of the same thing and a place for them to drift.

    The previous fallback called `FMT.to_example(rec)` with one argument when
    `to_example` takes two, so it would have raised rather than rebuilt
    anything. It never fired, because the SFT dataset stores its prompts --
    which made it a landmine rather than a bug. A record without a prompt is
    now a stated error.
    """
    data = ROOT / cfg["data"]["dir"] / f"{cfg['data'].get('split', 'train')}.jsonl"
    prompts, missing = [], 0
    for line in data.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        prompt = rec.get("prompt")
        if not prompt:
            missing += 1
            continue
        prompts.append(prompt)
    if missing:
        raise SystemExit(
            f"{missing} record(s) in {data} carry no `prompt` field. Distillation must use "
            f"the same prompts the policy was trained and is evaluated on; rebuild the "
            f"dataset with training/sft/prepare.py rather than reconstructing them here.")
    if not prompts:
        raise SystemExit(f"no prompts in {data}; run training/sft/prepare.py")
    return prompts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["on_policy", "supervised"], default="on_policy")
    ap.add_argument("--dry-run", action="store_true",
                    help="check feasibility and the VRAM estimate; load no weights")
    ap.add_argument("--resume")
    ap.add_argument("--ignore-teacher-quality", action="store_true",
                    help="distil even when the teacher does not measurably beat the "
                         "student. Recorded in the run log, because a result produced "
                         "this way has to say so.")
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

    # The teacher's measured quality, before anything is loaded. The verdict
    # travels into the run summary: a reader of the adapter directory must be
    # able to see that the gate refused and was overridden, without having the
    # run log beside them.
    quality_verdict = {"checked": False, "reason": "no gate configured"}
    gate = cfg["teacher"].get("quality_gate") or {}
    t_rep, s_rep = gate.get("teacher_report"), gate.get("student_report")
    if t_rep and s_rep and Path(t_rep).is_file() and Path(s_rep).is_file():
        good, why, facts = teacher_is_worth_distilling(
            t_rep, s_rep, float(gate.get("margin_points", 5.0)),
            expect_quantisation=("nf4" if cfg["teacher"].get("load_in_4bit") else "bf16"))
        quality_verdict = {"checked": True, "passed": bool(good), "why": why,
                           "facts": facts}
        print(f"\nteacher quality: {why}")
        if not good and not args.ignore_teacher_quality:
            print("\nrefusing to distil. Pass --ignore-teacher-quality to override, and "
                  "say in the write-up that you did.", file=sys.stderr)
            return 1
    elif t_rep or s_rep:
        # A gate that a missing file defeats is not a gate. The config NAMES
        # the reports, so their absence is an unmeasured teacher, not an
        # unguarded one -- and that refuses like any other failure, through
        # the same explicit override. Deleting a report used to turn the
        # check into a printed warning that a main run walked straight past.
        quality_verdict = {"checked": False, "passed": False,
                           "reason": f"a report is missing: {t_rep} or {s_rep}"}
        print(f"\nteacher quality: NOT CHECKED -- {t_rep} or {s_rep} is missing. "
              f"Measure the teacher on the validation split first; a larger model is "
              f"not automatically a better teacher, and here the 7B base scored 19.67% "
              f"against the 1.5B student's 67.21%.", file=sys.stderr)
        if not args.ignore_teacher_quality:
            print("\nrefusing to distil towards an unmeasured teacher. Measure it, or "
                  "pass --ignore-teacher-quality and say in the write-up that you did.",
                  file=sys.stderr)
            return 1
    else:
        print("\nteacher quality: no gate configured. Set teacher.quality_gate so this "
              "run cannot distil towards a worse model unnoticed.")

    if args.dry_run:
        print(f"\ndry run: nothing was loaded and nothing was trained "
              f"(mode {args.mode}, teacher {cfg['teacher']['id']})")
        return 0

    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    student, s_tok = load_model(cfg["student"], device, trainable=True)
    teacher, t_tok = load_model(cfg["teacher"], device, trainable=False)

    # The pairing check now sees the MODELS, not only the tokenizers: these
    # two share a tokenizer and emit heads of different width.
    ok, why = check_pairing(s_tok, t_tok, student, teacher)
    print(f"\npairing: {why}")
    if not ok:
        return 1
    n_valid = common_support(s_tok, output_dim(student), output_dim(teacher))

    # A quantised base has to be prepared before an adapter is trained over
    # it: without it the inputs do not require grad under gradient
    # checkpointing and the backward pass produces no adapter gradient at all,
    # silently. This is the same defect the SFT patch fixed.
    if cfg["student"].get("load_in_4bit"):
        student = prepare_model_for_kbit_training(
            student, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})

    adapter_from = cfg["student"].get("adapter_from")
    if adapter_from:
        # from_pretrained, not get_peft_model followed by load_adapter. The
        # second form attaches a NEW adapter at this config's rank and then
        # loads weights into it, so a rank-32 adapter arriving at a rank-16
        # config is silently discarded -- the defect found in the GRPO trainer
        # and again in the SFT trainer. Here the rank comes from the saved
        # adapter and this config's `lora.r` is ignored.
        src = Path(adapter_from)
        if not src.is_dir():
            raise SystemExit(f"student.adapter_from does not exist: {src}. Distillation "
                             f"starts from a trained policy; train it first.")
        student = PeftModel.from_pretrained(student, str(src), is_trainable=True)
        saved_rank = student.peft_config["default"].r
        print(f"student adapter: {src}, rank {saved_rank}")
        if saved_rank != cfg["lora"]["r"]:
            print(f"  (this config says rank {cfg['lora']['r']}; the saved rank wins, "
                  f"because changing it would mean discarding the adapter)")
    else:
        lora = cfg["lora"]
        student = get_peft_model(student, LoraConfig(
            r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora.get("dropout", 0.05),
            target_modules=lora["targets"], task_type="CAUSAL_LM"))

    # A 4-bit model is already placed by its quantisation config; moving it
    # raises.
    if not getattr(student, "is_loaded_in_4bit", False):
        student.to(device)
    if not getattr(teacher, "is_loaded_in_4bit", False):
        teacher.to(device)
    student.config.use_cache = False

    params = [p for p in student.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params):,}")
    if not params:
        raise SystemExit("no trainable parameters: the adapter did not attach")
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
    # Both modes must traverse the same prompts in the same order, or the
    # comparison between them is partly a comparison between two samples of
    # the data. The seed comes from the config, not from the mode.
    import random as _random
    _random.Random(int(cfg["train"].get("seed", 20261216))).shuffle(prompts)
    # The mode is part of the path, not a suffix on one file inside it.
    #
    # Both modes wrote `final/adapter` under the same `output_dir`, so running
    # supervised and then on-policy left one adapter where two should have
    # been: the second overwrote the first, and a comparison between them was
    # a comparison of the second with itself. Only the summary carried the
    # mode, which made the collision invisible in the file listing.
    out = Path(cfg["output_dir"]) / args.mode
    if (out / "final" / "adapter").is_dir() and not args.resume:
        raise SystemExit(
            f"{out / 'final' / 'adapter'} already exists. This run would overwrite a "
            f"trained adapter. Move it aside, point output_dir elsewhere, or pass "
            f"--resume to continue it.")
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "train_log.jsonl").open("a", encoding="utf-8")
    steps = int(cfg["train"]["steps"])
    accum = int(cfg["train"].get("grad_accum", 1))
    fn = step_on_policy if args.mode == "on_policy" else step_supervised

    # What each mode costs, so "on-policy is better" can be weighed against
    # what it took. Generation differs between them -- the student generates
    # in one, the teacher in the other -- so tokens and seconds are not
    # expected to match, and that is the point of recording them.
    spend = {"tokens": 0, "forward_passes": 0, "updates": 0}
    began = time.monotonic()
    optimiser.zero_grad(set_to_none=True)
    for step in range(state["step"], steps):
        prompt = prompts[step % len(prompts)]
        result = fn(student, teacher, s_tok, prompt, cfg, device, n_valid)
        if result is None:
            continue
        loss, n_tokens, discarded = result
        (loss / accum).backward()
        if (step + 1) % accum == 0:
            gn = torch.nn.utils.clip_grad_norm_(params, float(cfg["train"].get("clip", 1.0)))
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
        else:
            gn = torch.tensor(0.0)
        state["step"] = step + 1
        spend["tokens"] += n_tokens
        # On-policy: one student generation, one student forward, one teacher
        # forward. Supervised: one teacher generation, one student forward.
        spend["forward_passes"] += 3 if args.mode == "on_policy" else 2
        spend["updates"] += 1 if (step + 1) % accum == 0 else 0
        rec = {"step": step, "mode": args.mode, "loss": float(loss.detach()),
               "tokens": n_tokens, "grad_norm": float(gn),
               # How much teacher probability the support cut discarded. Small
               # means the alignment is free; large means the KL is against a
               # reshaped teacher, and that belongs in the record.
               "teacher_mass_outside_support": round(discarded, 6),
               "ignored_teacher_quality": bool(args.ignore_teacher_quality),
               "seconds": round(time.monotonic() - began, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[{step + 1}/{steps}] loss {float(loss.detach()):.4f}  tokens {n_tokens}")
        if (step + 1) % int(cfg["train"].get("save_every", 50)) == 0:
            save_checkpoint(out / f"checkpoint-{step + 1}", student, optimiser, state)

    save_checkpoint(out / "final", student, optimiser, state)
    elapsed = time.monotonic() - began
    summary = {"mode": args.mode, "steps": state["step"], "seconds": round(elapsed, 1),
               "spend": spend, "n_valid_support": n_valid,
               "teacher": cfg["teacher"]["id"],
               # Which teacher, not just which family. The summary recorded the
               # student's adapter and only the teacher's base id, so a run
               # distilling from the BASE 7B (21.31%) and one distilling from
               # the specialised 7B (88.52%) wrote byte-identical summaries.
               # The distinction is the whole experiment, and it was legible
               # only in the run log.
               "teacher_adapter": cfg["teacher"].get("adapter_from"),
               "student_adapter": adapter_from,
               "ignored_teacher_quality": bool(args.ignore_teacher_quality),
               "quality_gate": quality_verdict,
               "prompt_order_seed": int(cfg["train"].get("seed", 20261216)),
               "comparable_with": ("the other mode run from this same config and seed: "
                                   "same prompts, same order, same step count. Tokens and "
                                   "forward passes differ by construction and are recorded "
                                   "rather than matched.")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                      encoding="utf-8")
    log.close()
    print(f"done: {state['step']} steps in {elapsed:.0f}s")
    print(f"  spend: {spend}")
    print(f"  summary written to {out / 'summary.json'}")
    print(f"  adapter at {out / 'final' / 'adapter'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
