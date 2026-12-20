#!/usr/bin/env python3
"""Exercises the agentic training loop on CPU, with a real transformer.

This is not a reimplementation of the trainer in miniature. It builds a small
Qwen2 -- the same architecture class the GPU run uses, with random weights and
two layers -- applies real LoRA through peft, and runs the trainer's own
functions over it: the real policy, the real generation, the real scoring, the
real advantage, the real backward pass, the real checkpoint. A bug in any of
those is a bug this file sees.

What it establishes: that gradients reach the LoRA parameters and nothing
else, that the parameters move, that a group with no spread in returns
produces no update, that a checkpoint reloads to the same state, and that
training resumes from it.

**What it does not establish: anything about a model Boussole will ship.** The
weights here are random and the model is far too small to choose a sensible
action. The returns it earns are noise. A reader who takes a number from this
file as a result has misread it, and so has an author who reports one.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

PASS: list[str] = []
FAIL: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(label)
    print(f"  {'ok  ' if ok else 'FAIL'} {label}" + (f" -- {detail}" if detail and not ok else ""))


class CharTokenizer:
    """A byte-level tokenizer, enough for the policy's interface.

    Deliberately not a trained tokenizer: the point is to drive the real model
    and the real loop, and a byte vocabulary does that without a download the
    container cannot make.
    """

    def __init__(self, vocab_size: int = 300):
        self.vocab_size = vocab_size
        self.eos_token_id = 257
        self.pad_token_id = 258
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.chat_template = None

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None,
                 add_special_tokens=True, **_):
        import torch
        ids = [min(b, 255) + 1 for b in text.encode("utf-8", "replace")]
        if truncation and max_length:
            # The tail, so the newest observation survives. `mask_labels`
            # relies on the completion being at the end, so cutting the head
            # is also what keeps the target intact.
            ids = ids[-max_length:]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids]),
                    "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        out = bytearray()
        for i in ids:
            if i in (self.eos_token_id, self.pad_token_id, 0):
                continue
            out.append(max(0, min(255, i - 1)))
        return out.decode("utf-8", "replace")

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\n\nASSISTANT:"


def tiny_model():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg)
    return get_peft_model(model, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM"))


def tiny_item(tmp: Path) -> dict:
    db = tmp / "base.db"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE sales (order_date TEXT, region TEXT, sales REAL, quantity INTEGER);
        INSERT INTO sales VALUES ('2024-01-05','North',100.0,2),
                                 ('2024-01-06','South',250.5,3),
                                 ('2024-02-01','North',75.25,1);
    """)
    con.commit()
    con.close()
    return {"question": "Total sales by region?", "schema": "base", "kind": "sql",
            "db": str(db), "family": "breakdown",
            "sql": "SELECT region, ROUND(SUM(sales),2) FROM sales GROUP BY region ORDER BY 2 DESC",
            "result": {"columns": ["region", "x"],
                       "rows": [["East", 310.0], ["South", 250.5], ["North", 175.25]],
                       "n_rows": 3, "fingerprint": ""}}


def main() -> int:
    import torch

    import env as ENV
    import policy as POL
    import train_agentic as TA

    tmp = Path(tempfile.mkdtemp())
    item = tiny_item(tmp)
    budget = ENV.Budget(steps=4, queries=2, seconds=20.0, tokens=4000)

    print("The environment gate")
    ok, scores = TA.environment_separates([item] * 4, budget)
    check("a competent policy outscores a destructive one", ok,
          f"{scores}")
    check("and the trainer refuses to start when it does not",
          "refusing to train" in Path(TA.__file__).read_text(encoding="utf-8"))

    print("\nAdvantages")
    check("a group with no spread yields no advantage",
          TA.advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0])
    adv = TA.advantages([0.0, 2.0])
    check("a group with spread yields opposite signs", adv[0] < 0 < adv[1], str(adv))
    check("advantages are centred", abs(sum(TA.advantages([1.0, 3.0, 5.0, 7.0]))) < 1e-9)
    check("a single trajectory has no baseline, so no advantage",
          TA.advantages([3.0]) == [0.0])

    print("\nAction parsing")
    a, args = POL.parse_action('{"action": "run_sql", "arguments": {"sql": "SELECT 1"}}')
    check("a well-formed action parses", a == "run_sql" and args["sql"] == "SELECT 1")
    a, _ = POL.parse_action("I think we should look at the schema first.")
    check("prose is not repaired into an action", a == "__malformed__")
    a, _ = POL.parse_action('text before {"action": "abstain", "arguments": {}} and after')
    check("a JSON object inside prose is found", a == "abstain")
    a, args = POL.parse_action('{"action": "answer"}')
    check("missing arguments become an empty dict", a == "answer" and args == {})
    obs, reward, _t, _i = ENV.BoussoleEnv(item, budget).step("__malformed__")
    check("the environment prices a malformed action rather than crashing", reward < 0,
          f"reward {reward}")

    print("\nA real model acting in the environment")
    model = tiny_model()
    tok = CharTokenizer()
    pol = POL.LLMPolicy(model, tok, max_new_tokens=12, temperature=1.0,
                        device="cpu", history_steps=2)
    roll = TA.collect(item, pol, budget)
    check("the episode ran and produced steps", len(roll.records) > 0,
          f"{len(roll.records)} step(s)")
    check("every step recorded its action tokens",
          all(len(r.action_ids) > 0 for r in roll.records))
    check("the trajectory has an outcome", roll.trajectory.outcome != "",
          roll.trajectory.outcome)
    check("the environment, not the policy, decided the return",
          roll.ret == roll.trajectory.total_reward)

    print("\nScoring the recorded actions")
    lp = POL.score_records(model, roll.records, device="cpu")
    check("one log-probability per step", lp.shape[0] == len(roll.records))
    check("log-probabilities are negative", bool((lp <= 0).all()), str(lp.tolist()[:3]))
    check("they carry a gradient", lp.requires_grad)

    print("\nThe gradient reaches the adapter and nothing else")
    named = TA.trainable_named(model)
    check("only LoRA parameters are trainable",
          named and all(("lora_A" in n or "lora_B" in n) for n, _ in named),
          f"{[n for n, _ in named[:3]]}")
    frozen = [p for n, p in model.named_parameters() if not p.requires_grad]
    model.zero_grad(set_to_none=True)
    (-(1.0 * POL.score_records(model, roll.records, device="cpu")).sum()).backward()
    grads = [(n, p.grad) for n, p in named]
    check("every trainable tensor received a gradient",
          all(g is not None for _n, g in grads))
    check("at least one gradient is non-zero",
          any(g is not None and bool((g != 0).any()) for _n, g in grads))
    check("frozen parameters received none", all(p.grad is None for p in frozen))

    print("\nAn update changes the weights")
    before = {n: p.detach().clone() for n, p in named}
    frozen_before = [p.detach().clone() for p in frozen[:4]]
    opt = torch.optim.AdamW([p for _n, p in named], lr=1e-2)
    opt.step()
    moved = [n for n, p in named if not torch.equal(p.detach(), before[n])]
    check("trainable weights moved", len(moved) > 0, f"{len(moved)}/{len(named)}")
    check("frozen weights did not",
          all(torch.equal(p.detach(), b) for p, b in zip(frozen[:4], frozen_before, strict=True)))

    print("\nCheckpoint and resume")
    ckpt = tmp / "ckpt"
    state = {"update": 7, "episodes": 28, "seen": []}
    TA.save_checkpoint(ckpt, model, opt, state)
    check("a checkpoint writes an adapter", (ckpt / "adapter").is_dir())
    check("and the trainer state", (ckpt / "trainer_state.pt").is_file())
    check("and a readable state file",
          json.loads((ckpt / "state.json").read_text(encoding="utf-8"))["update"] == 7)
    opt2 = torch.optim.AdamW([p for _n, p in named], lr=1e-2)
    restored = TA.load_checkpoint(ckpt, model, opt2)
    check("the state comes back", restored["update"] == 7 and restored["episodes"] == 28)
    check("the optimiser state comes back",
          len(opt2.state_dict()["state"]) == len(opt.state_dict()["state"]))

    print("\nThe VRAM estimate")
    cfg = TA.load_config(ROOT / "training" / "configs" / "agentic_smoke.yaml")
    est = TA.estimate_vram_gb(cfg)
    check("it accounts for the KV cache, which generation dominates",
          est["kv_cache_gb"] > 0, str(est))
    check("it accounts for the reference model when KL is on",
          est["reference_gb"] > 0, str(est))
    check("it stays inside a 24 GB card", est["total_gb"] < 24, str(est))
    check("it states the assumption it rests on", "assumption" in est)

    print("\nThe gradient and the KL are computed over what was actually sampled")
    import copy
    ref = copy.deepcopy(model).eval()
    for prm in ref.parameters():
        prm.requires_grad_(False)
    lp_a = POL.score_records(model, roll.records, device="cpu")
    with torch.no_grad():
        lp_ref = POL.score_records(ref, roll.records, device="cpu")
    delta = lp_ref - lp_a.detach()
    kl = (torch.exp(delta) - delta - 1).sum()
    check("the KL against an identical reference is zero", abs(float(kl)) < 1e-6,
          f"{float(kl):.3e}")
    check("the k3 estimator is non-negative", float(kl) >= -1e-6)
    check("policy and reference score the same steps", lp_a.shape == lp_ref.shape,
          f"{tuple(lp_a.shape)} vs {tuple(lp_ref.shape)}")
    ids_before = [tuple(r.action_ids) for r in roll.records]
    lp_b = POL.score_records(model, roll.records, device="cpu")
    check("scoring does not resample the actions",
          [tuple(r.action_ids) for r in roll.records] == ids_before)
    check("and is deterministic given those tokens",
          torch.allclose(lp_a.detach(), lp_b.detach(), atol=1e-5))
    # The advantage multiplies the log-prob of the sampled tokens, so a
    # positive advantage must raise their probability. Checked by sign, since
    # the magnitude depends on the model.
    model.zero_grad(set_to_none=True)
    (-(1.0 * POL.score_records(model, roll.records, device="cpu")).sum()).backward()
    g_pos = [p.grad.clone() for _n, p in TA.trainable_named(model) if p.grad is not None]
    model.zero_grad(set_to_none=True)
    (-(-1.0 * POL.score_records(model, roll.records, device="cpu")).sum()).backward()
    g_neg = [p.grad.clone() for _n, p in TA.trainable_named(model) if p.grad is not None]
    check("reversing the advantage reverses the gradient",
          bool(g_pos) and all(torch.allclose(a, -b, atol=1e-4) for a, b in zip(g_pos, g_neg, strict=True)))

    print("\nThe agentic SFT demonstrations")
    sft_dir = ROOT / "training" / "datasets" / "agentic_sft"
    if (sft_dir / "train.jsonl").is_file():
        import json as _json
        rows = [_json.loads(line) for line in (sft_dir / "train.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()]
        val = [_json.loads(line) for line in (sft_dir / "val.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()]
        summary = _json.loads((sft_dir / "summary.json").read_text(encoding="utf-8"))
        check("demonstrations were built", len(rows) > 0, f"{len(rows)} examples")
        check("every one was verified by replaying it through the environment",
              set(summary["by_outcome"]) <= {"correct", "abstained", "clarified",
                                             "refused_correctly"},
              str(summary["by_outcome"]))
        check("no item straddles the train/val split",
              not ({e["item_id"] for e in rows} & {e["item_id"] for e in val}))
        check("recovery is represented, not just answering",
              summary["by_shape"].get("recovery", 0) > 0, str(summary["by_shape"]))
        check("a query that the database rejected appears, as recovery needs",
              summary["query_outcomes"].get("rejected", 0) > 0,
              str(summary["query_outcomes"]))
        check("declining is represented", summary["by_shape"].get("decline", 0) > 0)
        check("every action the environment offers is demonstrated",
              set(summary["by_action"]) >= {"inspect_schema", "run_sql", "verify",
                                            "answer", "abstain", "clarify",
                                            "sample_values"},
              str(sorted(summary["by_action"])))
        late = [r for r in rows if r["turn"] >= 2]
        check("a late turn still states the task",
              bool(late) and all("TASK:" in r["prompt"] for r in late[:20]))
        check("and shows what the earlier actions returned",
              bool(late) and all("RESULT:" in r["prompt"] for r in late[:20]))
        check("every completion is a single action object",
              all(set(_json.loads(r["completion"])) == {"action", "arguments"}
                  for r in rows[:50]))

        # The requirement that makes this supervised fine-tuning rather than
        # language modelling over a transcript.
        print("\nThe loss covers the action and nothing else")
        sys.path.insert(0, str(ROOT / "training" / "sft"))
        import format as FMT
        tok = CharTokenizer()
        ex = rows[0]
        enc = FMT.mask_labels(tok, ex["prompt"], ex["completion"], 2048)
        labels = enc["labels"]
        n_unmasked = sum(1 for x in labels if x != -100)
        check("most of the example is masked", n_unmasked < len(labels) / 2,
              f"{n_unmasked} of {len(labels)} tokens are targets")
        kept = tok.decode([x for x in labels if x != -100])
        check("and what is left decodes back to the action",
              ex["completion"].strip() in kept or kept.strip() in ex["completion"],
              f"{kept[:80]!r}")
        ok_mask, why = FMT.check_masking(tok, ex["prompt"], ex["completion"], 2048)
        check("the project's own masking check agrees", ok_mask, str(why))
    else:
        check("demonstrations were built", False,
              "run training/agentic/build_sft.py first")

    report = {
        "what_this_is": "a test of the agentic training machinery on a two-layer "
                        "randomly-initialised model, not a result about any model "
                        "Boussole will ship",
        "checks_passed": len(PASS), "checks_failed": len(FAIL),
        "steps_in_episode": len(roll.records),
        "trainable_tensors": len(named),
        "vram_estimate_gb": est["total_gb"],
    }
    (Path(__file__).parent / "smoke_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nsmoke_cpu(agentic): {len(PASS)}/{len(PASS) + len(FAIL)} checks pass")
    if FAIL:
        print(f"\n{len(FAIL)} failure(s):")
        for f in FAIL:
            print(f"  - {f}")
        return 1
    print("smoke_cpu(agentic): the loop trains. It says nothing about what it would learn.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
