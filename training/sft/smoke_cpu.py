"""A real optimisation cycle on CPU, on a model small enough to fit in one.

This is NOT a result about Boussole's model, and nothing here should ever be
reported as one. It is a test of the training machinery: that gradients flow
where they should and nowhere else, that weights actually move, that the loss
on real data goes down, that a LoRA adapter trains while the base stays
frozen, and that a checkpoint can be saved, reloaded and resumed to the same
numbers. Those are the failures that waste a GPU booking, and all of them can
be found on a laptop.

The model is a small character-level transformer defined here, so the test
needs no download and no network. The data is the real supervised set, with
the real prompt masking.

    python training/sft/smoke_cpu.py
    python training/sft/smoke_cpu.py --steps 60 --out /tmp/smoke
"""
from __future__ import annotations

import argparse
import json
import math
import random
import warnings
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("smoke_cpu: torch is not installed. pip install torch --index-url "
          "https://download.pytorch.org/whl/cpu", file=sys.stderr)
    raise SystemExit(2) from None

fails: list[str] = []
checks = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checks
    checks += 1
    mark = "ok  " if cond else "FAIL"
    print(f"  [{mark}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        fails.append(f"{name}: {detail}")


# ------------------------------------------------------------------- model

class LoRALinear(nn.Module):
    """A frozen Linear with a trainable low-rank update, as QLoRA applies it.

    The point of testing this on CPU is the invariant, not the speed: after
    `freeze_base`, every gradient must land in A and B and none in the base
    weight. A silent failure there trains nothing and looks exactly like
    training.
    """

    def __init__(self, in_f: int, out_f: int, rank: int = 4, alpha: int = 8):
        super().__init__()
        self.base = nn.Linear(in_f, out_f, bias=False)
        self.A = nn.Parameter(torch.zeros(rank, in_f))
        self.B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank

    def freeze_base(self) -> None:
        self.base.weight.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + (self.B @ self.A) * self.scale


class TinyLM(nn.Module):
    def __init__(self, vocab: int, d_model: int = 64, n_head: int = 4, n_layer: int = 2,
                 max_len: int = 256, lora_rank: int = 4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_head, dim_feedforward=4 * d_model,
                                           batch_first=True, dropout=0.0, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layer)
        self.norm = nn.LayerNorm(d_model)
        self.head = LoRALinear(d_model, vocab, rank=lora_rank)
        self.max_len = max_len

    def forward(self, ids):
        t = ids.shape[1]
        x = self.tok(ids) + self.pos(torch.arange(t, device=ids.device))
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=ids.device)
        x = self.blocks(x, mask=mask, is_causal=True)
        return self.head(self.norm(x))


# -------------------------------------------------------------------- data

class CharTokenizer:
    """Deliberately trivial, so the test is about the training loop."""

    def __init__(self, texts: list[str]):
        chars = sorted({c for t in texts for c in t})
        self.itos = ["\x00"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.eos_token = "\x00"

    def __len__(self):
        return len(self.itos)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids if 0 <= i < len(self.itos))


def load_examples(limit: int) -> list[dict]:
    path = ROOT / "training" / "datasets" / "sft" / "train.jsonl"
    if not path.is_file():
        print(f"smoke_cpu: {path} is missing. Run training/sft/prepare.py", file=sys.stderr)
        raise SystemExit(2)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(0).shuffle(rows)
    return rows[:limit]


def batchify(rows, tok: CharTokenizer, max_len: int):
    """Masked supervised batches: the loss covers the completion only."""
    out = []
    for r in rows:
        p = tok.encode(r["prompt"])[-(max_len // 2):]
        c = tok.encode(r["completion"] + tok.eos_token)[: max_len - len(p)]
        ids = p + c
        labels = [-100] * len(p) + c
        if len(ids) < 8:
            continue
        out.append((torch.tensor(ids), torch.tensor(labels)))
    return out


def pad(batch, pad_id: int = 0):
    n = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    for i, (a, b) in enumerate(batch):
        ids[i, : len(a)] = a
        lab[i, : len(b)] = b
    return ids, lab


def loss_of(model, ids, lab):
    logits = model(ids)[:, :-1]
    target = lab[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                           ignore_index=-100)


# -------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--examples", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out", default="/tmp/boussole-smoke")
    args = ap.parse_args()

    # norm_first disables the nested-tensor fast path; the warning is noise here.
    warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    began = time.time()

    print(f"smoke_cpu -- torch {torch.__version__}, {torch.get_num_threads()} thread(s)\n")
    rows = load_examples(args.examples)
    tok = CharTokenizer([r["prompt"] + r["completion"] for r in rows])
    data = batchify(rows, tok, args.max_len)
    print(f"  {len(rows)} real examples, vocabulary {len(tok)}, "
          f"{sum(len(d[0]) for d in data)} tokens\n")

    model = TinyLM(len(tok), max_len=args.max_len)
    # QLoRA trains adapters and nothing else. Freezing only the head's base
    # would leave the whole transformer trainable, which is full fine-tuning
    # wearing a LoRA hat and would not test the thing this exists to test.
    for name, param in model.named_parameters():
        param.requires_grad_(name.endswith(".A") or name.endswith(".B"))
    n_all = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  parameters: {n_all:,} total, {n_train:,} trainable "
          f"({100 * n_train / n_all:.1f}%)\n")

    # ---------------------------------------------------------- masking
    ids, lab = pad(data[: args.batch])
    covered = (lab != -100).sum().item()
    total = lab.numel()
    check("the loss covers the completion only", 0 < covered < total,
          f"{covered}/{total} positions contribute")
    first = data[0]
    kept = [i.item() for i, m in zip(first[0], first[1], strict=True) if m.item() != -100]
    decoded = tok.decode(kept).rstrip("\x00")
    want = json.loads(rows[0]["completion"]) if decoded.startswith("{") else None
    check("the unmasked span is the completion", decoded.startswith("{") and want is not None,
          f"decodes to {decoded[:48]!r}")

    # ------------------------------------------------------- a real step
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    ids, lab = pad(data[: args.batch])
    loss0 = loss_of(model, ids, lab)
    loss0.backward()

    gA, gB = model.head.A.grad, model.head.B.grad
    g_base = model.head.base.weight.grad
    # LoRA initialises B at zero so the adapter starts as an identity. The
    # consequence, which is easy to mistake for a broken graph: at the very
    # first step dL/dA is B-weighted and therefore exactly zero, while B has
    # gradient. A only starts learning once B has moved. Asserting otherwise
    # at step 0 is asserting that LoRA is initialised wrong.
    check("B receives gradient at the first step", gB is not None and gB.abs().sum() > 0,
          f"|grad B| = {0.0 if gB is None else gB.abs().sum():.4f}")
    check("A receives none at the first step, because B starts at zero",
          gA is not None and float(gA.abs().sum()) == 0.0,
          f"|grad A| = {0.0 if gA is None else gA.abs().sum():.6f}")
    check("the frozen base receives none", g_base is None,
          "base.weight.grad is None" if g_base is None else f"got {g_base.abs().sum():.4f}")
    grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    check("gradients are finite and non-zero", all(math.isfinite(g) for g in grads) and sum(grads) > 0,
          f"{len(grads)} tensors, total |grad| {sum(grads):.3f}")

    opt.step()
    opt.zero_grad(set_to_none=True)
    moved = [n for n, p in model.named_parameters()
             if p.requires_grad and not torch.equal(p.detach(), before[n])]
    frozen_moved = [n for n, p in model.named_parameters()
                    if not p.requires_grad and not torch.equal(p.detach(), before[n])]
    check("trainable weights moved", len(moved) > 0, f"{len(moved)} tensor(s) changed")
    check("frozen weights did not", not frozen_moved, f"{frozen_moved}")

    # ------------------------------------------------- a real training run
    print()
    losses = [loss0.item()]
    step = 0
    model.train()
    while step < args.steps:
        for i in range(0, len(data), args.batch):
            if step >= args.steps:
                break
            ids, lab = pad(data[i: i + args.batch])
            loss = loss_of(model, ids, lab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"    step {step:>3}  loss {loss.item():.4f}")
    # Once B has moved, A must be learning too, or only half the adapter trains.
    ids, lab = pad(data[: args.batch])
    loss_of(model, ids, lab).backward()
    gA_late = model.head.A.grad
    check("A receives gradient once training has started",
          gA_late is not None and gA_late.abs().sum() > 0,
          f"|grad A| = {0.0 if gA_late is None else gA_late.abs().sum():.4f}")
    opt.zero_grad(set_to_none=True)

    first_q = sum(losses[: max(1, len(losses) // 4)]) / max(1, len(losses) // 4)
    last_q = sum(losses[-max(1, len(losses) // 4):]) / max(1, len(losses) // 4)
    print()
    check("the loss decreases on real data", last_q < first_q * 0.95,
          f"{first_q:.4f} -> {last_q:.4f} ({100 * (1 - last_q / first_q):.1f}% lower)")
    check("no step produced a non-finite loss", all(math.isfinite(x) for x in losses))

    # --------------------------------------------------- checkpoint cycle
    ckpt = out / "checkpoint.pt"
    torch.save({"step": step, "model": model.state_dict(), "optimizer": opt.state_dict(),
                "loss": losses[-1], "seed": args.seed, "vocab": tok.itos,
                "config": {"d_model": 64, "n_layer": 2, "max_len": args.max_len}}, ckpt)
    adapter = out / "adapter.pt"
    torch.save({n: p.detach() for n, p in model.named_parameters() if p.requires_grad}, adapter)
    check("a checkpoint is written", ckpt.is_file() and ckpt.stat().st_size > 0,
          f"{ckpt.stat().st_size / 1024:.0f} KB")
    check("the adapter alone is far smaller", adapter.stat().st_size < ckpt.stat().st_size / 2,
          f"adapter {adapter.stat().st_size / 1024:.0f} KB vs full {ckpt.stat().st_size / 1024:.0f} KB")

    model.eval()
    ids, lab = pad(data[: args.batch])
    with torch.no_grad():
        ref = loss_of(model, ids, lab).item()

    revived = TinyLM(len(tok), max_len=args.max_len)
    for name, param in revived.named_parameters():
        param.requires_grad_(name.endswith(".A") or name.endswith(".B"))
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    revived.load_state_dict(state["model"])
    revived.eval()
    with torch.no_grad():
        got = loss_of(revived, ids, lab).item()
    check("a reloaded checkpoint reproduces the loss exactly", abs(got - ref) < 1e-9,
          f"{ref:.9f} vs {got:.9f}")

    opt2 = torch.optim.AdamW([p for p in revived.parameters() if p.requires_grad], lr=args.lr)
    opt2.load_state_dict(state["optimizer"])
    check("the optimiser state reloads", opt2.state_dict()["param_groups"][0]["lr"] == args.lr)
    revived.train()
    ids, lab = pad(data[: args.batch])
    l_before = loss_of(revived, ids, lab)
    l_before.backward()
    opt2.step()
    with torch.no_grad():
        l_after = loss_of(revived, ids, lab).item()
    check("training resumes and still improves", l_after < l_before.item(),
          f"{l_before.item():.4f} -> {l_after:.4f}")
    check("resume starts from the recorded step", state["step"] == step, f"step {state['step']}")

    report = {"torch": torch.__version__, "steps": step, "examples": len(rows),
              "parameters": {"total": n_all, "trainable": n_train},
              "loss": {"first_quarter": first_q, "last_quarter": last_q, "all": losses},
              "checks": {"total": checks, "failed": len(fails)},
              "seconds": round(time.time() - began, 1),
              "what_this_is": "a test of the training machinery on a miniature model, "
                              "not a result about any model Boussole will ship"}
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\nsmoke_cpu: {checks - len(fails)}/{checks} checks pass in {report['seconds']}s")
    print(f"  report: {out / 'smoke_report.json'}")
    if fails:
        for f in fails:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("  This exercised the machinery. It says nothing about model quality.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
