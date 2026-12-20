#!/usr/bin/env python3
"""Where the agentic update's time and memory actually go.

The first real run took 2876 seconds for 10 updates and 40 episodes -- about
72 seconds per episode, for episodes of at most 6 short generations. Before
spending that rate on 60 or 400 updates, it is worth knowing which part costs
it. Guessing would be cheap and probably wrong: generation, re-scoring,
reference scoring, backward and saving are all plausible, and they call for
different fixes.

So this measures them separately, per update, and reports the share each one
takes. It changes nothing about training; it runs the same functions the
trainer runs.

On the reference model. The KL term needs a second forward pass over the same
tokens under a frozen policy, and that second model is the largest single
memory cost after the policy itself. Two ways to avoid holding it are
reported, with what each costs in correctness:

  disable the adapter   PEFT can run the base model by switching the adapter
                        off, so one set of weights serves both. This is exact
                        ONLY if the reference is meant to be the base model.
                        After SFT it is not: the reference should be the SFT
                        policy, and switching the adapter off anchors the KL
                        to a model that was never taught the output format.
                        Reported, and not recommended, for that reason.

  beta = 0              no reference at all. This removes the KL term rather
                        than approximating it, which is a different objective,
                        not an optimisation. Reported so the memory saving is
                        known, and flagged as a change of objective.

Nothing here silently substitutes either. The trainer's behaviour is
unchanged; this says what the alternatives would cost.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_removed = [p for p in (str(ROOT), "", ".") if p in sys.path]
for _p in _removed:
    sys.path.remove(_p)
try:
    import torch
finally:
    for _p in reversed(_removed):
        sys.path.insert(0, _p)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env as ENV              # noqa: E402
import policy as POL           # noqa: E402
import train_agentic as TA     # noqa: E402


class Clock:
    """Wall-clock per phase, with CUDA synchronised so the figures are real.

    Without synchronisation a CUDA timing measures when the work was queued,
    not when it finished, and generation would look free.
    """

    def __init__(self, device: str):
        self.device = device
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def time(self, name: str):
        clock = self

        class _Ctx:
            def __enter__(self_inner):
                clock._sync()
                self_inner.t0 = time.perf_counter()
                return self_inner

            def __exit__(self_inner, *exc):
                clock._sync()
                dt = time.perf_counter() - self_inner.t0
                clock.totals[name] = clock.totals.get(name, 0.0) + dt
                clock.counts[name] = clock.counts.get(name, 0) + 1
                return False

        return _Ctx()

    def report(self) -> dict:
        total = sum(self.totals.values()) or 1.0
        return {name: {"seconds": round(v, 3), "calls": self.counts[name],
                       "per_call_ms": round(1000 * v / max(1, self.counts[name]), 1),
                       "share": round(v / total, 3)}
                for name, v in sorted(self.totals.items(), key=lambda kv: -kv[1])}


def peak_gb(device: str) -> float | None:
    if device != "cuda":
        return None
    return round(torch.cuda.max_memory_allocated() / 1e9, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--updates", type=int, default=3,
                    help="how many updates to profile. Few: this is a measurement, "
                         "not a training run.")
    ap.add_argument("--out", default="runs/profile")
    args = ap.parse_args()

    cfg = TA.load_config(args.config)
    device = cfg["train"].get("device", "cuda" if torch.cuda.is_available() else "cpu")
    items = TA.load_items(ROOT / cfg["data"]["dir"], cfg["data"].get("split", "train"),
                          ROOT / cfg["data"]["schemas_dir"])
    if not items:
        raise SystemExit("no items; run training/data/build.py")
    budget = ENV.Budget(**cfg["budget"])
    group = int(cfg["train"]["group"])
    beta = float(cfg["train"].get("beta", 0.0))

    print(f"Profiling {args.updates} update(s) on {device}, group {group}\n")
    model, tok = TA.build_policy(cfg, device)
    if not getattr(model, "is_loaded_in_4bit", False):
        model.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    after_policy = peak_gb(device)

    reference = None
    if beta > 0:
        import copy
        with_ref_t0 = time.perf_counter()
        reference = copy.deepcopy(model).eval()
        for p in reference.parameters():
            p.requires_grad_(False)
        ref_build_s = time.perf_counter() - with_ref_t0
    else:
        ref_build_s = 0.0
    after_reference = peak_gb(device)

    params = [p for _n, p in TA.trainable_named(model)]
    optimiser = torch.optim.AdamW(params, lr=float(cfg["train"]["lr"]))
    pol = POL.LLMPolicy(model, tok, max_new_tokens=cfg["policy"]["max_new_tokens"],
                        temperature=cfg["policy"].get("temperature", 1.0), device=device,
                        history_steps=cfg["policy"].get("history_steps", 3))

    clock = Clock(device)
    episode_steps: list[int] = []
    tokens_generated: list[int] = []
    for update in range(args.updates):
        item = items[update % len(items)]
        rollouts = []
        for _ in range(group):
            with clock.time("1_generation_rollout"):
                roll = TA.collect(item, pol, budget)
            rollouts.append(roll)
            episode_steps.append(len(roll.records))
            tokens_generated.append(sum(len(r.action_ids) for r in roll.records))
        adv = TA.advantages([r.ret for r in rollouts])
        if all(a == 0.0 for a in adv):
            print(f"  [{update + 1}] no return spread; generation timed, no update")
            continue
        optimiser.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=device)
        n_steps = 0
        for roll, a in zip(rollouts, adv, strict=True):
            if a == 0.0 or not roll.records:
                continue
            with clock.time("2_policy_scoring"):
                lp = POL.score_records(model, roll.records, device=device)
            loss = loss + -(a * lp).sum()
            n_steps += len(roll.records)
            if reference is not None:
                with clock.time("3_reference_scoring"):
                    with torch.no_grad():
                        lp_ref = POL.score_records(reference, roll.records, device=device)
                delta = lp_ref - lp
                loss = loss + beta * (torch.exp(delta) - delta - 1).sum()
        if n_steps == 0:
            continue
        with clock.time("4_backward"):
            (loss / n_steps).backward()
        with clock.time("5_optimiser_step"):
            torch.nn.utils.clip_grad_norm_(params, float(cfg["train"].get("clip", 1.0)))
            optimiser.step()
        print(f"  [{update + 1}] {n_steps} step(s) scored")

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    with clock.time("6_checkpoint_save"):
        TA.save_checkpoint(out_dir / "probe", model, optimiser, {"update": 0, "episodes": 0})

    phases = clock.report()
    total_s = sum(v["seconds"] for v in phases.values())
    print("\nWhere the time went\n")
    print(f"  {'phase':<26}{'seconds':>10}{'calls':>8}{'per call ms':>14}{'share':>8}")
    for name, v in phases.items():
        print(f"  {name:<26}{v['seconds']:>10.2f}{v['calls']:>8}"
              f"{v['per_call_ms']:>14.1f}{v['share']:>8.1%}")
    print(f"  {'TOTAL':<26}{total_s:>10.2f}")
    expected = {"1_generation_rollout", "2_policy_scoring", "4_backward",
                "5_optimiser_step", "6_checkpoint_save"}
    absent = sorted(expected - set(phases))
    if absent:
        # A profile missing phases is not a profile saying those phases are
        # free. Every update whose group returned the same reward is skipped
        # before scoring, so a short profile can capture generation and
        # nothing else.
        print(f"\n  NOT MEASURED in this run: {', '.join(absent)}")
        print("  Those phases did not execute -- most likely every group had no return")
        print("  spread, so no update was taken. Profile more updates before reading the")
        print("  shares above as the cost of a full update.")

    mean_steps = statistics.mean(episode_steps) if episode_steps else 0
    mean_tokens = statistics.mean(tokens_generated) if tokens_generated else 0
    print(f"\n  episodes profiled      {len(episode_steps)}")
    print(f"  mean steps per episode {mean_steps:.2f}")
    print(f"  mean tokens per episode {mean_tokens:.0f}")
    if episode_steps:
        gen = phases.get("1_generation_rollout", {}).get("seconds", 0.0)
        print(f"  seconds per episode    {gen / len(episode_steps):.2f} (generation only)")

    print("\nMemory")
    print(f"  after the policy loaded      {after_policy} GB")
    print(f"  after the reference copy     {after_reference} GB "
          f"(built in {ref_build_s:.1f}s)")
    if after_policy and after_reference:
        print(f"  the reference costs          {round(after_reference - after_policy, 3)} GB")
    print(f"  peak during profiling        {peak_gb(device)} GB")

    print("\nWhat could be changed, and what each change costs\n")
    print("  batching the group's rollouts: the group is generated one episode at a")
    print("    time, so the card is mostly idle during generation. Episodes are")
    print("    independent until the update, so they can be generated together --")
    print("    but their lengths differ, so a batch pads to the longest, and the KV")
    print("    cache grows with the batch. Worth measuring at group size, not assuming.")
    print("  the KV cache: generation re-reads a prompt that grows by one turn each")
    print("    step. Caching across steps of one episode would help; the prompt also")
    print("    changes at the head each turn, which limits what can be reused.")
    print("  the reference model: see this file's own notes. Disabling the adapter")
    print("    instead of holding a copy anchors the KL to the BASE model, which after")
    print("    SFT is a different objective, not a saving. beta=0 removes the term")
    print("    entirely, which is also a different objective. Neither is applied here.")

    report = {"device": device, "config": args.config, "updates": args.updates,
              "group": group, "beta": beta, "phases": phases,
              "total_seconds": round(total_s, 2),
              "episodes": len(episode_steps),
              "mean_steps_per_episode": round(mean_steps, 2),
              "mean_tokens_per_episode": round(mean_tokens, 1),
              "memory_gb": {"after_policy": after_policy, "after_reference": after_reference,
                            "peak": peak_gb(device),
                            "reference_cost": (round(after_reference - after_policy, 3)
                                               if after_policy and after_reference else None)},
              "phases_not_measured": absent,
              "note": ("a measurement of the machinery, not a training result. Phases listed "
                       "in phases_not_measured did not execute and are not free.")}
    (out_dir / "profile.json").write_text(json.dumps(report, indent=2) + "\n",
                                          encoding="utf-8")
    print(f"\n  written to {out_dir / 'profile.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
