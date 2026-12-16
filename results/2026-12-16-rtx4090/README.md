# RTX 4090 run, 16 December 2026

The first training on real weights. Everything in this directory was produced
on the GPU machine and copied back; nothing here was computed on CPU or
estimated.

## Environment

| | |
|---|---|
| GPU | NVIDIA RTX 4090, 24 GB (about 22.3 GiB free) |
| Host | WSL2, Ubuntu 24.04, 62 GiB RAM, 32 logical processors |
| Python | 3.12 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 4.57.6 |
| Model | Qwen2.5-1.5B-Instruct, NF4 quantisation |
| Data | 536 train / 122 validation / 139 test |

## Results, on the 122 validation items

| System | SQL accuracy |
|---|---:|
| Qwen2.5-1.5B, no fine-tuning | 11.48% |
| Qwen2.5-7B, no fine-tuning | 19.67% |
| SFT pilot | 61.48% |
| SFT main | 67.21% |
| SFT + GRPO/RLVR | 67.21% |

Cost: the main SFT took 102 steps in 278.86 s. GRPO took 268 steps in 2595 s,
processed 730,065 tokens, and modified 392 of 392 LoRA tensors.

## GRPO produced no measurable gain, and what that does and does not mean

| | |
|---|---|
| Difference | 0 points |
| Discordant pairs | 1 / 1 |
| Exact McNemar p | 1.0 |
| 95% CI on the difference | [−2.3, +2.3] points |

**This is not evidence that GRPO is equivalent to SFT.** Exact McNemar tests
the discordant pairs — the items where the two systems disagree — and there
was exactly one. One discordant pair cannot separate anything: no split of a
single pair reaches p < 0.05, so the test had no power to detect a difference
of any size. The interval says the difference is somewhere between −2.3 and
+2.3 points, which is a bound, not a finding of equality.

What can be said: on these 122 items, GRPO changed the answer on one of them.
Whether it helps is unmeasured, not disproved. Both adapters are kept.

## Metric definitions

These reports were written before the evaluation metrics were separated, and
each carries `metrics_version: pre-2026-12-16-single-numeric`. Under that
definition, numeric accuracy scored an answer that states no figure the same
as one that states a false figure — which is why it read 0% for the
fine-tuned models while SQL accuracy read 67%. The models were emitting
correct queries with terse notes.

From `2026-12-16-separated` onward the two are reported apart, along with
whether the prose stated the figure the question asked for. **Do not restate
the table above under the new definitions.** Re-measure the adapters and
report both, saying which definition each figure came from.

## What is here, and what is not

`eval/` holds the five evaluation reports with their per-item scores.
`training/` holds each run's metrics and trainer state. `logs/` holds the run
logs, with machine paths and any address replaced by placeholders before
publication.

The adapters themselves are **not** in this repository: five LoRA adapters
with their tokenizer files come to 262 MB, which does not belong in Git
history. They live on the GPU machine under `<ML_ROOT>/results/` and should be
published to Hugging Face rather than committed here.

`grpo_smoke.local.yaml` is the configuration the GPU run actually used for the
GRPO smoke step, kept because a result is only reproducible alongside the
configuration that produced it.
