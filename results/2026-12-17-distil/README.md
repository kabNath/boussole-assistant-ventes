# Distillation, and the close of the training phase — 17 December 2026

Two distillation modes were run against the specialised 7B teacher, both with
the quality gate deliberately overridden. One changed nothing measurable. The
other made the model clearly worse. Neither improved it.

All figures below are NF4 on the 122 validation questions. The SQL accuracies
are comparable across the table; the prose figures are **not** comparable with
anything published before today — see "A measurement defect" at the end.

| System | Adapter | SQL accuracy | 95% CI |
|---|---|---:|---|
| Student, 1.5B QLoRA (SFT main) | `runs/sft_main/adapter` | **90.16%** | [83.6, 94.3] |
| Teacher, 7B QLoRA | `runs/teacher_sft_main/adapter` | 88.52% | [81.7, 93.0] |
| Supervised distillation (pilot) | `runs/distil_pilot/supervised/final/adapter` | 90.16% | [83.6, 94.3] |
| On-policy distillation (pilot) | `runs/distil_pilot/on_policy/final/adapter` | **59.02%** | [50.1, 67.3] |

Both distillation runs are **pilot** runs: 100 updates, same prompts, same
order, same seed (`20261216`), differing only in which model generates. No
main distillation run exists.

## Paired comparisons, against SFT main

Exact McNemar on the discordant pairs, with a 95% interval on the paired
difference. The interval is what says how much the comparison can carry.

| Comparison | candidate only | SFT only | discordant | p | difference | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| Supervised distillation | 6 | 6 | 12 | 1.0000 | +0.00 pts | [−5.6, +5.6] |
| On-policy distillation | 2 | 40 | 42 | <0.0001 | −31.15 pts | [−40.0, −22.3] |
| Teacher 7B QLoRA | 11 | 13 | 24 | 0.8388 | −1.64 pts | [−9.5, +6.2] |

### Supervised distillation: the same number is not the same model

90.16% against 90.16%, and the temptation is to call it equivalent. It is not,
in two separate senses.

It is not the same set of items. Twelve questions changed hands — six the
distilled model answers that SFT does not, six the reverse — and they cancel
exactly. The per-schema split shows the trade plainly: on `base` the distilled
model went from 56/61 to 59/61, on `renamed` from 54/61 to 51/61. Something
moved; the total hid it.

And **equivalence is not demonstrated.** p = 1.0000 means no difference was
detected, which is not the same claim. The interval [−5.6, +5.6] is the real
result: on 122 items with 12 discordant pairs, a true difference of up to
about 5.6 points in either direction remains fully consistent with what was
measured. To call that equivalence would be to read a failure to detect as a
finding, which is the error the whole evaluation harness was built to avoid.

What can be said: 100 updates of supervised distillation from a teacher 1.64
points behind the student produced no measurable gain, which is what the
quality gate predicted before the run started.

### On-policy distillation: a clear regression

−31.15 points, p < 0.0001, interval [−40.0, −22.3]. The sign is not in doubt
and the magnitude is large. Forty questions that SFT answers correctly the
on-policy model does not; two go the other way.

The run log shows the run coming apart rather than converging:

| | first 25 steps | last 25 steps |
|---|---:|---:|
| mean gradient norm (pre-clip) | 7.25 | 16.69 |
| mean generated tokens | 105.0 | 90.2 |

Loss rose over the run — 0.5292 at step 1, 1.8358 at step 100, which is also
its maximum. Supervised, from the same prompts and seed, fell to 0.0266 with a
pre-clip gradient norm never above 25.55 and only 7 steps above 10; on-policy
had 18 steps above 10 and two above 50.

The spikes coincide exactly with collapsed generations. Step 90: 13 tokens,
gradient norm 201.73. Step 99: 13 tokens, gradient norm 135.89. Steps that
generated the full 128 tokens sat at 0.1–0.8. **Which of the two causes the
other is not established by this log** — they are observed together, and the
loss is normalised by the number of generated tokens, so a short generation
does not mechanically inflate the mean. Gradient clipping at 1.0 was applied
throughout and did not prevent it.

The downstream symptom is in the evaluation: format validity fell to 75.4%,
so 30 of 122 generations were not valid JSON at all. That accounts for most of
the 40 lost items.

What this does **not** establish: that on-policy distillation does not work, or
cannot work here. One pilot run with one learning rate, one clip value and no
warmup diverged. Whether that is a hyperparameter choice or something
structural is exactly what a second run would test, and no second run was made.
The honest summary is that the implementation runs, is measured, and produced
a worse model on its first configuration.

## The teacher quality gate was overridden on purpose

Every one of the four runs carries `ignored_teacher_quality: true` in its
summary and on every line of its training log. The gate's refusal, recorded
verbatim in each run log:

```
teacher quality: the teacher scores 88.52% and the student 90.16% on 122
shared items -- a gap of -1.64 points, under the 5 required. Distilling
towards it would teach the student to be worse.
```

The override was taken to exercise both methods end to end on real weights, not
because the refusal was wrong. **The refusal was right**, and both results are
consistent with it: no gain in one mode, a large loss in the other.

## What the runs confirm about the machinery

Two things that were built on argument and are now measured:

- **The logit-support cut is free.** `teacher_mass_outside_support` is exactly
  0.000 on all 100 steps of both pilot runs. The 128-column difference between
  the student's 151,936 and the teacher's 152,064 output width is head padding
  past the last real token, as argued — not vocabulary. The shared support is
  151,665 columns and the KL is computed over a distribution that renormalises
  correctly.
- **The teacher's own adapter was loaded.** `Qwen/Qwen2.5-7B-Instruct: adapter
  runs/teacher_sft_main/adapter, rank 32` appears in all four run logs. The
  defect fixed in `d1f016f` — where only `student.adapter_from` was read, so a
  config naming the specialised teacher silently used the 21.31% base model —
  would have invalidated this entire phase, and did not.

Two gaps in the recording, found reading these files and now fixed: the run
summary named only the teacher's base id, so a base-teacher run and a
specialised-teacher run wrote byte-identical summaries; and a quality gate
whose report file was missing printed a warning that a main run walked past.
Both now refuse or record explicitly.

## Provisional selection

- **SQL mode: SFT main** (`runs/sft_main/adapter`), 90.16%. Nothing beat it.
  Supervised distillation matched its score without matching its answers and
  is not selected, because an equal score bought with an extra training stage
  and a 7B teacher in the loop is not a reason to prefer it.
- **Agentic mode: Agentic SFT main**, mean return +2.74. Agentic RL V2 reached
  +2.80, within noise of it, and adds a training stage.

Provisional means selected on the **validation** split. The test split has not
been touched, and the final independent evaluation is step 7 of the
industrialisation runbook. If that evaluation disagrees with this selection,
the test figure stands and the selection changes.

## A measurement defect, found today

The numeric and business-prose figures published yesterday are **inflated**,
and the ones in this directory were measured with the same defective extractor.

`numbers_in` read a hyphen between digits as a minus sign, so the date
`2024-01-01` parsed as the three figures 2024, −1 and −1. Any note that merely
named the period it covered was therefore scored as stating several figures
that appear in no returned row — counted as hallucination, and counted again
as contradicting the gold rows.

The listed unsupported figures show the signature directly:
`[2023.0, -1.0, -1.0, 2023.0, -12.0]`.

The stored per-item records keep only the first five unsupported figures, so
the corrected rate cannot be recomputed from them. It can be bounded. Counting
an item as genuine only when at least one listed figure is not date-shaped — a
positive integer in 1900–2100 or a negative integer in −1..−31:

| System | hallucination as reported | lower bound | overstated by up to |
|---|---:|---:|---:|
| SFT main | 84.4% | 72.1% | 12.3 pts |
| Teacher 7B QLoRA | 100.0% | 60.7% | 39.3 pts |
| Supervised distillation | 100.0% | 63.9% | 36.1 pts |
| On-policy distillation | 75.4% | 41.0% | 34.4 pts |

`contradicts_the_gold` is affected identically and bounded the same way
(82.8% → 72.1% for SFT main).

Two things follow, and the second matters more than the first.

The **qualitative finding survives**: at a lower bound of 72.1%, the student's
prose does state figures that appear in no row it retrieved, and the
structural cause stands — the single-shot format writes the note before the
query runs, so a figure in it is invented unless the model computed the
aggregate in its head.

The **comparison between systems does not survive**. The artefact is three
times larger for the teacher than for the student, so "the teacher hallucinates
more than the student" was reading an artefact that scales with how often each
model's prose mentions a date. That comparison is withdrawn.

The extractor is fixed (dates are masked before figures are read, with ten
regression cases in `training/rlvr/test_rewards.py`), and `METRICS_VERSION` is
now `2026-12-17-dates-excluded` so that no report from either side of the
change is differenced against the other. Correct figures require re-running the
evaluation, which is inference and not training; it is step 7 of the runbook.

The fix also changes the `numeric_fidelity` component of the RLVR reward, which
shares the extractor. No training is being re-run, so no measured adapter is
affected — but a future GRPO run will see a different reward signal from the
one that produced the December 16 GRPO non-result, and those two are therefore
not comparable either.

## What is here

`eval/` holds the four evaluation reports with their per-item scores, and
`paired-comparisons.json` the computed comparisons above. `training/` holds
each run's summary and full step-by-step log for both modes at both scales.
`logs/` holds the four run logs, with machine paths, accounts and host names
replaced by placeholders before publication.

**No weights.** The adapters stay on the GPU machine.
