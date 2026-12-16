# Teacher training and the specialised-teacher result — 16 December 2026

Measured on the 122 validation questions, all in NF4 — the precision the
distillation holds these models in — under the separated metric definitions
(`2026-12-16-separated`).

| Model | SQL accuracy |
|---|---:|
| Teacher, Qwen2.5-7B-Instruct, base | 21.31% |
| Teacher, Qwen2.5-7B-Instruct, QLoRA main | 88.52% |
| **Student, Qwen2.5-1.5B-Instruct, QLoRA main** | **90.16%** |

Teacher revision `a09a35458c702b33eeacc393d103063234e8bc28`, pinned in
`gpu/models.lock.json`.

Agentic policies, mean return on the same questions: agentic SFT +2.74,
agentic RL V2 +2.80, oracle through the tools +5.30.

## The specialised teacher still does not beat the student

QLoRA took the 7B from 21.31% to 88.52% — the task was learnable for it, and
the base model's score was about the task being unfamiliar rather than the
model being incapable. It is still 1.64 points behind the 1.5B student.

The quality gate refuses on that, and the refusal is correct:

```
the teacher scores 88.52% and the student 90.16% on 122 shared items
-- a gap of -1.64 points, under the 5 required
discordant pairs: teacher-only 11, student-only 13
95% CI on the difference: [-9.5, +6.2] points
```

That interval is the honest reading: on 122 items with 24 discordant pairs,
the two are **not separable**. The student is not shown to be better either.
What can be said is that the teacher is not measurably better, and a teacher
that is not measurably better does not justify the memory and the compute of
holding it in the loop.

A 7B teacher was trained, measured and rejected. That is the result.

## Why a limited distillation is being run anyway

To demonstrate both methods working, not to improve the student. It runs with
`--ignore-teacher-quality`, which is recorded in every line of the run log and
in the run summary, and any figure it produces carries that flag. **It is not
evidence that distillation helps here, and the gate's refusal is not
overridden because the refusal was wrong.**

## What the separated metrics revealed about the student

This is the finding worth the most, and it contradicts what was predicted
before the metrics were split.

| | |
|---|---:|
| SQL accuracy | 90.16% |
| Numeric answer: correct | 0.0% |
| Numeric answer: **hallucinated** | **84.3%** |
| Numeric answer: absent | 15.7% |
| Prose quotes the right headline figure | 3.3% |
| Prose contradicts the gold rows | 82.6% |
| Behaviour (abstain/refuse/clarify/query) correct | 100% |
| Latency P50 / P95 | 4161 ms / 7822 ms |

The earlier guess was that the 0% numeric accuracy would be mostly *absent* —
a model emitting correct SQL and declining to narrate it. It is the opposite:
on 84% of items the prose states a figure that appears in no row the query
returned.

The cause is structural rather than a training failure. The single-shot
format asks for `{intent, sql, note}` in one generation, so the note is
written **before the query runs**. Any figure in it is necessarily invented
unless the model computes the aggregate correctly in its head. The model is
being asked to state something it cannot know.

Two consequences:

- the SQL assistant should not present the note's figures as answers. The
  server already returns the executed rows and a `verified` flag beside the
  generation, and that flag is now known to be false on most items;
- this is a measured argument for the agentic path, which runs the query and
  sees the rows before answering. It is not a preference for agents; it is
  what the numbers say about a format that asks for a figure too early.

Neither is fixed here. Fixing the format means retraining, and no training
was run today.

## What is here, and what is not

`eval/` holds the evaluation reports with their per-item scores, each stamped
with the precision it was measured in and, for the teacher, the model
revision. `training/` holds each run's metrics and trainer state. `logs/` hold
the run logs with machine paths, accounts and host names replaced by
placeholders before publication.

**No weights.** The teacher and student adapters stay on the GPU machine;
LoRA adapters with their tokenizer files do not belong in Git history and
would be published to Hugging Face instead, which has not been done.
