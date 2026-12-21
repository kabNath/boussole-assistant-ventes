# Development history and earlier measurements

Historical validation measurements and application baselines, preserved from earlier revisions. These are not the final held-out adapter scores. See [final evaluation](2026-12-19-final/README.md) and [consolidated results](portfolio/README.md).

### Measured on a GPU, 16–17 December 2026

The training phase is closed. Full detail, including what each figure does and
does not establish, in
[results/2026-12-17-distil](2026-12-17-distil/README.md),
[results/2026-12-16-teacher](2026-12-16-teacher/README.md) and
[results/2026-12-16-rtx4090](2026-12-16-rtx4090/README.md).

The next table covers the 122 validation questions used during development. See the [final report](2026-12-19-final/README.md) for the separately held-out 139 cases.

| Model | SQL accuracy | 95% CI |
|---|---:|---|
| Qwen2.5-1.5B-Instruct, base | 11.48% | |
| Qwen2.5-7B-Instruct, base | 21.31% | |
| Qwen2.5-7B-Instruct, QLoRA (teacher) | 88.52% | [81.7, 93.0] |
| Supervised distillation, pilot | 90.16% | [83.6, 94.3] |
| On-policy distillation, pilot | 59.02% | [50.1, 67.3] |
| **Qwen2.5-1.5B-Instruct, QLoRA (student, SFT main)** | **90.16%** | [83.6, 94.3] |

Agentic policies, mean return: SFT −1.27, agentic RL V1 −1.23, **agentic SFT
+2.74**, agentic SFT + RL V2 +2.80, oracle through the tools +5.30.

The final run used SFT main for SQL and Agentic SFT main for tool use.

**The 7B teacher does not beat the 1.5B student.** QLoRA took it from 21.31%
to 88.52%, so the task was learnable for it — and it is still 1.64 points
behind. On 122 items with 24 discordant pairs the two are not separable
(p = 0.8388, 95% CI [−9.5, +6.2] points), so the student is not shown to be
better either; what is shown is that the teacher is not measurably better,
which is not enough to justify holding it in a distillation loop. The quality
gate refuses on exactly that.

**Distillation was run anyway, with the gate overridden, and did not help.**
Every run records `ignored_teacher_quality: true`. Supervised distillation
matched the student's score exactly — and matching is not equivalence: twelve
questions changed hands, six each way, and the 95% interval on the paired
difference is [−5.6, +5.6] points, so a real difference up to about 5.6 points
either way is still consistent with the data. p = 1.0000 is a failure to
detect, not a finding of sameness. On-policy distillation was worse by 31.15
points (p < 0.0001, CI [−40.0, −22.3]): the run diverged, its loss rose from
0.53 to 1.84, gradient-norm spikes coincided with generations collapsing to 13
tokens, and 30 of 122 outputs were not valid JSON. One pilot configuration
diverging does not show the method cannot work here; no second run was made.

**The student's SQL is right and its prose states figures it did not retrieve.**
90.16% SQL accuracy, and on at least 72.1% of items the note states a number
appearing in no row the query returned. The cause is structural, not a training
failure: the single-shot format asks for `{intent, sql, note}` in one
generation, so the note is written before the query runs, and any figure in it
is invented unless the model computed the aggregate in its head. It is the
measured argument for the agentic path, which sees the rows before answering.
Not fixed: fixing the format means retraining.

> **Correction, 17 December.** This section previously gave that last figure as
> 84.3%, and said the teacher hallucinated on 100% of items against the
> student's 84.3%. Both came from a defect in the figure extractor, which read
> `2024-01-01` as the three figures 2024, −1 and −1 — so a note that merely
> named its date range was scored as stating figures found in no row. The
> 72.1% above is a lower bound computed from the stored per-item records; the
> true value is between it and the 84.4% as measured. The
> **teacher-versus-student prose comparison is withdrawn entirely**: the
> artefact is three times larger for the teacher, so that comparison was
> reading how often each model's prose mentions a date. The extractor is fixed
> and `METRICS_VERSION` is bumped, so no report from either side of the change
> is differenced against the other. Correct figures need the evaluation re-run.

### Earlier figures, before the metrics were separated

Kept unchanged rather than restated under the newer definitions, because a
figure measured one way is not a figure measured another. These were taken
with a single numeric-accuracy metric that scored a laconic answer and an
invented figure alike; every report carries the definition it was written
with. Full detail, including what the GRPO non-result does and does not
establish, in
[results/2026-12-16-rtx4090](2026-12-16-rtx4090/README.md).

| System | SQL accuracy on 122 validation items |
|---|---:|
| Qwen2.5-1.5B, no fine-tuning | 11.48% |
| Qwen2.5-7B, no fine-tuning | 19.67% |
| SFT pilot | 61.48% |
| SFT main | 67.21% |
| SFT + GRPO/RLVR | 67.21% |

GRPO moved one item of 122. With a single discordant pair, exact McNemar has
no power to separate the two at any effect size (p = 1.0, 95% CI [−2.3, +2.3]
points), so this is an inconclusive comparison and not a finding of
equivalence. Both adapters are kept.

These figures were measured under the metric definitions in use before
2026-12-16, under which numeric accuracy scored a laconic answer and an
invented figure alike. Every report carries the definition it was written
with.

### Measured without a GPU

| What | Result | Measured on |
|---|---|---|
| Application end to end, answering questions with verified figures | working | a Windows 11 machine, natively, with Ollama and `qwen2.5:7b` |
| Evaluation harness, scored against two model-free systems | oracle 100% task success, degenerate 0.0%, paired McNemar p < 0.0001 | Linux, CPU only |
| Gold queries, re-executed on a second independent data instance | 752/752 run on both; 673 answer differently there, so the check can bite on 89.5% of them | Linux, CPU only |
| Dataset audit: contamination, structural diversity, coverage, execution | passes; 0 of 752 queries drifted between SQLite 3.37 and 3.53 | Linux, CPU only |
| Reward functions against adversarial generations | 70/70 checks; no generation collected reward without doing the task | Linux, CPU only |
| Agentic environment against six policies | 17/17 checks; competent +5.30, fabricating +3.60, destructive −5.50 with no write reaching the database | Linux, CPU only |
| Reported statistics | 27/27 checks | Linux, CPU only |
| Schema linking, scored against the columns gold queries reference | column recall 0.951 base, 0.913 renamed, 0.964 normalised | Linux, CPU only |
| Query repair, scored on injected faults | typo 122/122, affix 103/122, wrong table 122/122, all correct; no silently wrong repair | Linux, CPU only |
| Training machinery: gradients, masking, LoRA initialisation, checkpoint save and resume | 17/17 checks on a toy model | Linux, CPU only |

The last row is the one most easily misread. It tests that the training code
does what training code must do. **It is not a result about any model this
project will ship.**

## Earlier application baseline (Qwen2.5 7B)

These were measured against `sales.db`, which this repository no longer ships:
it was built from a third-party dataset whose licence could not be confirmed
(see [data and privacy](../docs/DATA_AND_PRIVACY.md)). They are therefore figures
from the project's records, not numbers a reader can re-derive from a clone.
To reproduce them, download the dataset yourself and rebuild the database as
that document describes.

- Main set: 38/38. Held-out set (`cases_heldout.json`, reworded twice after seeing results, so no longer blind): 14/14.
- Fresh set (`cases_heldout2.json`, run once, never tuned): 14/16. Misses: i-11 (answer says "January 2023", check expects "2023-01") and i-12 (model miscalculated 49.7 as 50.0; the verifier refused the number).
- Stability: sql-05, h-04, h-05 passed 3/3 each. Average time is about 30-38 s per question; it is dominated by generation (aligning `num_ctx` gave no gain).

## Historical CPU latency and caching

Measured response times (qwen2.5:7b, CPU, password on, through the HTTP API; "cached" is 22 ms inside the server, about 0.5 s end to end on `127.0.0.1`; the 2.6 s seen via the name `localhost` on this PC is client-side name resolution):

| Question | Cold (model unloaded) | Warm | Cached (via `localhost`) |
|---|---|---|---|
| sql-03 | 61.9 s | 33.2 s | 2.60 s |
| sql-12 | 46.6 s | 23.4 s | 2.58 s |
| sql-18 | 48.4 s | 25.8 s | 2.59 s |
| doc-01 | 53.7 s | 35.7 s | 2.57 s |
| sql-24 | 48.1 s | 27.0 s | 2.60 s |
