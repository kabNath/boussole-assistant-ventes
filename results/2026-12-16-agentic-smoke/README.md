# Agentic RL smoke run, 16 December 2026

The first agentic reinforcement learning on real weights. It is kept because
it failed informatively.

| | |
|---|---|
| Model | Qwen2.5-1.5B-Instruct, NF4, LoRA rank 32 |
| Trainable parameters | 36,929,536 |
| Updates | 10, over 40 episodes |
| Updates with a non-zero gradient | 9 |
| Duration | 2876 s |

## What happened

Every one of the 40 episodes ended in `budget_exhausted`. Returns improved
from about −1.10 to about −0.45 across the ten updates, and the policy
answered nothing. On 12 validation questions afterwards:

| | SFT | SFT + agentic RL |
|---|---:|---:|
| Mean return | −0.93 | −0.87 |
| Tool use | 83.3% | 100% |
| SQL attempts | 0 | 3 |
| Budget exhausted | 100% | 100% |
| Recovery after an error | none | none |
| Missions completed | 0 | 0 |

The rising return is the policy learning to stop incurring penalties, not
learning to answer. That is what a reward can teach when no good trajectory
has ever been sampled.

## Why, with the causes found afterwards

**The question disappeared after the first step.** It was present only in the
observation returned by `reset()`; every later observation carried the result
of the action and nothing else. From the second step the policy was being
asked to continue a task whose statement was gone.

**The policy never saw its own results.** The prompt history carried the
model's own previous actions but not the observations they produced, so the
rows a query returned were invisible at the next step. Grounding an answer in
evidence was not merely hard; it was impossible.

**The token budget was never charged.** Nothing incremented `spent["tokens"]`,
so that limit could only be reached by writing the counter directly.

**`verify` was advertised with one argument and implemented with another.**
The system prompt offered `verify {"figures": [...]}` while the handler took
`claim`.

All four are fixed, and each is now locked down by a test.

## What the scripted policies' 0% turned out to be

The scripted baselines executed queries and still scored 0% final-answer
accuracy, which could have meant a broken environment. It did not. A policy
that runs the gold query through the tools and answers with its rows scores
**100% final-answer accuracy and a mean return of +5.30** on the same items,
with `verify` firing and the budget never exhausted. The environment's
terminal rewards, correctness check, numeric fidelity and two-instance SQL
check all work. The scripted policies score 0% because they emit a fixed
query regardless of the question — they answer the wrong question.

## What this run does not establish

Nothing about whether agentic RL helps. The policy was trained in an
environment where the task was invisible, so the run measures the defect and
not the method. It is not re-run and not counted as a result; the pilot and
main runs start from the fixed environment, and from an agentic SFT adapter
that has been shown the behaviour first.
