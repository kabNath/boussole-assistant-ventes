# Agentic RL, after the environment fixes — 16 December 2026

Measured on the same 12 validation questions, same budget, same environment.

| Policy | Mean return |
|---|---:|
| SFT | −1.27 |
| Agentic RL V1 (before the fixes) | −1.23 |
| **Agentic SFT main** | **+2.74** |
| Agentic SFT + agentic RL V2 | +2.80 |
| Oracle through the tools | +5.30 |

Agentic SFT and RL V2 both exhausted the budget on 41.67% of episodes and
recovered from an error in none.

## What this shows

The demonstrations did the work. Agentic SFT moved the policy from −1.27 to
+2.74; the reinforcement learning on top of it added 0.06, on 12 items. That
ordering was the hypothesis behind building the demonstrations at all --
reward can shape behaviour a policy has sampled and cannot invent an
eight-step tool sequence in an unfamiliar format -- and it held.

**The +0.06 from RL V2 is not a result.** Twelve items cannot separate two
policies that close; no split of the discordant pairs available at that sample
size reaches significance. What can be said is that RL did not harm the
policy, and that the gain, if any, is smaller than this measurement can see.

Agentic SFT main is kept as the provisional candidate. No further agentic RL
for now.

## What is still wrong

Budget exhaustion on 41.67% of episodes, down from 100%, and no successful
recovery after an error in any episode. The demonstrations include recovery
trajectories -- a query the database rejected, then a repair -- so the
capability was shown. It is not being used. That is the next thing to look at,
and it is not fixed by more reinforcement learning.

The gap to the oracle (+2.74 against +5.30) is the headroom the environment
allows. The oracle is given the gold query, so it is a ceiling and not a
target, but the distance says the policy is failing at the task rather than at
the measurement.
