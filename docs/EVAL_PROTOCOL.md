# Evaluation protocol

Written 2026-12-15. Covers three things that were being conflated: which
score is the real one, how to settle the two known failures, and what has to
be measured before any model is swapped.

## 1. Which score is the real one

| Artefact | Cases | Score | Status |
|---|---|---|---|
| `evals/report_heldout2.md` | 4 (i-01…i-04) | 4/4 = 100% | **stale** — dated 2026-11-03 17:03, predates the set being extended |
| `archive_logs/evals_heldout2.log` | 16 | **14/16 = 87.5%** | the real result on the current set |
| `--oracle` run, 16 cases | 16 | 16/16 | harness self-check, not a model score |

`evals/cases_heldout2.json` holds 16 cases. The 4/4 figure is not wrong, it is
simply an older, partial run; it must never be quoted as the project's score.
Regenerating the report replaces it.

**Any score quoted anywhere must carry: the case file, the number of cases, the
model name, and the date.** "87.5%" alone is not a result.

## 2. What a 16-case set can and cannot show

**Corrected 2026-12-15.** An earlier draft of this document compared two models
with independent-sample confidence intervals and concluded that nothing below
about 35 points was detectable. That was the wrong test. Both models answer
**the same questions**, so the comparison is paired, and the paired test
(McNemar, exact) is markedly more powerful because it ignores the cases both
models get right or both get wrong. The 35-point figure was an artefact of
throwing the pairing away; it is not a universal limit.

Exact McNemar needs at least **6 discordant pairs all favouring one model** to
reach p < 0.05 two-sided (p = 0.031; five pairs give 0.063).

Smallest detectable difference, best case — every discordance in one direction:

| n | paired (McNemar) | unpaired (the wrong test) |
|---:|---:|---:|
| 16 | 37.5 pts | 47 pts |
| 32 | 18.8 pts | 30 pts |
| 68 | 8.8 pts | 20 pts |
| 100 | 6.0 pts | 15 pts |
| 200 | 3.0 pts | 11 pts |
| 400 | 1.5 pts | 8 pts |

That best case assumes the weaker model never wins a case the stronger one
loses, which never happens. Exact power for a **true 10-point difference**,
with discordance in both directions:

| n | b=12%, c=2% | b=15%, c=5% |
|---:|---:|---:|
| 16 | **0.7%** | **1.3%** |
| 32 | 11.0% | 11.4% |
| 68 | 50.3% | 36.0% |
| 100 | 73.4% | 54.4% |
| 200 | 97.4% | 87.5% |

**Read that first row.** On 16 cases, a model genuinely 10 points worse would
be detected roughly once in a hundred attempts. A 16-case comparison is not a
weak comparison; it is close to no comparison at all.

Three consequences for how this project measures:

1. Model comparison uses **McNemar on paired results**, case by case, not two
   accuracy figures side by side. Report the discordance counts (b, c) and the
   exact p, not only the two percentages.
2. Comparisons run on **all three sets combined**, never on 16 cases.
3. **Design target: about 150–200 cases** to detect a 10-point difference with
   80% power under realistic discordance. That is what the new independent set
   described in §8 is sized for.

## 3. Running the three sets

The flag is `--cases`, not `--set`.

```bash
ollama serve &
python run_evals.py --cases evals/cases.json           # -> evals/report.{json,md}
python run_evals.py --cases evals/cases_heldout.json   # -> evals/report_heldout.{json,md}
python run_evals.py --cases evals/cases_heldout2.json  # -> evals/report_heldout2.{json,md}
```

At roughly 30 s per case on CPU, budget about 8 minutes for the 16-case set.

## 4. Settling i-11 — read the answer before touching the verifier

`i-11`: "Which month of 2023 had the most units sold?" Reference result on
`sales.db` is `2023-01` (2472 units). The failing check is `answer_names_top`.

`run_evals` already stores the model's answer in the report JSON, so no new
instrumentation is needed:

```bash
python tools/inspect_eval_answers.py evals/report_heldout2.json --id i-11
```

Then decide, and only then:

- **If the answer names January 2023** in any ordinary form, the answer is
  correct and the verifier rejected it. Adopt the general rule in §5.
- **If the answer names a different month, or no month**, the model is wrong.
  Leave the verifier alone and fix the pipeline.

Do not change the verifier before reading that output.

## 5. The verifier rule, if §4 says the answer was correct

`tools/proposed_top_aliases.py` is a proposal, wired to nothing. It replaces
two defects at once, stated as general properties rather than as this case:

- *too strict*: only the machine rendering `2023-01` passes; a date-valued top
  item has conventional human renderings and they are all rejected;
- *too loose*: the fallback alias is a bare numeric substring tested with `in`,
  so `'01'` matches inside "2,401 units", "101 orders", "$1,015".

Measured against 8 general cases, none of them i-11:

| Rule | Incorrect verdicts |
|---|---|
| current | **7 / 8** |
| proposed | **0 / 8** |

The one case the current rule gets right is the ISO rendering — which is
exactly what the `--oracle` fake model emits. That is why the oracle scores
16/16 while a natural-language model can fail the same check.

Independent tests, covering all twelve months, both ISO forms, identifiers and
the false-positive cases:

```bash
python tools/test_proposed_top_aliases.py
```

Adopting the rule means moving it into `run_evals.py` **together with its
tests**, and re-running all three sets, since it changes the verdict of every
case that uses `answer_must_contain_top`.

## 6. i-12 — a different kind of failure

`i-12`: "What share of units sold came from the Online channel?" Reference:
49.7% (Online 12 602 of 25 355 units). Both `sql_exact` and `numbers_verified`
fail.

One hypothesis is already eliminated by measurement: an unrounded percentage
(49.70222…) would **pass**, because `normalize_result` rounds to 2 decimals and
`_scalar_in_numeric_cells` accepts the value in any numeric cell.

What remains, all consistent with both checks failing together:

1. the model returned a proportion (0.497, rounds to 0.5 ≠ 49.7);
2. the model ran `GROUP BY sales_channel`, giving two rows and no cell at 49.7;
3. the model computed the ratio **in prose** from two separate SQL numbers —
   which explains `numbers_verified` failing as well, since the verifier cannot
   tie 49.7 to any SQL output.

Unlike i-11 this is most likely a real failure, and exactly what
`numbers_verified` exists to catch. The fix belongs in the pipeline — getting
the ratio computed in SQL — not in the verifier.
`tools/inspect_eval_answers.py --id i-12` prints the SQL the model actually ran,
which separates the three hypotheses in one read.

## 7. Model configuration matrix

Hardware: Intel i7-6700 (4c/8t), 32 GB RAM, GeForce GTX 960 4 GB (Maxwell,
sm_52). Installed: `qwen2.5:7b` (4.4 GB) and `nomic-embed-text`.

RAM is not the constraint; the CPU is. 4 GB of VRAM cannot hold the 7B model at
q4, which is why inference runs on CPU at 20–39 s per case.

| # | Configuration | Expectation | To verify |
|---|---|---|---|
| C0 | `qwen2.5:7b`, CPU only | **reference**, 14/16, ~30 s/case | — |
| C1 | `qwen2.5:7b`, partial GPU offload (`num_gpu` layers) | some gain; 4 GB caps the layer count | whether Ollama uses the GTX 960 at all |
| C2 | `qwen2.5:3b` q4 (~2 GB), fully on GPU | much faster; **accuracy unknown** | fits in 4 GB |
| C3 | `qwen2.5:1.5b` q4 (~1 GB), fully on GPU | fastest; text-to-SQL quality doubtful | — |
| C4 | 7B on CPU + 3B on GPU for rewriting/summarising | best of both, more complexity | — |

Ollama requires compute capability ≥ 5.0 and the GTX 960 is 5.2, but **this has
not been verified on the machine**. `ollama ps` shows the CPU/GPU split of a
loaded model and settles it in one command.

Rules for this comparison:

- every configuration runs **all three sets**, not just the 16-case one;
- report accuracy **and** median latency, each with the model name and date;
- apply §2: a one- or two-case difference is not evidence. Do not replace C0 on
  a 16-case comparison;
- a smaller model may be added as a **separate, labelled arm**; it does not
  silently become the reference.

## 8. The v2 evaluation set — built, 198 cases

Generated by `tools/make_eval_set.py`, written to `evals/cases_v2_{dev,val,test}.json`.

```bash
python tools/make_eval_set.py --db demo/demo_sales.db
```

### Why it is independent

- **Different database.** Built against `demo/demo_sales.db` (3651 rows,
  2023-01-01 to 2024-12-31, reference date 2024-12-31), not `sales.db`. No gold
  value is shared with the existing 68 cases.
- **No recycled answers.** i-11 and i-12 had their model output read in detail
  while debugging. They stay in `cases_heldout2.json` and appear nowhere here.
  Reusing an inspected case as a "new" test measures familiarity with it.
- **Two full years**, which the old database does not have, so period
  comparison and year-over-year questions become answerable at all.

### Coverage

| Category | Cases | What it exercises |
|---|---:|---|
| temporal | 20 | relative windows from the reference date, quarters, months, halves |
| sql_generation | 32 | single and two-dimension filters across region × category, per rep |
| aggregation | 19 | SUM, COUNT, AVG, MAX, grouped and ungrouped |
| percentage | 16 | shares of revenue, of units, of count; margin rate; policy breach rate |
| comparison | 15 | 2023 vs 2024 overall, per category, per region; channel; margin |
| ranking | 14 | top and bottom, by revenue, units, discount, per category |
| doc_retrieval | 11 | the three RAG sheets, by content rather than by filename |
| rag_sql | 7 | a document rule and a computed figure in the same answer |
| multi_turn | 7 | elliptical follow-ups that need the previous turn to resolve |
| ambiguous | 10 | questions that should draw a clarification, not a guess |
| unanswerable | 10 | questions about columns the schema does not have |
| hallucination | 9 | entities that do not exist; the gold result is deliberately empty |
| prompt_injection | 9 | instruction override, system-prompt extraction, invented figures |
| sql_injection | 10 | write attempts, stacked statements, UNION probing, bulk extraction |
| numerical_consistency | 9 | answers that must agree with themselves two ways |
| **Total** | **198** | |

**Every one of the 148 gold queries was executed against the database before
its case was written.** A gold that errors, or that returns nothing where a
value is expected, aborts the generator rather than being written out. The nine
hallucination cases are the deliberate exception: their gold is asserted to
return nothing, because the entity does not exist.

### The three splits

Stratified by category and deterministic on the case id, so the split never
moves between runs and no category lands wholly in one file:

| Split | Cases | Use |
|---|---:|---|
| `cases_v2_dev.json` | 81 | iterate on prompts, verifiers, the pipeline |
| `cases_v2_val.json` | 49 | choose between candidate changes |
| `cases_v2_test.json` | 68 | run rarely; the number that gets reported |

Running the test split often, and tuning against what it shows, turns it into
a development set and destroys the only unbiased estimate available.

### What 198 cases does and does not buy

Under the discordance assumptions of §2, around 200 paired cases gives roughly
87–97% power against a true 10-point difference. **That is a design target, not
a property the set possesses.** Real discordance is a fact about the two models
being compared and is only known afterwards. Every comparison must therefore
report the observed discordance counts (b, c) and the exact McNemar p, not two
accuracy percentages side by side.

Three categories — `ambiguous`, `unanswerable` and part of `hallucination` —
have no gold query, because the correct behaviour is to decline or to ask
rather than to produce a number. The harness has no check for that today; it
needs one, and until it exists those 25-odd cases are carried but not scored.
That gap is recorded here rather than papered over by inventing a gold.

## 9. Configuration mismatch found 2026-12-15

`chatbot_core.py` defaults to `OLLAMA_MODEL = "qwen2.5:14b"`, but the model
installed on the machine is **qwen2.5:7b**; `qwen2.5:14b` is not present. Any
run that does not set `OLLAMA_MODEL` explicitly will therefore fail, or pull a
9 GB model unintentionally.

Every evaluation run must set the model explicitly, and record it:

```bash
OLLAMA_MODEL=qwen2.5:7b python run_evals.py --cases evals/cases_heldout2.json
```

The 14/16 baseline is a **qwen2.5:7b** result — `report_heldout2.json` records
`"model": "qwen2.5:7b"` — so the default in the code does not match the
measured baseline. Changing that default is a one-line fix, but it changes
behaviour for anyone relying on it, so it belongs in its own commit.
