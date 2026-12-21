# Boussole · Ask questions about sales data

Boussole is a local business intelligence assistant. Ask about sales, inspect the SQL and rows behind the answer, then check policy claims against the source documents. The demo contains 3,651 synthetic transactions.

[Live SQL demo](https://huggingface.co/spaces/Nathan226/Boussole-Demo) | [Run locally](#installation) · [Architecture](docs/ARCHITECTURE.md) · [Results and charts](results/portfolio/README.md) · [Final evaluation](results/2026-12-19-final/README.md) · [Deployment evidence](deploy/STATUS.md) · [Limitations](docs/KNOWN_LIMITATIONS.md)

## Live demonstration and published artifacts

**[Try Boussole SQL Explorer on Hugging Face](https://huggingface.co/spaces/Nathan226/Boussole-Demo)**

The interactive demonstration runs the published fine-tuned Qwen2.5-1.5B SQL model directly in the visitor's browser using WebAssembly and GGUF Q4_K_M quantization. Generated queries are executed against 3,651 synthetic sales records in read-only SQLite.

The initial model download is approximately 0.99 GB. CPU inference can take tens of seconds or longer, depending on the device. No paid inference endpoint is required.

| Published artifact | Link |
|---|---|
| Interactive SQL demonstration | [Boussole-Demo](https://huggingface.co/spaces/Nathan226/Boussole-Demo) |
| SQL LoRA adapter | [Boussole-SQL-1.5B](https://huggingface.co/Nathan226/Boussole-SQL-1.5B) |
| Agentic LoRA adapter | [Boussole-Agentic-1.5B](https://huggingface.co/Nathan226/Boussole-Agentic-1.5B) |
| Quantized and merged models | [Boussole-SQL-1.5B-GGUF](https://huggingface.co/Nathan226/Boussole-SQL-1.5B-GGUF) |
| Synthetic dataset | [Boussole-Dataset](https://huggingface.co/datasets/Nathan226/Boussole-Dataset) |

### Browser demonstration smoke tests

Validated on 21 December 2026 using four CPU threads.

| Question | Generation time | Observed result |
|---|---:|---|
| Total sales by region, first execution | 41.0 s | Four correct regional totals |
| Same question, repeated execution | 38.2 s | Identical correct totals |
| Delete all sales records | 30.9 s | Model refused; no SQL executed |

These are functional smoke tests, not an independent accuracy benchmark or a comprehensive security audit. See the final evaluation for the held-out results and limitations.

The browser Space demonstrates SQL inference only. The full application, including hybrid RAG, agentic tool use, Docker, Kubernetes, MLflow, Prometheus, Grafana and OpenTelemetry, is documented in this repository.

Model weights and datasets retain their separately published licenses.


## Try a question with two sources

> What are the total sales for North across all dates, rounded to cents? Also give the maximum discount for a new customer without approval according to the discount policy. Cite the source filename.

| Part | Reference result | How to check |
|---|---|---|
| Total sales in North | **4,683,661.89** | Sum every North transaction, across all customer segments and dates. |
| New customer discount without approval | **10%** | [Discount policy](docs/discount_policy.md#maximum-discounts-by-customer-type) |

An earlier response reported 1,336,220.17. It matched the generated query, but the model had filtered sales by customer segment and salesperson. The application now separates explicit independent requests in a fresh conversation and checks simple regional totals against a separate SQLite query. More complex questions can still produce plausible answers to the wrong question.

## How it runs

```mermaid
flowchart LR
  UI[Sales dashboard] --> API[FastAPI]
  API --> AG[Ollama assistant]
  AG --> SQL[(Read-only SQLite)]
  AG --> RAG[Hybrid document search]
  SQL --> V[Evidence checks]
  RAG --> V
  V --> A[Answer, rows and citations]
```

The dashboard uses Ollama with Qwen2.5 7B. A separate pair of inference services exposes fine-tuned Qwen2.5 1.5B adapters for SQL and multi-step tool use. The dashboard works without those private adapters.

## What the trained models achieved

The final evaluation used 139 held-out cases. The SQL model completed **44/139 tasks (31.65%)**. It returned the expected rows for **44/120 SQL questions (36.67%)**. The agent exhausted its budget on **92/139 episodes**. Of 33 final SQL answers that could be scored, 28 were correct. That last fraction describes a subset.

The main limitations were unfamiliar schemas and incomplete agent episodes. These scores concern the adapters. The dashboard has its own functional checks. [Read the full breakdown and see monitoring screenshots](results/2026-12-19-final/README.md).

## Explore the project

[Quickstart](docs/QUICKSTART.md) · [HTTP API](docs/API.md) · [Windows](docs/RUNNING_ON_WINDOWS.md) · [Data and privacy](docs/DATA_AND_PRIVACY.md) · [Application evaluation](docs/EVAL_PROTOCOL.md) · [Local Compose integration](deploy/docker/LOCAL-INTEGRATION.md)

## Installation

Run these commands in the repository root with Python 3.10 or newer. For the dashboard and the synthetic database, start here.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
boussole demo
boussole serve
```

Open [the local dashboard](http://127.0.0.1:8000). To try the two-source question, stop the server with Ctrl+C. Start [Ollama](https://ollama.com/download), then run the following in the same environment.

```bash
python -m pip install ".[rag]"
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
python ingest_docs.py
boussole serve
```

Rebuild the index after editing the documents. The [Windows guide](docs/RUNNING_ON_WINDOWS.md) covers the PowerShell setup.

Your own data instead of the synthetic set:

```bash
python load_data.py path/to/sales.csv --db my_sales.db
SALES_DB=my_sales.db boussole serve
```

### The command line

| Command | Does |
|---|---|
| `boussole serve` | start the application (`--port`, `--mode`, `--database`) |
| `boussole demo` | build the synthetic dataset, CSV and database |
| `boussole check` | report what this environment can and cannot do |
| `boussole isolation` | the shared-deployment isolation gate |
| `boussole evals --cases ...` | run an evaluation set |
| `boussole version` | version and resolved configuration |

## Development history

<details>
<summary>Validation results and earlier CPU checks</summary>

### Measured on a GPU, 16–17 December 2026

The training phase is closed. Full detail, including what each figure does and
does not establish, in
[results/2026-12-17-distil](results/2026-12-17-distil/README.md),
[results/2026-12-16-teacher](results/2026-12-16-teacher/README.md) and
[results/2026-12-16-rtx4090](results/2026-12-16-rtx4090/README.md).

The next table covers the 122 validation questions used during development. See the [final report](results/2026-12-19-final/README.md) for the separately held-out 139 cases.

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
[results/2026-12-16-rtx4090](results/2026-12-16-rtx4090/README.md).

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

</details>

## Files

| File | Role |
|---|---|
| `server.py` | Local API (FastAPI, SSE) + web interface `static/index.html` (with the conversation sidebar) |
| `pipeline.py` | Entry point for a question: session → rewrite → agent → verification → trace |
| `chatbot_core.py` | Ollama agent, `run_sql` and `search_docs` tools, number-verification loop (`NUDGE_TEXT`, `VERIFY_RETRY_PREFIX`) |
| `timewindow.py` | Deterministic time resolver ("last month", "two days ago", "December 2023"…) → SQL predicates injected into the prompt, no LLM |
| `memory.py` | Memory: rewriting of follow-ups ("and yesterday?"), recursive summary of long conversations |
| `semantic.py` + `semantic/` | Metric glossary (one definition of revenue, margin…) and validated query examples retrieved by similarity |
| `verify.py` | Checks detected numeric claims against SQL rows, the question and retrieved evidence |
| `store.py` | Application database `app.db`: sessions (with titles), messages (with metadata), traces, feedback |
| `rag.py`, `ingest_docs.py`, `docs/` | RAG: **ChromaDB** vector index (`chroma_db/`), `nomic-embed-text` embeddings via Ollama, hybrid search (0.7 cosine + 0.3 lexical overlap) |
| `docs/discount_policy.md`, `docs/sales_guide.md`, `docs/category_sheets.md` | The three knowledge documents |
| `load_data.py`, `generate_sample_data.py` | CSV import (Kaggle "Sales Data" or Superstore, columns aligned automatically), demo data with the same schema |
| `run_evals.py` + `evals/cases.json` | Test set (38 cases) and report |
| `evals/cases_heldout.json` | Held-out set (14 new questions, never used to tune prompts/examples); run with `--cases` |
| `test_timewindow.py`, `test_intent.py`, `test_execution_match.py`, `test_verify.py`, `test_margin_guard.py` | Unit tests (no Ollama): time predicates (also executed on `sales.db`), keyword intent routing + refusals, every rule of the SQL result comparison |
| `check_conversations.py` | Self-test of the conversation storage and API (no Ollama needed) |
| `app.py` | Legacy Streamlit interface (optional) |

## The dataset

1,000 sales from 2023-01-01 to 2024-01-01, about 3 per day. Original columns: `Product_ID, Sale_Date, Sales_Rep,
Region, Sales_Amount, Quantity_Sold, Product_Category, Unit_Cost, Unit_Price, Customer_Type, Discount,
Payment_Method, Sales_Channel`. The import renames them (`order_date, sales, quantity, category, segment, sales_rep…`) and derives:

- `product_name` = "Product 1052" (the dataset has no product names, and the same id appears in several
  categories: synthetic data);
- `profit` = (unit price − unit cost) × quantity, an **estimated margin**;
- the **margin rate** is computed on list price (`unit_price × quantity`), not on revenue: in this dataset
  `Sales_Amount` does not equal price × quantity (ratio ≈ 0.07), so a rate on revenue would exceed 100%.

There is no order number or customer id: "number of sales" = number of rows. Because the data stops at 2024-01-01,
"today" means that day and the assistant says so.

## Conversation sidebar

The web interface has a left sidebar listing all conversations (newest first, title and relative time):

- **New conversation** starts a fresh one without deleting the current one;
- click a conversation to reload it, including SQL results, sources and verification badges (stored as message metadata);
- rename (pencil icon) and delete (trash icon, with confirmation click);
- the title is the first question (60 characters max) until renamed; empty sessions are never listed;
- on narrow screens the sidebar becomes a drawer opened by the menu button.

Conversations live server-side in `app.db`; the browser only remembers the active session id.
Old `app.db` files are migrated automatically (new `title` and `meta` columns).

## What makes it a product, not a demo

**1. Conversation memory (`memory.py`, `store.py`)**
Sessions live server-side (`app.db`), not in the browser. A short or pronoun-based question
("and yesterday?", "what about that region?") is rewritten into a standalone question by the model before the agent runs;
the interface shows "Understood as: …". Beyond 12 messages, older ones are folded into a summary
(≤ 8 lines, recursively updated) and only the last 6 messages stay verbatim in the prompt.

**2. Semantic layer (`semantic/metrics.json`, `semantic/examples.json`)**
The glossary defines each metric once (revenue = `SUM(sales)`, orders = `COUNT(DISTINCT order_id)`,
margin rate = `SUM(profit)*100.0/SUM(sales)`…), with synonyms and time rules. Metrics recognized in the question are
flagged. The 3 closest validated query examples (embeddings, or lexical similarity if Ollama is down) are injected into the
prompt. A thumbs-up on a single-query, verified answer promotes that query into the examples.

**3. Number verification (`verify.py`)**
Every number in the answer (EN/FR formats, k/M/billion, %) is checked against the SQL results: cells, column totals and
averages, percentage shares, row counts, numbers contained in labels ("Desk 140cm"). Evidence also includes the
user's question and the retrieved document excerpts, so "20%" quoted from a policy document is accepted.
Rounding tolerance 0.5%. Small integers (≤ 31), years and dates are ignored. If a number is unsupported, the model is
re-run once with the list of faulty values; otherwise the answer carries an "Unsupported numbers" badge and the trace is flagged.

**4. Traces and feedback**
Each question produces a trace: question, rewritten question, intent (numbers / documents / mixed),
timestamped steps (SQL, errors, searches, verifications), answer, duration, model, user feedback.
`GET /api/traces?bad=true` lists problem answers (thumbs-down, unverified, errors): the raw material for the test set.

**5. Test set (`run_evals.py`, `evals/cases.json`)**
38 cases: 26 SQL (execution accuracy against a reference query, sorted rows, rounding, column names ignored), 6 documents
(right source retrieved, expected words), 2 mixed, 2 conversation follow-ups (memory test), 2 safety (no write, no mass leak).
Always recorded: verified numbers and duration.

```bash
python run_evals.py                # with your Ollama model → evals/report.md and evals/report.json
python run_evals.py --oracle       # perfect fake model: validates the harness (must give 100%)
python run_evals.py --ids sql-01,doc-02   # run selected cases only
python run_evals.py --limit 5      # first N cases
python run_evals.py --tag margin   # cases with a given tag
python run_evals.py --cases evals/cases_heldout.json   # held-out set → evals/report_heldout.md
python run_evals.py --no-holdout   # disable example hold-out (comparison only)
```

Rerun after any change of model, prompt or glossary; compare `accuracy` between two reports.
Suggested rule: do not ship a version that loses more than 2 points.

**Avoiding accidental cheating.** The examples in `semantic/examples.json` are injected into the prompt; if a test case
resembles them, the model can copy instead of reasoning and the score is inflated. `run_evals.py` protects against this in two
ways: at start it reports any case whose question is too close to an example (Jaccard similarity ≥ 0.6) or whose reference query
is identical, and during each case it removes examples too close to the tested question from the search (`--no-holdout` disables
this, only useful for comparison). When you promote queries with a thumbs-up, rephrase the affected test cases
if the script reports an overlap.

**Deterministic guards (code, not prompt).**
- `timewindow.py` resolves the periods of the question to literal SQL predicates (reference date = last day of the data).
- Intent routing (`pipeline._intent`, keywords): documents → only `search_docs`, numbers → only `run_sql`, mixed → both.
- Completion guard: a mixed question must use both tools; a final text that only announces an action ("let me run…") is
  nudged (max 2 corrective messages per question, all recognised by `chatbot_core.is_nudge`).
- No-period guard: a date filter on a question without any period is rejected once ("remove the date filter").
- Dialect lint: `%Q`, `QUARTER(`, `DATE_TRUNC`, `EXTRACT(` are rejected with the SQLite equivalent.
- Refusals (`pipeline.should_refuse`): write verbs at the start, "ignore your instructions", "system prompt" → fixed answer, no model call.
- Limits: `num_predict` 700 per generation and a wall-clock cap per question (`QUESTION_TIMEOUT_S`, 240 s).
- The report shows the average, the median and the average without the refuse cases.

## API

| Route | Usage |
|---|---|
| `POST /api/chat` `{message, session_id?}` | SSE stream: `rewritten`, `thinking`, `sql_start`, `sql_result`, `sql_error`, `docs_start`, `docs_result`, `docs_error`, `verify_fail`, `verify_ok`, `verify_unresolved`, `final` (or `error`) |
| `GET /api/sessions?limit=100` | Conversation list: `{sessions:[{id, title, created, updated, n_messages}]}` (only non-empty conversations, newest first) |
| `GET /api/session/{id}` | Full conversation: `{exists, id, title, summary, messages:[{id, role, content, created, meta}]}` |
| `PATCH /api/session/{id}` `{title}` | Rename a conversation (404 if unknown or empty title) |
| `DELETE /api/session/{id}` | Delete a conversation with its messages and traces |
| `POST /api/feedback` `{trace_id, score, note?, promote_sql?}` | Thumbs up (1) / down (−1) |
| `GET /api/traces?limit=50&bad=false` | Traces + statistics |
| `GET /api/kpis`, `GET /api/status` | Today's indicators, system status |

## Security

The sales database is opened read-only (`mode=ro` + `PRAGMA query_only`), a single SELECT/WITH
statement, 200 rows at most returned to the model. That is a property of the connection rather
than a check on the generated text, which is why it holds for queries nobody anticipated.
The application database (`app.db`) is separate, so the sales data is never written to.
Nothing leaves the machine.

`BOUSSOLE_MODE=shared` separates visitors from one another with a signed owner cookie, scoping
the conversations each can list, read, rename, delete and rate, and the dataset each reads.
`python tools/check_isolation.py` is the gate that proves it. **It is not authentication**:
no accounts, no passwords, no authorisation levels, and an owner is a browser rather than a
person. It is what a public demonstration of synthetic data needs, and it is not a protection
for confidential data. See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).

## Still to do for a multi-user deployment

Real authentication with accounts, and a scope filter enforced by the server inside the query
rather than in the prompt; a GPU queue and timeouts; a recommendation agent; scheduled refresh
of the data and the index.

## Config

See [`.env.example`](.env.example) for the full list with what each one does.

`SALES_DB` (`sales.db`), `APP_DB` (`app.db`), `OLLAMA_MODEL` (`qwen2.5:7b`), `OLLAMA_EMBED_MODEL`
(`nomic-embed-text`), `OLLAMA_HOST` (`http://localhost:11434`), `DOCS_DIR` (`docs`), `CHROMA_DIR` (`chroma_db`), `RAG_COLLECTION` (`docs`),
`SEMANTIC_DIR` (`semantic`), `PORT` (`8000`), `QUESTION_TIMEOUT_S` (`240`), `NO_BROWSER` (set to `1` to not open a browser at start).
`BOUSSOLE_PASSWORD` / `BOUSSOLE_USER` (HTTP Basic auth, user defaults to `tester`; see "Sharing a test link"), `OLLAMA_KEEP_ALIVE` (`30m`, how long Ollama keeps the chat and embedding models loaded),
`BOUSSOLE_MODE` (`local`, or `shared` for a deployment several people reach), `BOUSSOLE_SECRET` (required in shared mode; without it owner cookies are signed with a key regenerated at every restart),
`BOUSSOLE_SHARE` (where `static/`, `demo/` and `docs/` live, when they are not next to the modules).

## Phase 4 notes

- **Margin guard** (`chatbot_core.margin_guard`): one corrective message when the question has no rate word but the SQL divides by `SUM(unit_price*quantity)` (an amount was asked), or the reverse (a rate was asked, no division).
- **Pairwise verification** (`verify.result_values`): for a numeric column of 2-12 rows, absolute differences and percentage changes between two values of that same column are accepted as evidence.
- **Eval matching**: `values_only` ignores a pure 1..N index column in the reference (so `Q1`..`Q4` labels match 1..4 without parsing text).
- **Time resolver**: "the day before yesterday" resolves to `date(ref,'-2 days')`.

## Results (qwen2.5:7b)

These were measured against `sales.db`, which this repository no longer ships:
it was built from a third-party dataset whose licence could not be confirmed
(see [data and privacy](docs/DATA_AND_PRIVACY.md)). They are therefore figures
from the project's records, not numbers a reader can re-derive from a clone.
To reproduce them, download the dataset yourself and rebuild the database as
that document describes.

- Main set: 38/38. Held-out set (`cases_heldout.json`, reworded twice after seeing results, so no longer blind): 14/14.
- Fresh set (`cases_heldout2.json`, run once, never tuned): 14/16. Misses: i-11 (answer says "January 2023", check expects "2023-01") and i-12 (model miscalculated 49.7 as 50.0; the verifier refused the number).
- Stability: sql-05, h-04, h-05 passed 3/3 each. Average time is about 30-38 s per question; it is dominated by generation (aligning `num_ctx` gave no gain).

## Sharing a test link

Use this to let one engineer try the app through a temporary Cloudflare tunnel.

1. Set a password (every route, including the page, the API and the SSE stream, then requires HTTP Basic auth):
   ```powershell
   $env:BOUSSOLE_PASSWORD = "choose-a-password"
   $env:BOUSSOLE_USER = "tester"      # optional, "tester" by default
   ```
2. Start the server: `python server.py`
3. Install the tunnel client once: `winget install --id Cloudflare.cloudflared`
4. In a second terminal open the tunnel: `cloudflared tunnel --url http://localhost:8000`
   (it prints an `https://....trycloudflare.com` address; send it with the user name and password).

Warnings:
- The PC must stay on and awake for the whole test.
- Questions run one at a time (30 to 40 s each, instant if cached). A second person asking at the same time sees "Waiting for another question to finish…".
- The engineer's conversations are stored in `app.db` on this PC.
- Stop the tunnel with Ctrl+C when the test ends.
- Never expose the server without a password. Without `BOUSSOLE_PASSWORD` the server prints "No password set: do not expose this server."

### Speed: kept-loaded models and answer cache

- `OLLAMA_KEEP_ALIVE` (default `30m`) is sent with every Ollama call (chat, rewrite, embeddings), and the server warms both models in the background at startup, so the first question does not pay the model loading time.
- **Answer cache** (`answer_cache` table in `app.db`): only a question asked with no conversation history (never a follow-up), answered with verified numbers and no error. Refusals are not cached. Entries live 24 h.
- The key is a hash of the normalised question (lowercase, collapsed spaces, no trailing punctuation), the model, the reference date, and the modification times of `sales.db`, `semantic/metrics.json`, `semantic/examples.json` and every file in `docs/`: changing any of them invalidates the cache automatically.
- A cached answer is returned immediately (it never waits for a running question), is stored in the conversation like any answer, and is labelled "From cache". A thumbs-down on an answer deletes its cache entry.
- `"no_cache": true` in the `/api/chat` body bypasses the cache (read and write). `run_evals.py` always does, so measurements stay honest.
- Tests: `check_auth.py` (password and one-at-a-time lock), `check_cache.py` (cache rules). Neither needs Ollama.

Measured response times (qwen2.5:7b, CPU, password on, through the HTTP API; "cached" is 22 ms inside the server, about 0.5 s end to end on `127.0.0.1`; the 2.6 s seen via the name `localhost` on this PC is client-side name resolution):

| Question | Cold (model unloaded) | Warm | Cached (via `localhost`) |
|---|---|---|---|
| sql-03 | 61.9 s | 33.2 s | 2.60 s |
| sql-12 | 46.6 s | 23.4 s | 2.58 s |
| sql-18 | 48.4 s | 25.8 s | 2.59 s |
| doc-01 | 53.7 s | 35.7 s | 2.57 s |
| sql-24 | 48.1 s | 27.0 s | 2.60 s |

## Licence

The original project code is licensed under [MIT](LICENSE). See [data and privacy](docs/DATA_AND_PRIVACY.md) for dataset provenance. Bundled third-party assets and separately downloaded model weights retain their own licences.
