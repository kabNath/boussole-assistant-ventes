# Boussole — local-first AI business intelligence copilot

Ask a sales database questions in plain language, and see the query behind every figure.
Ollama, SQLite, RAG and FastAPI, with the parts that make it a product rather than a demo:
conversation memory and a conversation list, a semantic layer, numerical verification of every
answer, traces, a business dashboard, a data explorer and an evaluation set.

Everything runs on your own machine. Nothing it reads leaves it.

**Start here:** [docs/QUICKSTART.md](docs/QUICKSTART.md) ·
[architecture](docs/ARCHITECTURE.md) · [HTTP API](docs/API.md) ·
[what this release does not do](docs/KNOWN_LIMITATIONS.md) ·
[release notes](docs/RELEASE_NOTES_v0.1.0.md) ·
[data and privacy](docs/DATA_AND_PRIVACY.md) ·
[evaluation protocol](docs/EVAL_PROTOCOL.md) ·
[Windows](docs/RUNNING_ON_WINDOWS.md)

```
question → session (memory) → rewrite into a standalone question → Ollama agent
         → run_sql (read-only) / search_docs (RAG) → number verification
         → answer + trace → user feedback (thumbs up/down) → test set and validated examples
```

## Files

| File | Role |
|---|---|
| `server.py` | Local API (FastAPI, SSE) + web interface `static/index.html` (with the conversation sidebar) |
| `pipeline.py` | Entry point for a question: session → rewrite → agent → verification → trace |
| `chatbot_core.py` | Ollama agent, `run_sql` and `search_docs` tools, number-verification loop (`NUDGE_TEXT`, `VERIFY_RETRY_PREFIX`) |
| `timewindow.py` | Deterministic time resolver ("last month", "two days ago", "December 2023"…) → SQL predicates injected into the prompt, no LLM |
| `memory.py` | Memory: rewriting of follow-ups ("and yesterday?"), recursive summary of long conversations |
| `semantic.py` + `semantic/` | Metric glossary (one definition of revenue, margin…) and validated query examples retrieved by similarity |
| `verify.py` | Every number quoted must exist in a SQL result or in the question / retrieved document excerpts (no LLM judge) |
| `store.py` | Application database `app.db`: sessions (with titles), messages (with metadata), traces, feedback |
| `rag.py`, `ingest_docs.py`, `docs/` | RAG: **ChromaDB** vector index (`chroma_db/`), `nomic-embed-text` embeddings via Ollama, hybrid search (0.7 cosine + 0.3 lexical overlap) |
| `docs/discount_policy.md`, `docs/sales_guide.md`, `docs/category_sheets.md` | The three knowledge documents |
| `load_data.py`, `generate_sample_data.py` | CSV import (Kaggle "Sales Data" or Superstore, columns aligned automatically), demo data with the same schema |
| `run_evals.py` + `evals/cases.json` | Test set (38 cases) and report |
| `evals/cases_heldout.json` | Held-out set (14 new questions, never used to tune prompts/examples); run with `--cases` |
| `test_timewindow.py`, `test_intent.py`, `test_execution_match.py`, `test_verify.py`, `test_margin_guard.py` | Unit tests (no Ollama): time predicates (also executed on `sales.db`), keyword intent routing + refusals, every rule of the SQL result comparison |
| `check_conversations.py` | Self-test of the conversation storage and API (no Ollama needed) |
| `app.py` | Legacy Streamlit interface (optional) |

## Installation

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install .                                  # add ".[rag]" for document questions
boussole demo                                  # synthetic dataset: CSV and database
boussole serve                                 # http://127.0.0.1:8000
```

On Windows, one script does the whole thing — prerequisites, virtual environment,
dependencies, dataset, tests, Ollama, the application, and waiting until it answers:

```powershell
.\deploy\windows\Start-Boussole.ps1
```

The dashboard and the data explorer work with no model at all. Questions need
[Ollama](https://ollama.com/download) and two models, which nothing here downloads for you:

```bash
ollama pull qwen2.5:7b           # writes the queries and the answers (default)
ollama pull nomic-embed-text     # embeddings for retrieval over docs/
python ingest_docs.py            # builds the index; rerun after editing docs/
```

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
