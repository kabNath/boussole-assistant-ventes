# Architecture

Boussole answers questions about a sales database in plain language, and makes
every figure in the answer traceable to the query that produced it. This
document says how, and why each piece is where it is.

## The shape of it

```
browser  ──►  server.py (FastAPI)  ──►  pipeline.py
                  │                        │
                  │                        ├─► chatbot_core.py ─► Ollama (qwen2.5:7b)
                  │                        │        │
                  │                        │        └─► sales database (SQLite, read-only)
                  │                        ├─► rag.py ──► Chroma + nomic-embed-text ─► docs/
                  │                        ├─► verify.py   every number against the rows
                  │                        └─► store.py ──► app.db (conversations, traces)
                  │
                  ├─► analytics.py ─► the dashboard's figures, no model involved
                  └─► datasets.py  ─► which databases exist, their schema and quality
```

Two paths reach the same database and never meet:

* **The assistant path** turns a question into SQL with a language model, runs
  it, and writes an answer. It is the interesting one and the fallible one.
* **The analytics path** runs fixed, parameterised queries from an allow-list.
  No model is involved, so the dashboard is correct by construction and keeps
  working when Ollama is not running.

## Why the model never touches the schema directly

`chatbot_core.py` opens the sales database with `file:...?mode=ro` and
`PRAGMA query_only = ON`. Whatever the model writes, the connection cannot
write. That is a property of the connection, not a check on the generated
text, which is what makes it hold for queries nobody anticipated.

`analytics.py` goes further: `DIMENSIONS`, `GRAINS` and `MEASURES` are the only
place a column name can enter a query string, so a dimension chosen in the
interface can never become an injection. A name outside those maps does not
resolve and the request is refused.

## Why every answer is verified

A language model that writes plausible SQL also writes plausible numbers. So
after the query runs, `verify.py` extracts every figure from the answer text
and checks it against the rows that came back. A figure with no support is
reported as unsupported rather than quietly shown.

This is the part most worth knowing about the product: the model's fluency is
not treated as evidence.

## Why conversations are stored apart

`store.py` writes to `app.db`: conversations, messages, traces, feedback and
the answer cache. The sales database is never written to. The two can
therefore live on different media with different backup and retention rules,
and a corrupted application database costs no business data.

## Deployment mode

`sharing.py` holds the difference between the two ways the application runs.

* `local`, the default, is the product as designed: one person at the
  keyboard, every conversation theirs, the owner is `None` and every store
  function reads that as "no restriction".
* `shared` is for a deployment several people reach. Each browser gets a signed
  owner cookie, which scopes the conversations it can list, read, rename,
  delete and rate, and the dataset it reads. The active dataset is a
  `ContextVar` consulted by `cc._connect()`, so one visitor's selection cannot
  change what another is reading mid-request.

`sharing.py` says plainly what this is not: there are no accounts and no
passwords, and a cookie owner is a browser rather than a user. It separates
visitors from one another, which is what a public demonstration of synthetic
data needs. It is not a protection for confidential data.
`tools/check_isolation.py` is the gate that proves the separation holds.

## The answer cache

An identical question with no conversation history is answered from
`answer_cache` rather than recomputed, because a local model takes tens of
seconds. The key carries the question, the model, the reference date, the
dataset path and its modification time: change the data and the key changes
with it. A thumbs-down deletes the cached entry, so a wrong answer is not
served twice.

## What runs where

| Piece | Where | Needs a model |
|---|---|---|
| Dashboard, data explorer, schema, quality | server + SQLite | no |
| Question to SQL, answer writing | Ollama, locally | yes |
| Retrieval over `docs/` | Chroma + embeddings, locally | yes |
| Numerical verification | `verify.py` | no |
| Evaluation | `run_evals.py` | yes |

Everything that does not need a model is what the online demonstration can
run in a browser, and what continuous integration can check on a runner.
