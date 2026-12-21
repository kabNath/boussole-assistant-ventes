# Architecture

Boussole answers questions about a sales database in plain language, and makes
every figure in the answer traceable to the query that produced it. This
document says how, and why each piece is where it is.

## Request paths

```mermaid
flowchart TB
  subgraph app["Local application · port 8000"]
    U[Browser] --> F[FastAPI]
    F --> D[Fixed dashboard queries]
    F --> P[Session and intent routing]
    P --> L[Ollama · Qwen2.5 7B]
    L --> Q[Read-only SQL]
    L --> R[Chroma and nomic-embed-text]
    Q --> V[Numeric checks and citations]
    R --> V
    V --> S[(Session and trace store)]
    D --> DB[(Synthetic sales)]
    Q --> DB
  end
  subgraph services["Separate adapter services"]
    C[API client] --> SQL[SQL · 8080]
    C --> AG[Agent · 8081]
    SQL --> T[OTLP collector]
    AG --> T
    SQL --> M[Prometheus]
    AG --> M
    M --> G[Grafana]
  end
```

The dashboard runs fixed, parameterised queries without Ollama. The assistant chooses tools and shows its evidence. The two adapter services expose their own HTTP endpoints. MLflow holds training summaries separately. The local collector uses a debug exporter, so the Grafana metrics do not constitute a trace archive.

## Why the model never touches the schema directly

`chatbot_core.py` opens the sales database with `file:...?mode=ro` and
`PRAGMA query_only = ON`. Whatever the model writes, the connection cannot
write. That is a property of the connection, not a check on the generated
text, which is what makes it hold for queries nobody anticipated.

`analytics.py` goes further: `DIMENSIONS`, `GRAINS` and `MEASURES` are the only
place a column name can enter a query string, so a dimension chosen in the
interface can never become an injection. A name outside those maps does not
resolve and the request is refused.

## What verification covers

The application checks detected numeric claims against SQL rows, question text and document excerpts. A query can still answer the wrong question. For a fresh, explicit two-part request the router can isolate the numerical clause from the policy clause. For simple regional totals the application compares the number with an independent parameterised query. A dependent request or follow-up stays in the normal conversational path.

The [regression cases](../test_mixed_scope.py) exercise SQLite with controlled tool calls. The [deployment report](../results/2026-12-19-final/README.md) describes the separate live test with Ollama.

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
| Retrieval over three business documents by default | Chroma + embeddings, locally | yes |
| Numerical verification | `verify.py` | no |
| Evaluation | `run_evals.py` | yes |

CPU CI checks the model-free application and training machinery. The current Hugging Face Space additionally runs actual quantized SQL inference in the browser; it does not run the full RAG or agentic stack.

## RAG and application behavior

Default retrieval is limited to `category_sheets.md`, `discount_policy.md` and `sales_guide.md`; technical documentation is not a business policy source. Hybrid search re-ranks embedding candidates with lexical overlap. Custom folders are an explicit opt-in. See [Quickstart](QUICKSTART.md).

The sidebar persists sessions, SQL rows, citations and verification metadata. Follow-up rewriting and memory, the semantic layer, time-window resolution, number checks, feedback and the answer cache support the assistant. See [HTTP API](API.md) and [known limitations](KNOWN_LIMITATIONS.md). The optional Streamlit interface and model-free legacy dashboard are retained as historical alternatives, not as the live model demo.
