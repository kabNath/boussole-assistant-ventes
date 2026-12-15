# HTTP API

Everything the interface does, it does through these routes, so anything the
interface can show can also be scripted. All responses are JSON unless stated.

Base URL: `http://127.0.0.1:8000` by default.

If `BOUSSOLE_PASSWORD` is set, every route requires HTTP Basic authentication
with `BOUSSOLE_USER` (default `tester`). If it is not set, the server says so
at startup and should not be exposed.

In `shared` mode the server sets a signed `bsl_owner` cookie on first contact.
Send it back on later requests or you will be treated as a new visitor with no
conversations.

## State

### `GET /api/status`
What the server can currently do.

```json
{"ollama": true, "message": "qwen2.5:7b ready", "model": "qwen2.5:7b",
 "rag": true, "rows": 3651, "date_min": "2023-01-01", "date_max": "2024-12-31",
 "mode": "local", "dataset": "demo_sales", "dataset_path": "demo/demo_sales.db"}
```

`ollama: false` is not an error: the dashboard and the data views work without
it, and only questions fail. A `db_error` key appears instead of the row counts
when the database cannot be read.

### `GET /api/kpis`
Indicators for the reference day — today, or the last day in the data — with
fourteen days of history.

## Asking a question

### `POST /api/chat`
```json
{"message": "revenue by category last month", "session_id": null, "no_cache": false}
```

Responds with `text/event-stream`. Each event is one `data:` line of JSON:

| `type` | Meaning |
|---|---|
| `queued` | another question holds the model; this one is waiting |
| `step` | progress: intent, query written, query run, documents retrieved |
| `final` | the answer, its queries, sources, verification and `trace_id` |
| `error` | the question could not be answered; `message` says why |

The final event carries `verified` and `unsupported`. `unsupported` lists the
figures in the answer that could not be matched against the rows returned.
An answer with a non-empty `unsupported` should be read with that in mind: it
is the product telling you the model wrote a number it did not get from the
data.

## Conversations

| Route | Does |
|---|---|
| `GET /api/sessions?limit=100` | conversations with at least one message, most recent first |
| `GET /api/session/{id}` | one conversation with its messages |
| `PATCH /api/session/{id}` | rename it — `{"title": "..."}` |
| `DELETE /api/session/{id}` | delete it and its messages and traces |

In `shared` mode these are scoped to the owner cookie: another visitor's
conversation reads as absent (`exists: false`, `404`, `ok: false`) rather than
as forbidden, because its existence is not theirs to learn.

## Traces and feedback

### `GET /api/traces?limit=50&bad=false`
Every answered question with its queries, timing, verification result and
feedback. `bad=true` keeps only those that were marked down, failed
verification, or errored — the list to read when something is wrong.

### `POST /api/feedback`
```json
{"trace_id": "...", "score": 1, "note": "", "promote_sql": true}
```
`score` is `1` or `-1`. A `-1` also removes the cached answer, so the same
question is recomputed rather than served again. With `promote_sql`, a
thumbs-up on an answer that ran exactly one verified query adds that
question/query pair to the semantic examples, with the reference date
replaced by a parameter.

## Datasets

| Route | Does |
|---|---|
| `GET /api/datasets` | databases discovered under the project, and which is active |
| `POST /api/dataset` | select one — `{"id": "demo_sales"}` |
| `GET /api/schema` | columns, types, distinct values, nulls |
| `GET /api/preview?limit=20&offset=0` | rows as stored |
| `GET /api/quality` | duplicates, nulls, ranges |

Selection is closed by construction: an id that discovery did not produce does
not resolve, which is what shuts the door on path traversal. In `shared` mode
the choice is recorded against the owner and never assigned to a module-level
name, so it cannot move under another visitor.

## Analytics

| Route | Parameters |
|---|---|
| `GET /api/analytics/overview` | `start`, `end` |
| `GET /api/analytics/series` | `measure`, `grain`, `start`, `end` |
| `GET /api/analytics/by-dimension` | `dimension`, `measure`, `start`, `end`, `limit` |
| `GET /api/analytics/options` | the allowed measures, grains and dimensions |

Measures: `revenue`, `units`, `orders`, `profit`, `avg_basket`.
Grains: `day`, `month`, `year`.
Dimensions: `category`, `region`, `sales_rep`, `sales_channel`,
`payment_method`, `segment`.

Every analytics response carries the `sql` that produced it. That is not a
debugging aid left in by accident: a business figure nobody can trace is a
figure nobody should act on.

With a window given, `overview` compares it against the window of equal length
immediately before. With none, there is nothing before the data, so it
compares the second half of the period against the first and says which it did
in `comparison_kind`. Reporting a change against an empty period would show a
null change on every indicator, which looks like a bug.

## Errors

`400` for an unknown measure, grain or dimension, with the accepted values in
the message. `404` for an unknown dataset or conversation. `401` when a
password is set and not supplied.
