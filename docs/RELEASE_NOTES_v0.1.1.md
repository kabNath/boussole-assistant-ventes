# Boussole v0.1.1

A reliability release. v0.1.0 worked; it could not reliably prove that it
worked, and the difference cost a day.

## The defect this release exists for

The isolation gate waited for the server to start by polling `/api/status`
with a two-second timeout. That route asks Ollama whether the model is loaded,
which costs a round trip to another process. Measured natively on Windows:

```
Automated server response time: 2.531418 s
Manual server response time:    2.526122 s
Original HTTP timeout:          2 s
```

Every poll timed out. The gate reported a failure against a server that was
running correctly, and the setup script reported a failure too. Raising the
timeout made every isolation assertion pass, with no source change and no
assertion removed — which is how we know the server was never the problem.

A probe that waits on the model is timing the model.

## What changed

**Three endpoints for three questions.**

| Route | Answers | Does |
|---|---|---|
| `GET /health` | is the process alive and serving? | no I/O at all, measured at 1 ms |
| `GET /ready` | can it answer? | opens the database, counts rows; 503 when it cannot |
| `GET /api/status` | the full picture | asks Ollama too — for people, not for probes |

`/ready` deliberately ignores the language model: the dashboard, the data
views and every analytics route work without one, so a missing model does not
make the server unready. Verified against an empty database: 503 with *the
sales table is empty*.

**Waiting is against a wall-clock deadline**, 90 seconds by default
(`BOUSSOLE_STARTUP_DEADLINE_S`), rather than a fixed number of attempts. A
slow machine is now slow rather than failed, and the gate reports how long the
server took.

**The server subprocess writes to a file, not a pipe.** A pipe nobody drains
fills its buffer and deadlocks the very server being waited for, and reading
it only after the process exits gives nothing while it is still running —
which is exactly when the output is wanted. On any failure the last 25 lines
are printed. The Windows script keeps timestamped logs under `logs/`.

**Retrieval detection was wrong in three places.**
`rag.index_exists()` returns `False` for three unrelated situations — chromadb
not installed, index never built, index empty — and a bare `False` sends
people to rebuild an index when the package is missing. `/api/status` now
carries `rag_message` saying which. The Windows script looked for a directory
named `chroma` while `CHROMA_DIR` defaults to `chroma_db`, so it never found
the index and rebuilt it on every run; it asks the project now, and checks
again after building rather than trusting an exit code. chromadb presence was
detected by matching `yes` in stdout, which an import printing telemetry could
satisfy; it is an exit code now, and reports the version.

**Missing-origin detection** matched the word `fatal` in git's output, which
depends on git's locale and on stderr being merged. It is an exit code now.

## New: end-to-end checks you can run

`tools/check_integration.py` runs natively on Windows, against a server it
starts:

* the probes, including a measurement that fails if `/health` ever stops being
  cheap — the defect above, caught by construction;
* the dashboard, the data views, and that the dashboard's revenue **equals**
  the revenue a direct query returns;
* with Ollama reachable, real questions through the real pipeline:
  a text-to-SQL answer whose figure must match what SQL returns and whose
  verification flag must be set; a document question that must cite sources
  and give the documented 20% ceiling; a follow-up that must be rewritten into
  a standalone question; and a deletion request that must be refused without a
  write statement reaching the database.

Receiving an answer proves nothing. These assert what is in it.

## The setup script

New switches: `-Integration`, `-Docker`, `-EvalSet dev|val|test`,
`-StartupTimeoutSec`. It builds **and runs** the container image when asked,
because a built image is not a working one. A PowerShell 5.1 guard was added
and the one 7-only construct removed: 5.1 ships with Windows and the failure
mode is a parse error with no useful message.

## The online demonstration now answers questions

It had a dashboard and no assistant, because a static page has no model. It
has one now, and the page is explicit about what that means: **the model is
Claude**, reached through the artifact runtime, because a web page cannot
reach an Ollama on your machine. Boussole itself runs `qwen2.5:7b` locally.

Everything around the model is the product's own shape and runs for real: one
SQL query is generated, refused unless it is a single read, executed against
the synthetic database in the browser, and then **every figure in the answer
is checked against the rows that came back**. A figure that cannot be matched
is reported rather than shown as established.

## Upgrading

Nothing to do. No data format changed, no configuration changed, and
`BOUSSOLE_MODE=local` behaves exactly as before. The v0.1.0 tag is preserved.

## Still true from v0.1.0

Everything in `docs/KNOWN_LIMITATIONS.md`, less the two items this release
closes. Read it before relying on any of this.
