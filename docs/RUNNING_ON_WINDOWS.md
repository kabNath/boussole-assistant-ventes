# Running Boussole on Windows

One reproducible procedure for everything that cannot run anywhere else.
Written 2026-12-15 for a historical Windows workstation (Intel i7-6700, 32 GB RAM,
GeForce GTX 960 4 GB, Windows 11 Pro 24H2).

## What needs this machine, and why

| Operation | Why it cannot run elsewhere |
|---|---|
| Any evaluation run | Ollama serves on `localhost:11434` of this machine; nothing outside it can reach that port |
| Reading a model's actual answer (i-11, i-12) | requires an evaluation run |
| Model comparison (C0–C4) | requires Ollama, and VRAM/RAM figures are properties of this machine |
| Serving the application for a demonstration | same |
| Rebuilding the RAG index | `ingest_docs.py` calls the embedding model through Ollama |

Everything else — generators, verifiers, unit tests, the oracle harness check,
documentation, packaging — runs anywhere, and is already done elsewhere.

## 0. One-time setup

```powershell
cd "C:\Users\<you>\Desktop\boussole-assistant-ventes"
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Check the environment before anything else

```powershell
python tools\check_environment.py
```

It reports packages, the database with its row count and period, Ollama with
both models, the RAG index and the three case files. It installs nothing and
downloads nothing; each failure prints the command that fixes it. Exit code 0
means ready.

Expected on this machine: `qwen2.5:7b` and `nomic-embed-text` present.
`qwen2.5:14b` is **not** installed and is no longer the default — see §5.

## 2. Run the three evaluation sets

```powershell
$env:OLLAMA_MODEL = "qwen2.5:7b"
$env:SALES_DB     = "sales.db"

ollama serve        # in its own window, if not already running

python run_evals.py --cases evals\cases.json            # 38 cases
python run_evals.py --cases evals\cases_heldout.json    # 14 cases
python run_evals.py --cases evals\cases_heldout2.json   # 16 cases
```

The flag is `--cases`, not `--set`. At roughly 30 s per case on CPU, budget
about 20 minutes for 38 cases, 7 for 14, 8 for 16 — around 35 minutes in all.

Reports are written to `evals/report.{json,md}`,
`evals/report_heldout.{json,md}`, `evals/report_heldout2.{json,md}`.
`report_heldout2.md` currently holds a **stale 4-case run**; this replaces it
with the real 16-case result.

## 3. Settle i-11 and i-12

```powershell
python tools\inspect_eval_answers.py evals\report_heldout2.json --id i-11
python tools\inspect_eval_answers.py evals\report_heldout2.json --id i-12
```

This prints the model's own answer and the SQL it ran. Read i-11's answer
**before** touching any verifier — the decision procedure is in
`docs/EVAL_PROTOCOL.md` §4 and §5. If the answer names January 2023 correctly,
the proposed general rule in `tools/proposed_top_aliases.py` applies; then
re-run all three sets with the old and the new verifier and report both.

For i-12, the printed SQL separates the three remaining hypotheses in one read.

## 4. Model comparison

Run every configuration against all three sets, record accuracy **and**
latency, and compare with a paired test. Never swap the reference model on a
16-case result: `docs/EVAL_PROTOCOL.md` §2 shows why.

```powershell
foreach ($m in @("qwen2.5:7b", "qwen2.5:3b", "qwen2.5:1.5b")) {
  $env:OLLAMA_MODEL = $m
  foreach ($c in @("cases", "cases_heldout", "cases_heldout2")) {
    python run_evals.py --cases "evals\$c.json"
    Copy-Item "evals\report_$($c -replace '^cases_?','').json" `
              "evals\compare\$m`_$c.json" -Force
  }
}
```

Pull a model only deliberately: `ollama pull qwen2.5:3b` (about 2 GB).
Nothing in the application downloads a model on its own.

Record alongside each run: `ollama ps` (CPU/GPU split and VRAM), peak RAM from
Task Manager, and the wall-clock time the harness prints.

## 5. The GTX 960, honestly

4 GB of VRAM cannot hold `qwen2.5:7b` quantised (4.4 GB), which is why
inference runs on CPU at 20–39 s per case. Partial offload is worth trying:

```powershell
$env:OLLAMA_NUM_GPU = "20"    # layers on the GPU; tune downward if it fails
ollama ps                      # shows the actual CPU/GPU split
```

A 3B model at q4 (~2 GB) does fit in 4 GB. That makes it faster, not better:
treat it as a separate labelled arm, never as a silent replacement.

## 6. Serve the application

```powershell
$env:BOUSSOLE_USER = "<your-username>"
$env:BOUSSOLE_PASSWORD = "<choose one>"   # never commit this
$env:SALES_DB = "demo\demo_sales.db"      # synthetic data, for a demonstration
python server.py
```

Startup now prints the active database and the Ollama status before serving,
so a demonstration cannot silently run against the wrong data or a missing
model. Without `BOUSSOLE_PASSWORD` the server says so and should not be
exposed beyond localhost.

## 7. What to send back

The bridge session cannot read any of this by itself. After a run, the useful
artefacts are `evals/report*.json` (they contain the model's answers), the
console output of `tools\check_environment.py`, and the output of `ollama ps`.
Copying them into `Desktop\Github correcttion\` makes them readable from the
other session.

## Current default RAG corpus

The normal setup indexes the three business documents into `docs-business-v2`; rebuild an old index with `python ingest_docs.py`. A separate custom corpus can be selected for indexing and serving:

```powershell
$env:DOCS_DIR = "C:\path\to\documents"
$env:RAG_COLLECTION = "my-documents-v1"
python ingest_docs.py
boussole serve
```

The evaluation and performance commands earlier in this guide are historical reproduction instructions, not requirements to publish the finished portfolio. Do not rerun the final held-out adapter test merely for presentation changes.
