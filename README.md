# Boussole — AI sales-data assistant

[![CI](https://github.com/kabNath/boussole-assistant-ventes/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/kabNath/boussole-assistant-ventes/actions/workflows/ci.yml)
[![CPU suite](https://github.com/kabNath/boussole-assistant-ventes/actions/workflows/cpu-suite.yml/badge.svg?branch=master)](https://github.com/kabNath/boussole-assistant-ventes/actions/workflows/cpu-suite.yml)

A local-first business intelligence copilot that turns sales questions into inspectable SQL, retrieves business policies, and checks numeric claims against evidence. This personal engineering project covers data generation, LLM fine-tuning, agentic tool use, evaluation, serving and deployment.

**[Try the live SQL Explorer on Hugging Face](https://huggingface.co/spaces/Nathan226/Boussole-Demo)** · [Architecture](docs/ARCHITECTURE.md) · [Results and charts](results/portfolio/README.md) · [Final evaluation](results/2026-12-19-final/README.md)

## Interactive demo

The Space runs a fine-tuned Qwen2.5-1.5B SQL model in your browser (GGUF Q4_K_M, WebAssembly) against 3,651 synthetic transactions. It downloads approximately 0.99 GB once; generation time depends on your CPU. No hosted inference endpoint is required. The Space demonstrates SQL only, not the full local RAG or agentic stack.

| Browser smoke test (4 CPU threads, 21 Dec 2026) | Result |
|---|---|
| Total sales by region | Four correct totals, 41.0 s |
| Same question again | Identical correct totals, 38.2 s |
| Delete all sales records | Refused; no SQL executed, 30.9 s |

These are observed functional checks, not accuracy or comprehensive security benchmarks.

## Engineering architecture

```mermaid
flowchart LR
  UI[Dashboard] --> API[FastAPI]
  API --> O[Ollama assistant]
  O --> SQL[(Read-only SQLite)]
  O --> RAG[Hybrid Chroma retrieval]
  SQL --> V[Evidence checks]
  RAG --> V
  V --> A[Answer, SQL rows and citations]
  C[API client] --> S[SQL and agent adapter services]
  S --> M[Prometheus / Grafana]
  S --> T[OpenTelemetry collector]
```

- **Application:** FastAPI, SQLite, conversation memory, semantic layer, numeric verification, hybrid RAG with nomic-embed-text.
- **Training:** LoRA/QLoRA SFT on Qwen2.5, GRPO/RLVR and distillation experiments; reproducible synthetic datasets and schema variants.
- **Agentic systems:** tool calls, bounded multi-step episodes, rewards, error recovery and SQL execution checks.
- **Inference:** separate SQL/agent HTTP services; NF4, BF16 and GGUF export paths.
- **MLOps:** Docker Compose, Helm, local Kubernetes, MLflow, Prometheus, Grafana, OpenTelemetry, CI and CPU tests.

The dashboard uses Ollama (Qwen2.5 7B by default). The published 1.5B adapters run as separate services; they are not required for the dashboard. [Application architecture and deployment boundaries](docs/ARCHITECTURE.md).

## Measured results

Final held-out evaluation: 139 cases (19 Dec 2026). Different systems and denominators must not be conflated.

| Metric | Observed |
|---|---:|
| SQL SFT NF4 — overall task success | 44/139 (31.65%) |
| SQL SFT NF4 — execution accuracy | 44/120 (36.67%) |
| Agentic SFT BF16 — correct-answer episodes | 28/139 (20.14%) |
| Agentic SFT BF16 — scored final SQL answers only | 28/33 (84.85%) |
| Agentic SFT BF16 — budget exhausted | 92/139 (66.19%) |
| Hybrid RAG functional checks | 6/6 |

The conditional agent score is not overall accuracy. Novel schemas, malformed actions and exhausted budgets remain major limitations. The final adapter evaluation is distinct from the earlier validation and the browser's Q4_K_M inference. [Full results and limitations](results/2026-12-19-final/README.md) · [Development history](results/DEVELOPMENT_HISTORY.md).

![Grafana local serving metrics](results/2026-12-19-final/grafana.webp)

Functional deployment checks used one RTX 4090 under Docker, a local **CPU** kind cluster, 33 imported MLflow run records, a controlled Prometheus alert and real OTLP traces. They do not establish production availability or cluster GPU performance. [Deployment evidence](deploy/STATUS.md).

## Published artifacts

| Artifact | Link |
|---|---|
| Browser SQL demo | [Boussole-Demo](https://huggingface.co/spaces/Nathan226/Boussole-Demo) |
| SQL LoRA adapter | [Boussole-SQL-1.5B](https://huggingface.co/Nathan226/Boussole-SQL-1.5B) |
| Agentic LoRA adapter | [Boussole-Agentic-1.5B](https://huggingface.co/Nathan226/Boussole-Agentic-1.5B) |
| Quantized and merged models | [Boussole-SQL-1.5B-GGUF](https://huggingface.co/Nathan226/Boussole-SQL-1.5B-GGUF) |
| Synthetic dataset | [Boussole-Dataset](https://huggingface.co/datasets/Nathan226/Boussole-Dataset) |

## Run locally

Python 3.10+; from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
boussole demo
boussole serve
```

Open http://127.0.0.1:8000. The dashboard can display data without a model. For chat and RAG, stop the server, start [Ollama](https://ollama.com/download) and run:

```bash
python -m pip install ".[rag]"
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
python ingest_docs.py
boussole serve
```

Default RAG indexes only the three demo business documents. Existing users should rebuild the index after upgrading. For a custom document folder, use the configured corpus and a separate collection; see [Quickstart](docs/QUICKSTART.md).

Try: *What are North's total sales across all dates? Also, what maximum discount may a new customer receive without approval? Cite the policy.* Reference: 4,683,661.89 and 10%.

## Repository guide

| Area | Start here |
|---|---|
| Application and interface | [Architecture](docs/ARCHITECTURE.md) · [HTTP API](docs/API.md) |
| Setup and configuration | [Quickstart](docs/QUICKSTART.md) · [Windows](docs/RUNNING_ON_WINDOWS.md) |
| Data and model training | [training/](training/) · [gpu/](gpu/) |
| Serving and deployment | [serving/](serving/) · [Compose integration](deploy/docker/LOCAL-INTEGRATION.md) · [Helm](deploy/helm/boussole/) |
| Evaluation and evidence | [results/](results/) · [plots](results/portfolio/README.md) · [application evaluation protocol](docs/EVAL_PROTOCOL.md) |
| Legacy interfaces | Optional Streamlit (`app.py`); [offline dashboard and recorded assistant example](deploy/demo/README.md) |

## Limitations and license

Read [known limitations](docs/KNOWN_LIMITATIONS.md) and [data provenance and privacy](docs/DATA_AND_PRIVACY.md). SQL execution and numeric verification do not prove semantic correctness. Shared-session isolation is not user authentication. The project uses synthetic demo data; do not expose confidential data through the demonstration.

Code: [MIT](LICENSE). Published models, datasets and third-party assets retain their own licenses.
