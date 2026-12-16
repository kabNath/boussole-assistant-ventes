# Deployment components: IMPLEMENTED, TESTED, VERIFIED

Three words, used strictly, because the difference between them is the whole
question.

| | meaning |
|---|---|
| **IMPLEMENTED** | the file exists and is syntactically valid. It has never been applied to anything. Says nothing about whether it works. |
| **TESTED** | it has been run somewhere and did what it says. The environment it ran in is named, because a thing that works on CPU in a container has not been shown to work on the GPU machine. |
| **VERIFIED** | it has been run on the RTX 4090 machine, against the real model, and the result was recorded. |

Nothing below is VERIFIED. That is not a formality: no component here has been
exercised on the GPU machine yet, and the procedures for doing so are in
`deploy/VERIFY.md`.

## Current status

| Component | Status | Where it got there | What is missing |
|---|---|---|---|
| Inference server, SQL mode | **TESTED** | container, CPU, small real model: all endpoints, permission refusal, bounded queue | a real adapter on the 4090 |
| Inference server, agentic mode | **TESTED** | container, CPU: a real trajectory through BoussoleEnv behind HTTP, budget accounting, tool list | a real adapter; the toy model produces no valid action |
| Serving benchmark | **TESTED** | container, CPU, against a live server at two concurrencies | real latency figures |
| Adapter/mode guard | **TESTED** | 10 cases, container | — |
| Dockerfile | **IMPLEMENTED** | — | no container runtime in any environment reached so far |
| Docker Compose | **IMPLEMENTED** | — | same |
| Kubernetes manifests | **IMPLEMENTED** | `kubectl --dry-run=client` only, which checks shape and not behaviour | a cluster |
| Helm chart | **IMPLEMENTED** | `helm lint` and `helm template` only | a cluster |
| Kind cluster definition | **IMPLEMENTED** | — | Docker, which Kind runs on |
| MLflow tracking | **IMPLEMENTED** | — | a server, and a run to log |
| Prometheus scrape config | **IMPLEMENTED** | the server exposes `/metrics` in Prometheus format, which is TESTED | a Prometheus to scrape it |
| Grafana dashboard | **IMPLEMENTED** | — | a Grafana, and real data |
| OpenTelemetry | **IMPLEMENTED** | — | a collector |
| CI workflow | **TESTED** | the CPU suite it runs passes locally; the workflow itself has not run on a runner | a push to the repository |

## Why the distinction is kept this strictly

A configuration file that has never been applied is evidence of having written
a configuration file. Several of the components above are in the project
because they belong in it, and listing them as working would be the kind of
claim this project has spent its time removing from its own results. When one
of them is run on the 4090 and the output is recorded, its row moves to
VERIFIED and the recording goes in `results/`.
