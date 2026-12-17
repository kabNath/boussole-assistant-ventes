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
| Serving benchmark | **TESTED** | container, CPU, against a live server at two concurrencies; now records mode and precision | real latency figures |
| Adapter/mode guard | **TESTED** | 10 cases, container | — |
| Manifest/image consistency | **TESTED** | `deploy/test_deploy.py`, 31 static checks, container | — |
| Model merge and export | **IMPLEMENTED** | base read from the adapter, checked against the lock; merge-equivalence check written | a real adapter on the 4090 |
| GGUF conversion | **IMPLEMENTED** | — | llama.cpp, which no environment reached so far has |
| Quantisation comparison | **IMPLEMENTED** | `--quantisation q*` is accepted and recorded; transformers refuses it with the Ollama route | the GGUF files, and the runs |
| Model card generator | **TESTED** | container: generated from the real `sft-main.json`, both caveats fired | — |
| Application Dockerfile | **IMPLEMENTED** | — | no container runtime in any environment reached so far |
| Serving Dockerfile | **IMPLEMENTED** | — | same; CUDA base and pinned torch/transformers/peft are unbuilt |
| Docker Compose | **IMPLEMENTED** | parses; the serving service sits behind a profile | a runtime |
| Kubernetes manifests | **IMPLEMENTED** | `kubectl --dry-run=client`, plus the consistency checks above | a cluster. On Kind the pods stay Pending: no GPU |
| Helm chart | **IMPLEMENTED** | `helm lint` and `helm template` only | a cluster |
| Kind cluster definition | **IMPLEMENTED** | — | Docker, which Kind runs on |
| MLflow tracking | **IMPLEMENTED** | — | a server, and a run to log |
| Prometheus scrape config | **IMPLEMENTED** | the server exposes `/metrics` in Prometheus format, which is TESTED | a Prometheus to scrape it |
| Grafana dashboard | **IMPLEMENTED** | — | a Grafana, and real data |
| OpenTelemetry | **IMPLEMENTED** | — | a collector |
| Hugging Face publication | **IMPLEMENTED** | dry-run path and the adapter-only refusal are written | `hf auth login`, and step 7 run first |
| CI workflow | **TESTED** | the CPU suite it runs passes locally; the workflow itself has not run on a runner | a push to the repository |

### What changed on 17 December

Three defects that `kubectl apply` would have accepted:

- **The manifests pointed at the wrong image.** `image: boussole:0.1.0` with
  `args: [serving/server.py, ...]` against that image's
  `ENTRYPOINT ["python", "cli.py", "serve", ...]` composes to
  `python cli.py serve --host 0.0.0.0 --no-browser serving/server.py --mode=sql`.
  The dashboard would have started on port 8000, ignoring every argument,
  holding the GPU the manifest reserved, and failing a probe on 8080 with
  nothing to say why. The image also had no torch and no CUDA. Split into
  `Dockerfile.serving` with `ENTRYPOINT ["python"]`, and `deploy/test_deploy.py`
  now fails on that shape.
- **The application health check probed `/api/status`** with a 4 s timeout, a
  path measured at 2.531 s natively. A busy machine would have had the
  container restarted for rendering a dashboard slowly. Now `/ready`.
- **The agentic server's `/ready` did not report its mode** while the SQL
  engine's did — the one place it matters, since an agentic adapter served in
  SQL mode is what the field exists to catch.

## Why the distinction is kept this strictly

A configuration file that has never been applied is evidence of having written
a configuration file. Several of the components above are in the project
because they belong in it, and listing them as working would be the kind of
claim this project has spent its time removing from its own results. When one
of them is run on the 4090 and the output is recorded, its row moves to
VERIFIED and the recording goes in `results/`.
