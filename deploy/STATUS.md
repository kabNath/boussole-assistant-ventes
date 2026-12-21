# Deployment checks · 19 December 2026

[Measurements and screenshots](../results/2026-12-19-final/README.md) · [Local setup](docker/LOCAL-INTEGRATION.md) · [Verification procedures](VERIFY.md)

| Component | Evidence | Scope |
|---|---|---|
| SQL and agent services | Real requests against both adapters, readiness probes and latency measurements | NF4 on one RTX 4090 |
| Export | Both adapters passed the FP32 merge check before BF16 conversion | Probe comparison only |
| GGUF | Q8_0, Q5_K_M and Q4_K_M loaded with Ollama | SFT SQL validation accuracy of 69.67%, 63.11% and 73.77%, respectively, on 122 cases |
| Docker and Compose | App, SQL and agent containers became healthy. The RAG index survived restart. | WSL 2 and Docker Desktop with Ollama on the host |
| Helm and kind | SQL and agent pods answered, SQL rolled out again and internal service discovery worked | Local CPU deployment with mounted assets |
| Raw Kubernetes manifests | Static consistency checks | No separate live deployment claimed |
| MLflow | 33 imported run records, including checkpoints and summaries | Local SQLite backend |
| Prometheus and Grafana | Both modes scraped, dashboard rendered and an intentional outage triggered BoussoleDown | Controlled local traffic |
| OpenTelemetry | Collector received trace IDs and expected spans for both API modes | Local OTLP debug export |
| Model distribution (21 Dec update) | Selected SQL and agentic adapters, GGUF and dataset published on Hugging Face; browser demo smoke-tested | See published artifacts in [README](../README.md); no model weights committed to GitHub |

The GGUF runs used a different inference route from the adapter evaluation. The ordering on validation alone does not establish a quantisation benefit. CI checks the application and CPU paths. Inspect [GitHub Actions](https://github.com/kabNath/boussole-assistant-ventes/actions) for the status of a particular revision.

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
