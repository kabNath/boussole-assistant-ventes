# Local integration on Docker Desktop with WSL
Use the main Compose file plus compose.integration.yml.in, in that order.
This override requires Compose with !override support. Build from a clean git archive.
Start Windows Ollama with qwen2.5:7b and nomic-embed-text available.
Set BOUSSOLE_HF_HUB, BOUSSOLE_RUNS and BOUSSOLE_DB to the absolute cache, runs and demo DB paths.
For an existing installation, reuse its project name (-p) and BOUSSOLE_IMAGE_TAG to retain its volumes and images.
Use --no-deps to leave the optional Compose Ollama service off.
The app reuses a persistent index scoped to its document content, embedding model name and ingestion code.
If the embedding model changes behind the same tag, use a new model tag to rebuild.
The collector debug exporter is for local verification only. Traces are not persisted in Grafana.
The application uses Windows Ollama. The two NF4 APIs have separate endpoints and trace their own calls.

```bash
chmod 0644 deploy/observability/otel-local.yaml
export BOUSSOLE_IMAGE_TAG=local
dc=(docker compose -p boussole-local -f deploy/docker/compose.yaml -f deploy/docker/compose.integration.yml.in --profile serving)
"${dc[@]}" build boussole serving
"${dc[@]}" up -d --no-build --no-deps collector boussole serving agentic
"${dc[@]}" ps
"${dc[@]}" logs --no-color collector
"${dc[@]}" stop
```
