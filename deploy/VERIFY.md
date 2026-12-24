# Moving components from IMPLEMENTED to VERIFIED, on the RTX 4090 machine

Every procedure here produces a recording. A component moves to VERIFIED in
`deploy/STATUS.md` when its recording exists in `results/`, and not before.

The GPU worktree is `~/work/boussole-agentic`; results are on
`/mnt/d/boussole-ml/results`. **Do not `git pull` in the older worktree** —
it carries local modifications that have not all been upstreamed. Work in
`~/work/boussole-agentic`, and leave `gpu/models.lock.json` alone unless
bootstrap is deliberately resolving a new model.

## 1. Docker — IMPLEMENTED → TESTED

```bash
cd ~/work/boussole-agentic
docker build -f deploy/docker/Dockerfile -t boussole:0.1.0 .
docker run --rm -d --name boussole-check -p 8099:8000 boussole:0.1.0
sleep 20
curl -fsS localhost:8099/api/status | tee /mnt/d/boussole-ml/results/docker_status.json
docker logs boussole-check 2>&1 | tail -40 \
  | tee /mnt/d/boussole-ml/results/docker_build.log
docker stop boussole-check
```

Passes when `/api/status` answers and the logs show no traceback. Record both
files; the Dockerfile's own header says it has never been built, and that line
gets removed in the same commit that records a successful build.

## 2. Docker Compose — IMPLEMENTED → TESTED

```bash
docker compose -f deploy/docker/compose.yaml config          # resolves?
docker compose -f deploy/docker/compose.yaml up -d
docker compose -f deploy/docker/compose.yaml ps \
  | tee /mnt/d/boussole-ml/results/compose_ps.txt
curl -fsS localhost:8000/api/status
docker compose -f deploy/docker/compose.yaml down
```

## 3. Kind cluster — IMPLEMENTED → TESTED

Kind runs on Docker, so step 1 has to work first. Pods get no GPU here: install
with `gpu.count=0` and the server runs on CPU. That is enough to verify the
deployment, the probes, the service, the scrape and a rolling restart — which
is what this step is for. Latency is measured on the host, not in the cluster.

```bash
kind create cluster --config deploy/k8s/kind-cluster.yaml
kubectl cluster-info --context kind-boussole \
  | tee /mnt/d/boussole-ml/results/kind_cluster.txt
kind load docker-image boussole:0.1.0 --name boussole
```

## 4. Kubernetes manifests — IMPLEMENTED → TESTED

```bash
kubectl apply --dry-run=client -f deploy/k8s/          # shape only
kubectl apply -f deploy/k8s/rbac.yaml -f deploy/k8s/serving.yaml
kubectl -n boussole get pods -w                        # wait for Ready
kubectl -n boussole describe pod -l app=boussole \
  | tee /mnt/d/boussole-ml/results/k8s_describe.txt
```

The thing worth watching is the **startup probe**. Loading a 1.5B model and
attaching an adapter takes a minute or more; without a startup probe the
liveness probe kills the pod mid-load, repeatedly, and the symptom looks like
a crash loop rather than a probe misconfiguration. Confirm the pod reaches
Ready without a restart:

```bash
kubectl -n boussole get pods -o jsonpath='{.items[*].status.containerStatuses[*].restartCount}'
```

Then prove the probes do what they claim, which is the part that is usually
assumed:

```bash
# /health must answer while the database is unreadable, and /ready must not.
kubectl -n boussole exec deploy/boussole-sql -- \
  sh -c 'wget -qO- localhost:8080/health && echo'
kubectl -n boussole exec deploy/boussole-sql -- \
  sh -c 'mv /data/base.db /tmp/x 2>/dev/null; wget -qO- localhost:8080/ready; echo' || true
```

And that a pod restart restores service:

```bash
kubectl -n boussole rollout restart deploy/boussole-sql
kubectl -n boussole rollout status deploy/boussole-sql --timeout=300s \
  | tee /mnt/d/boussole-ml/results/k8s_rollout.txt
```

## 5. Helm chart — IMPLEMENTED → TESTED

```bash
helm lint deploy/helm/boussole
helm template boussole deploy/helm/boussole --set gpu.count=0 \
  | kubectl apply --dry-run=client -f -
helm install boussole deploy/helm/boussole --namespace boussole --create-namespace \
  --set gpu.count=0 --set models.existingClaim=boussole-models
helm status boussole -n boussole | tee /mnt/d/boussole-ml/results/helm_status.txt
helm upgrade boussole deploy/helm/boussole -n boussole --set modes.agentic.enabled=false
helm uninstall boussole -n boussole
```

The upgrade matters more than the install: a chart that installs and cannot be
changed is a chart that will be edited by hand in six weeks.

## 6. Prometheus and Grafana — IMPLEMENTED → TESTED

The server's `/metrics` is already TESTED: `serving/test_serving.py` checks the
exposition format. What is untested is whether a Prometheus started with
`deploy/observability/prometheus.yml` finds the targets.

```bash
docker run -d --name prom -p 9090:9090 \
  -v "$PWD/deploy/observability/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
  -v "$PWD/deploy/observability/alerts.yml:/etc/prometheus/alerts.yml:ro" \
  --add-host=host.docker.internal:host-gateway prom/prometheus
sleep 15
curl -fsS 'localhost:9090/api/v1/targets' | python -m json.tool \
  | tee /mnt/d/boussole-ml/results/prometheus_targets.json
curl -fsS 'localhost:9090/api/v1/query?query=boussole_up' \
  | tee /mnt/d/boussole-ml/results/prometheus_query.json
```

Passes when the target is `up` and `boussole_up` returns a value. Then import
`deploy/observability/grafana-boussole.json` and screenshot it with real data
on the panels — a dashboard whose panels are empty is not verified.

**Fire one alert on purpose.** An alert rule that has never fired is a rule
nobody knows is wrong. `BoussoleRejectingRequests` is the easy one: start the
server with `--queue-limit 1`, run the benchmark at concurrency 8, and watch
the rule go pending and then firing.

## 7. OpenTelemetry — VERIFIED (local Docker Compose, 19 December 2026)

The SQL and agentic serving APIs are instrumented through
[`serving/boussole_otel.py`](../serving/boussole_otel.py). OTLP export is opt-in
via `OTEL_EXPORTER_OTLP_ENDPOINT`; the instrumentation covers HTTP requests,
queue wait, SQL generation and execution, and agent generation and steps.
Request text, raw SQL, rows and exception bodies are not attached to spans.

The 19 December integration run sent real requests to both serving modes.
The collector's local debug exporter recorded their trace IDs and expected
spans. This is the verification criterion: matching request traces in the
collector, not merely a running collector.

See [deployment status](STATUS.md) and the
[final deployment report](../results/2026-12-19-final/README.md).
This validates the local Compose OTLP path only. Grafana's Kubernetes panels
use Prometheus metrics; no persistent trace backend, Kubernetes trace export,
or tracing of the dashboard application itself is claimed.

## 8. CI — IMPLEMENTED → TESTED

Push the branch. The workflow runs the same suite that passes locally, with no
GPU and no model downloads. It moves to TESTED on the first green run, and the
run URL goes in `results/`.

## 9. Serving, on the real model — the one that matters

```bash
# SQL mode
python serving/server.py --mode sql --adapter runs/sft_main/adapter \
  --db training/datasets/_schemas/base.db --port 8080 &
sleep 90
python serving/benchmark.py --url http://127.0.0.1:8080 --requests 60 \
  --concurrency 1 --out runs/serving/sql_c1.json
python serving/benchmark.py --url http://127.0.0.1:8080 --requests 60 \
  --concurrency 4 --out runs/serving/sql_c4.json

# Agentic mode, on its own adapter and its own port
python serving/server.py --mode agentic --adapter runs/agentic_sft_main/adapter \
  --db training/datasets/_schemas/base.db --port 8081 &
sleep 90
python serving/benchmark.py --url http://127.0.0.1:8081 --requests 40 \
  --concurrency 1 --out runs/serving/agentic_c1.json
```

The server refuses to start with the wrong adapter for the mode. If it refuses
and you believe the adapter is right, the path does not identify its mode:
pass `--allow-mode-mismatch` and check the warning says what you expect.

### Quantisation

```bash
for q in bf16 nf4 int8; do
  python serving/server.py --mode sql --adapter runs/sft_main/adapter \
    --quantisation $q --port 8080 & sleep 90
  python serving/benchmark.py --url http://127.0.0.1:8080 --requests 40 \
    --out runs/serving/sql_$q.json
  nvidia-smi --query-gpu=memory.used --format=csv,noheader \
    | tee -a /mnt/d/boussole-ml/results/serving_vram.txt
  kill %1
  # Accuracy, not only speed: a faster and less accurate format is a trade.
  python training/eval/evaluate.py --system hf_generator \
    --model-id Qwen/Qwen2.5-1.5B-Instruct --revision @lock \
    --adapter runs/sft_main/adapter --quantisation $q \
    --split val --out runs/eval
  mv runs/eval/hf_generator.json runs/eval/sft-main-$q.json
done
```

GGUF and vLLM are not wired. GGUF needs a llama.cpp conversion of the merged
weights and a different server; vLLM needs its own process and does not load
PEFT adapters without a merge first. Both are reachable from
`gpu/export_models.sh`, which merges the adapter — but neither has been built
or measured, so neither appears in `deploy/STATUS.md` as more than absent.
