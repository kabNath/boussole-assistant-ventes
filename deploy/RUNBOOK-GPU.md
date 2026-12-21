# Industrialisation runbook — RTX 4090

This historical procedure covers the path from local adapters to optional distribution. The [final evaluation](../results/2026-12-19-final/README.md) is complete. Skip step 7 for the evaluated adapters. The test split is now consumed. Step 8 was outside the 19 December evaluation run. The selected adapters and GGUF were published separately on Hugging Face on 21 December; see [README](../README.md). Do not republish or rerun the held-out test as part of repository maintenance.

For the tested deployment scope see [status](STATUS.md). Use the [Compose guide](docker/LOCAL-INTEGRATION.md) for the local RAG and tracing configuration.

## Before you start

```bash
cd ~/work/boussole-agentic          # the existing worktree; do not git pull here
export BOUSSOLE_DATA="$HOME/boussole-data"  # select a spacious host path
export BOUSSOLE_RUNS="$BOUSSOLE_DATA/results"
export HF_HOME="$BOUSSOLE_DATA/cache"
nvidia-smi --query-gpu=memory.free,memory.total --format=csv
```

Bring in the new commits as a bundle rather than pulling, so local changes in
this worktree are not touched:

```bash
git fetch /mnt/c/Users/<you>/Desktop/BOUSSOLE_GPU/<bundle-name>.bundle \
    master:refs/remotes/origin/incoming
git log --oneline HEAD..refs/remotes/origin/incoming
git merge --ff-only refs/remotes/origin/incoming   # or cherry-pick what you want
```

Check that the adapters are where the steps expect them, and **back them up
before anything else**. Steps 1 and 2 only read them, but a mistyped path is
cheaper to recover from than to regret:

```bash
ls -d $BOUSSOLE_RUNS/{sft_main,agentic_sft_main,grpo_main,teacher_sft_main}/adapter
tar -czf "$BOUSSOLE_DATA/adapters-backup-$(date +%Y%m%d).tar.gz" \
    -C $BOUSSOLE_RUNS sft_main agentic_sft_main grpo_main teacher_sft_main
```

---

## Step 1 — Merge and export the selected models

Selected on validation: **SFT main** for SQL, **Agentic SFT main** for the
agentic mode.

```bash
bash gpu/export_models.sh sft
bash gpu/export_models.sh agentic_sft
```

Each writes to `$BOUSSOLE_RUNS/export/<name>/` and refuses to overwrite an
existing export (`BOUSSOLE_FORCE_EXPORT=1` to override).

The base model is read from the adapter's own `adapter_config.json` and
checked against `gpu/models.lock.json`. It is **not** taken from the lock's
first key, which it used to be — that was the 1.5B only by insertion order,
and adding the 7B teacher put a second key behind it.

**How you know it worked.** Each run prints

```
  merge check: largest logit change 1.2e-03 on a scale of 2.1e+01
```

The merge folds BA into W and must not change what the model computes. A
change beyond bfloat16 rounding aborts the export, because weights that do not
match the measured adapter would be benchmarked happily and report a different
model's numbers. Check `export/<name>/EXPORT.json` names the adapter you meant.

Expect ~3.1 GB of bf16 safetensors per export, and about two minutes each.

## Step 2 — GGUF, and the quantisation comparison

```bash
export LLAMA_CPP=$HOME/src/llama.cpp          # a checkout with convert_hf_to_gguf.py
bash gpu/quantise_gguf.sh sft
```

Produces `model-f16.gguf` and q8_0, q5_k_m and q4_k_m beside it, one Modelfile
per precision, and registers `boussole-sft-<precision>` with Ollama if the
daemon is up. q8_0 is the control: if **it** loses accuracy, the conversion is
wrong rather than the quantisation.

Then measure each. The precision is recorded in every report, so the reports
are comparable — this is the whole reason `--quantisation` accepts the `q*`
values:

```bash
for Q in q8_0 q5_k_m q4_k_m; do
  python training/eval/evaluate.py --system baseline-ollama \
    --ollama-model boussole-sft-$Q --quantisation $Q --split val
done
```

And compare each against the NF4 figure already measured (90.16%):

```bash
python training/eval/evaluate.py --compare \
  $BOUSSOLE_RUNS/eval/sft-main.json \
  $BOUSSOLE_RUNS/eval/ollama-boussole-sft-q4_k_m.json
```

**Read the interval, not the point.** With 122 items, a quantisation that
costs less than roughly 6–10 points will not separate from zero; a comparison
that comes back p > 0.05 has not shown the quantisation is free. The
`power.by_discordant_rate` block in each report gives the sensitivity at the
observed disagreement.

For BF16 as the third arm, evaluate the merged export directly:

```bash
python training/eval/evaluate.py --model-id $BOUSSOLE_RUNS/export/sft \
  --quantisation bf16 --split val
```

## Step 3 — Serve both modes, and benchmark on the GPU

Two modes, two processes, two ports. Each refuses an adapter trained for the
other mode (`--allow-mode-mismatch` to override, which it logs):

```bash
python serving/server.py --mode=sql \
  --adapter=$BOUSSOLE_RUNS/sft_main/adapter \
  --db=training/datasets/base.db --quantisation nf4 --port 8080 &

python serving/server.py --mode=agentic \
  --adapter=$BOUSSOLE_RUNS/agentic_sft_main/adapter \
  --db=training/datasets/base.db --quantisation nf4 \
  --budget-steps 8 --budget-queries 4 --port 8081 &
```

Check them before measuring anything:

```bash
curl -s localhost:8080/health          # no I/O; 200 means the process is alive
curl -s localhost:8080/ready           # touches the model and the database
curl -s localhost:8080/metrics | head  # Prometheus text, not JSON
curl -s -XPOST localhost:8080/v1/answer -H 'content-type: application/json' \
  -d '{"question":"total sales by region"}'
```

Then the benchmark. This is the first **real** latency and throughput
measurement for a served model; every figure published so far came from CPU
with a small model and describes the harness, not this:

```bash
python serving/benchmark.py --url http://localhost:8080 --mode sql --quantisation nf4 \
  --concurrency 1 --requests 60  --out $BOUSSOLE_RUNS/bench/sql-c1.json
python serving/benchmark.py --url http://localhost:8080 --mode sql --quantisation nf4 \
  --concurrency 4 --requests 120 --out $BOUSSOLE_RUNS/bench/sql-c4.json
python serving/benchmark.py --url http://localhost:8081 --mode agentic --quantisation nf4 \
  --concurrency 1 --requests 30  --out $BOUSSOLE_RUNS/bench/agentic-c1.json
```

`--mode` and `--quantisation` are recorded in the output and nothing else:
both modes answer on `/v1/answer`. They are there because a benchmark file
that does not say which mode and precision it measured cannot be told from the
other one, and the two differ by an order of magnitude. `--mode` is checked
against what the server reports on `/ready` and a mismatch is written into the
summary.

The server holds a lock so one card generates one answer at a time; above
concurrency 1 the queue is what you are measuring, which is the point. Record
P50, P95, tokens/s, throughput, VRAM from `nvidia-smi` alongside, and the
refusal and error counts — a benchmark that reports latency without errors can
report the latency of failing fast.

## Step 4 — Docker and Compose

```bash
docker build -f deploy/docker/Dockerfile          -t boussole:0.1.0 .
docker build -f deploy/docker/Dockerfile.serving  -t boussole-serving:0.1.0 .
```

**These are two different images and neither substitutes for the other.** The
application image is the dashboard: FastAPI, pandas, no torch, entrypoint
`python cli.py serve`. The serving image is the model: CUDA 12.4, pinned
torch 2.6.0 / transformers 4.57.6 / peft 0.22.0, entrypoint `python` so that a
manifest's `args` are the whole command line.

Until today the manifests pointed at the application image and passed
`args: [serving/server.py, ...]`, which Docker appends to the entrypoint. The
pod would have run `python cli.py serve --host 0.0.0.0 --no-browser
serving/server.py --mode=sql` — the dashboard, on port 8000, ignoring every
argument, holding the GPU the manifest reserved, failing a readiness probe on
8080 with nothing to say why. `python deploy/test_deploy.py` now fails on that
shape.

```bash
docker compose -f deploy/docker/compose.yaml up                      # dashboard + Ollama
BOUSSOLE_MODELS=$BOUSSOLE_RUNS \
  docker compose -f deploy/docker/compose.yaml --profile serving up  # adds the model server
docker compose -f deploy/docker/compose.yaml exec ollama ollama pull qwen2.5:7b
```

The serving service sits behind a profile so a machine without a GPU does not
try to start it.

## Step 5 — Kubernetes and Helm

On WSL2, Kind:

```bash
kind create cluster --config deploy/k8s/kind-cluster.yaml
kind load docker-image boussole-serving:0.1.0 --name boussole
kubectl apply -f deploy/k8s/rbac.yaml
kubectl apply -f deploy/k8s/serving.yaml
kubectl -n boussole rollout status deploy/boussole-sql --timeout=300s
kubectl -n boussole get pods,svc
```

Kind has no GPU. The manifests request `nvidia.com/gpu: 1`, so the pods will
stay **Pending** on Kind, and that is the correct outcome — it proves the
manifest is schedulable-by-description, not that the model runs. To exercise
the rest, drop the GPU request into a copy and serve on CPU with a tiny model;
say plainly in any write-up that this is what was done.

```bash
helm lint deploy/helm/boussole
helm template boussole deploy/helm/boussole | kubectl apply --dry-run=client -f -
helm install boussole deploy/helm/boussole --namespace boussole --create-namespace
```

The default `NetworkPolicy` denies egress except DNS, so the pods cannot reach
the Hub. `HF_HUB_OFFLINE=1` is set for the same reason: a serving container
that can reach the Hub downloads a model when a path is wrong, instead of
failing where you can see it.

## Step 6 — MLflow, Prometheus, Grafana, OpenTelemetry

```bash
mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:///$BOUSSOLE_RUNS/mlflow.db &
python deploy/mlflow/log_runs.py --runs $BOUSSOLE_RUNS \
  --tracking-uri http://127.0.0.1:5000
```

`log_runs.py` reads the run files that already exist and logs them; it does not
instrument training, so no run is repeated to produce a record of itself.

```bash
docker run -d --name prometheus --network host \
  -v $PWD/deploy/observability/prometheus.yml:/etc/prometheus/prometheus.yml:ro \
  -v $PWD/deploy/observability/alerts.yml:/etc/prometheus/alerts.yml:ro \
  prom/prometheus
docker run -d --name grafana --network host grafana/grafana
# Then import deploy/observability/grafana-boussole.json
docker run -d --name otel --network host \
  -v $PWD/deploy/observability/otel-collector.yaml:/etc/otel/config.yaml:ro \
  otel/opentelemetry-collector-contrib --config /etc/otel/config.yaml
```

Check the scrape before trusting a dashboard:

```bash
curl -s localhost:9090/api/v1/targets | python -m json.tool | grep -A2 health
curl -s localhost:8080/metrics | grep -c '^boussole_'
```

`/metrics` serves Prometheus text and `/metrics.json` serves JSON. The
deployment annotates `/metrics`; it annotated a path serving JSON until
yesterday, so the scrape succeeded and parsed nothing.

## Step 7 — The final independent evaluation, on the test split

**This is the step that decides what the numbers are.** Everything published so
far is on the validation split, which was also used to select the adapters, so
it is optimistic by construction. The test split has never been touched.

```bash
python training/eval/evaluate.py --system sft-main-test \
  --adapter $BOUSSOLE_RUNS/sft_main/adapter --quantisation nf4 --split test
python training/eval/evaluate.py --system agentic-sft-main-test \
  --adapter $BOUSSOLE_RUNS/agentic_sft_main/adapter --quantisation nf4 --split test
python training/eval/evaluate_agentic.py --split test \
  --policy agentic-sft=$BOUSSOLE_RUNS/agentic_sft_main/adapter
```

Run each **once**. Running the test split repeatedly and keeping the best
figure turns it into a second validation split, and there is no third.

Two things this run will also settle, which the validation figures cannot:

- **The corrected prose figures.** `METRICS_VERSION` is now
  `2026-12-17-dates-excluded`. Every numeric and business-prose figure
  published before it counted each date in a note as several invented figures,
  because `2024-01-01` parsed as 2024, −1 and −1. The December reports are
  inflated by an amount that could not be recomputed from the stored records
  (only the first five unsupported figures are kept). This run measures it
  properly. Do not difference a new report against an old one: `--compare`
  warns across the version change.
- **Whether the provisional selection holds.** If the test figures disagree
  with the validation ordering, the test figure stands and the selection
  changes.

## Step 8 — Publish, and finish GitHub

Check first. All three, not one of them:

```bash
python tools/privacy_check.py --all
python deploy/test_deploy.py
ls $BOUSSOLE_RUNS/eval/*-test.json        # step 7 actually ran
```

Then dry-run the publication, which uploads nothing:

```bash
export HF_USER=<your-hf-username>
bash gpu/publish_models.sh
```

It prints what it would push and writes each model card from the evaluation
reports — `tools/make_model_card.py` reads `runs/eval/` at generation time, so
a card cannot drift from the figures. Read the cards. They carry the
validation-split caveat and the metrics-version caveat automatically; if a
caveat is wrong, the report is stale, not the card.

```bash
hf auth login
bash gpu/publish_models.sh --confirm
```

This publishes **adapters, not merged weights**: ~140 MB each, naming the base
model and revision, and it refuses outright if the directory holds full
weights, which would redistribute Qwen's model. The merged export stays local
for serving.

Finally:

```bash
git tag -a v0.2.0 -m "Training phase closed: SFT main selected, distillation measured and not adopted"
git push origin master
git push origin v0.1.0 v0.1.1 v0.2.0      # v0.1.0 and v0.1.1 were never pushed
```

Then update `deploy/STATUS.md`: move each component you actually exercised from
IMPLEMENTED to TESTED, and to VERIFIED only where you have the artefact to
show for it. A status table that drifts optimistic is worse than none.

---

## What this runbook will not do for you

- It will not make the on-policy distillation work. That run diverged
  (−31.15 points, p < 0.0001), and no retry is scheduled.
- It will not fix the prose. The single-shot format writes the note before the
  query runs, so figures in it are invented. Fixing that means retraining.
- It will not turn validation figures into test figures. Only step 7 does that,
  and only once.
