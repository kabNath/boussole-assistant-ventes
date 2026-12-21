# MLflow tracking

**STATUS: locally exercised.** The 19 December exercise imported 33 run records including checkpoints and summaries. See [deployment status](../STATUS.md). The local tracking database remains outside Git.

## What is already recorded without it

Every training run writes its own record: `runs/<name>/train_log.jsonl` has one
line per step with loss, gradient norm and timing; `summary.json` has what the
run spent; `runs/eval/*.json` holds the evaluation reports with the metric
definitions they were measured under. Those files are the source of truth, and
MLflow is a view over them rather than a replacement.

That decides how this is wired: `log_runs.py` reads the files a run already
produced instead of instrumenting the trainers. A trainer that reports to a
tracking server is a trainer that fails when the server is down, and a
training run lost to a dashboard outage is a bad trade.

## Starting a server on the GPU machine

```bash
pip install mlflow
export BOUSSOLE_MLFLOW_DIR="$HOME/boussole-data/mlflow"
mkdir -p "$BOUSSOLE_MLFLOW_DIR/artifacts"
mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri "sqlite:///$BOUSSOLE_MLFLOW_DIR/mlflow.db" \
  --artifacts-destination "$BOUSSOLE_MLFLOW_DIR/artifacts"
```

SQLite as the backend store, deliberately: one machine, one user, no database
server to run, and the file sits beside the runs it describes.

## Logging the runs that already exist

```bash
python deploy/mlflow/log_runs.py --dry-run          # what it would send
python deploy/mlflow/log_runs.py --runs runs --tracking-uri http://127.0.0.1:5000
```

Nothing is re-trained. A run already logged is skipped by its own identity --
directory name plus the time its summary was written -- rather than duplicated.
