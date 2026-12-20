#!/usr/bin/env python3
"""Logs training runs that already exist on disk to MLflow.

Reads, never trains. The trainers write their own records -- a step log, a
summary, an evaluation report -- and this turns those into MLflow runs
afterwards. Instrumenting the trainers instead would make them depend on a
tracking server being up, and a training run that dies because a dashboard is
down is worse than no dashboard.

A run is identified by its directory name and the time its summary was
written, so re-running this does not create duplicates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def discover(runs_dir: Path) -> list[dict]:
    """Every run directory that carries something worth logging."""
    found = []
    for d in sorted(p for p in runs_dir.rglob("*") if p.is_dir()):
        log = d / "train_log.jsonl"
        summary = next((d / n for n in ("summary.json", "metrics.json", "state.json")
                        if (d / n).is_file()), None)
        if not log.is_file() and summary is None:
            continue
        found.append({"name": str(d.relative_to(runs_dir)), "dir": d,
                      "steps": read_jsonl(log),
                      "summary": json.loads(summary.read_text(encoding="utf-8"))
                      if summary else {}})
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    ap.add_argument("--experiment", default="boussole")
    ap.add_argument("--dry-run", action="store_true",
                    help="list what would be logged, and contact nothing")
    args = ap.parse_args()

    runs_dir = ROOT / args.runs
    if not runs_dir.is_dir():
        raise SystemExit(f"{runs_dir} does not exist; nothing to log")
    found = discover(runs_dir)
    if not found:
        print(f"no runs with a train_log.jsonl or a summary under {runs_dir}")
        return 0

    print(f"{len(found)} run(s) under {runs_dir}:\n")
    for r in found:
        metrics = [k for k in ("loss", "grad_norm", "kl", "teacher_mass_outside_support")
                   if r["steps"] and k in r["steps"][0]]
        print(f"  {r['name']:<40} {len(r['steps']):>5} step(s)  "
              f"metrics: {metrics or 'summary only'}")
    if args.dry_run:
        print("\ndry run: nothing was sent")
        return 0

    try:
        import mlflow
    except ImportError:
        raise SystemExit("mlflow is not installed here. pip install mlflow, or run with "
                         "--dry-run to see what would be logged.") from None

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)
    for r in found:
        tag = f"{r['name']}@{r['summary'].get('written_at', r['dir'].stat().st_mtime)}"
        existing = mlflow.search_runs(
            filter_string=f"tags.boussole_run_id = '{tag}'", output_format="list")
        if existing:
            print(f"  {r['name']}: already logged, skipped")
            continue
        with mlflow.start_run(run_name=r["name"]):
            mlflow.set_tag("boussole_run_id", tag)
            for k, v in (r["summary"] or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    mlflow.log_metric(f"summary.{k}", v)
                elif isinstance(v, (str, bool)):
                    mlflow.log_param(k, v)
            for i, step in enumerate(r["steps"]):
                for k in ("loss", "grad_norm", "kl", "teacher_mass_outside_support"):
                    if isinstance(step.get(k), (int, float)):
                        mlflow.log_metric(k, float(step[k]), step=i)
            for name in ("summary.json", "metrics.json", "state.json", "train_log.jsonl"):
                f = r["dir"] / name
                if f.is_file():
                    mlflow.log_artifact(str(f))
        print(f"  {r['name']}: logged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
