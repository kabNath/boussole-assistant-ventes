#!/usr/bin/env python3
"""Measures a running Boussole server: latency, throughput, and what it costs.

A serving claim is a measurement or it is nothing. This drives a server that
is actually running and reports what it did -- it does not estimate from model
size, and it does not report a number the server did not produce.

Three things it is careful about, because each is a common way to publish a
flattering figure:

  the warm-up is excluded    the first generation pays for CUDA kernel
                             compilation and allocator growth, and including
                             it makes P95 meaningless on a short run. The
                             warm-up requests are made and discarded, and
                             their count is reported.

  queueing is separated      one card generates one answer at a time, so at
                             any concurrency above one, most of a request's
                             latency is waiting. The server reports queued
                             and generation time apart, and so does this.
                             A P95 that is mostly queueing says nothing about
                             the model.

  errors are not dropped     a run where a third of requests failed and the
                             rest were fast is not a fast server. Failures
                             and rejections are counted and reported beside
                             the latencies, never filtered out of them.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

QUESTIONS = [
    "What were total sales by region?",
    "How many units were sold in each product category?",
    "What was the average order value by sales channel?",
    "Which sales rep had the highest total revenue?",
    "What were monthly sales for 2024?",
    "How many orders came from returning customers?",
    "What is the total profit by segment?",
    "Which product category has the lowest margin?",
]


def post(url: str, payload: dict, timeout: float) -> tuple[int, dict, float]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
            return r.status, data, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        try:
            data = json.loads(e.read())
        except Exception:                                     # noqa: BLE001
            data = {"error": f"http {e.code}"}
        return e.code, data, time.perf_counter() - t0
    except Exception as e:                                    # noqa: BLE001
        return 0, {"error": str(e)[:200]}, time.perf_counter() - t0


def pct(values: list[float], p: int) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    k = max(0, min(len(vals) - 1, int(round((p / 100) * (len(vals) - 1)))))
    return round(vals[k], 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--requests", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--out", default="runs/serving/benchmark.json")
    # Recorded, not used to change the requests: both modes answer on
    # /v1/answer and the server decides what it does with a question. But a
    # benchmark file that does not say which mode it measured is
    # indistinguishable from the other one, and the two have latencies that
    # differ by an order of magnitude. The server's own /health reports its
    # mode, and a mismatch with this flag is reported rather than assumed away.
    ap.add_argument("--mode", choices=["sql", "agentic"], default=None,
                    help="the mode the server under test is running, recorded in "
                         "the output and checked against what the server reports")
    ap.add_argument("--quantisation", default=None,
                    help="the precision the server is holding the model in, recorded "
                         "in the output so two benchmark files can be told apart")
    args = ap.parse_args()

    status, ready, _ = post(args.url + "/v1/answer", {"question": "ping"}, args.timeout)
    try:
        with urllib.request.urlopen(args.url + "/ready", timeout=10) as r:
            ready_body = json.loads(r.read())
    except Exception as e:                                    # noqa: BLE001
        print(f"the server is not reachable at {args.url}: {e}", file=sys.stderr)
        return 1
    if not ready_body.get("ready"):
        print(f"the server is up but not ready: {ready_body}", file=sys.stderr)
        return 1
    served_mode = ready_body.get("mode")
    print(f"server ready: {ready_body}\n")

    print(f"warm-up: {args.warmup} request(s), discarded")
    for i in range(args.warmup):
        post(args.url + "/v1/answer", {"question": QUESTIONS[i % len(QUESTIONS)]},
             args.timeout)

    results: list[dict] = []
    lock = threading.Lock()
    counter = {"n": 0}

    def worker():
        while True:
            with lock:
                if counter["n"] >= args.requests:
                    return
                i = counter["n"]
                counter["n"] += 1
            code, data, wall = post(args.url + "/v1/answer",
                                    {"question": QUESTIONS[i % len(QUESTIONS)]},
                                    args.timeout)
            with lock:
                results.append({"code": code, "wall_ms": round(1000 * wall, 1),
                                "queued_ms": data.get("queued_ms"),
                                "generation_ms": data.get("generation_ms"),
                                "tokens": data.get("generated_tokens"),
                                "tps": data.get("tokens_per_second"),
                                "format_valid": data.get("format_valid"),
                                "verified": data.get("verified"),
                                "rows": None if data.get("rows") is None
                                        else len(data["rows"]),
                                "error": data.get("error")})

    print(f"measuring: {args.requests} request(s) at concurrency {args.concurrency}\n")
    began = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - began

    ok = [r for r in results if r["code"] == 200]
    busy = [r for r in results if r.get("error") == "busy"]
    failed = [r for r in results if r["code"] != 200 and r.get("error") != "busy"]
    walls = [r["wall_ms"] for r in ok]
    gens = [r["generation_ms"] for r in ok if r["generation_ms"] is not None]
    queued = [r["queued_ms"] for r in ok if r["queued_ms"] is not None]
    tokens = sum(r["tokens"] or 0 for r in ok)

    summary = {
        "url": args.url, "requests": args.requests, "concurrency": args.concurrency,
        "warmup_discarded": args.warmup,
        "succeeded": len(ok), "rejected_busy": len(busy), "failed": len(failed),
        "wall_seconds": round(elapsed, 2),
        "throughput_per_minute": round(60 * len(ok) / elapsed, 1) if elapsed else None,
        "latency_ms": {"p50": pct(walls, 50), "p95": pct(walls, 95),
                       "p99": pct(walls, 99), "max": round(max(walls), 1) if walls else None},
        "generation_ms": {"p50": pct(gens, 50), "p95": pct(gens, 95)},
        "queued_ms": {"p50": pct(queued, 50), "p95": pct(queued, 95)},
        "tokens_generated": tokens,
        "tokens_per_second_overall": round(tokens / elapsed, 1) if elapsed else None,
        "tokens_per_second_in_generation": (
            round(tokens / (sum(gens) / 1000), 1) if gens else None),
        "format_valid": sum(1 for r in ok if r["format_valid"]),
        "verified": sum(1 for r in ok if r["verified"]),
        "returned_rows": sum(1 for r in ok if r["rows"]),
    }
    try:
        with urllib.request.urlopen(args.url + "/metrics", timeout=10) as r:
            summary["server_metrics"] = json.loads(r.read())
    except Exception:                                         # noqa: BLE001
        pass

    print(f"  succeeded / busy / failed      {len(ok)} / {len(busy)} / {len(failed)}")
    print(f"  throughput                     {summary['throughput_per_minute']}/min")
    print(f"  latency P50 / P95 / P99 (ms)   {summary['latency_ms']['p50']} / "
          f"{summary['latency_ms']['p95']} / {summary['latency_ms']['p99']}")
    print(f"  of which generation P50 / P95  {summary['generation_ms']['p50']} / "
          f"{summary['generation_ms']['p95']}")
    print(f"  of which queueing   P50 / P95  {summary['queued_ms']['p50']} / "
          f"{summary['queued_ms']['p95']}")
    print(f"  tokens/s in generation         {summary['tokens_per_second_in_generation']}")
    print(f"  tokens/s overall               {summary['tokens_per_second_overall']}")
    print(f"  format valid / verified        {summary['format_valid']} / "
          f"{summary['verified']} of {len(ok)}")

    if args.concurrency > 1 and queued and gens:
        share = sum(queued) / max(1e-9, sum(queued) + sum(gens))
        print(f"\n  {share:.0%} of latency was queueing, not inference. One card generates")
        print("  one answer at a time, so concurrency raises latency without raising")
        print("  throughput; report the concurrency beside any latency figure.")
    if failed:
        print(f"\n  {len(failed)} request(s) failed; the latencies above cover the "
              f"{len(ok)} that did not.")

    summary["mode"] = args.mode
    summary["quantisation"] = args.quantisation
    summary["concurrency"] = args.concurrency
    summary["url"] = args.url
    if args.mode and served_mode and args.mode != served_mode:
        summary["mode_mismatch"] = (
            f"--mode={args.mode} but the server reports {served_mode}. The figures "
            f"below describe {served_mode}.")
        print(f"\n  WARNING: {summary['mode_mismatch']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "per_request": results}, indent=2) + "\n",
                   encoding="utf-8")
    print(f"\n  written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
