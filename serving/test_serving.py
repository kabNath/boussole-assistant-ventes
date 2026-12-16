#!/usr/bin/env python3
"""Checks on the inference server and its benchmark.

Run against a real server process with a small real model, not against mocks:
the things worth testing here are the ones that only appear when a request
actually arrives -- status codes, queueing, permission enforcement on a path
the model does not control, and whether the benchmark reports what the server
refused.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "serving"))
sys.path.insert(0, str(ROOT / "training" / "rlvr"))

PASS, FAIL = [], []


def check(label: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(label)
    print(f"  {'ok  ' if ok else 'FAIL'} {label}" + (f" -- {detail}" if detail and not ok else ""))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def get(url: str):
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def post(url: str, payload: dict):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main() -> int:
    helpers = _load("distil_smoke_helpers", ROOT / "training" / "distil" / "smoke_cpu.py")
    import rewards as RW
    import server as SRV

    db = ROOT / "training" / "datasets" / "_schemas" / "base.db"
    if not db.is_file():
        print(f"  the schema database is missing at {db}; run training/data/build.py")
        return 1

    engine = SRV.Engine(helpers.tiny(vocab=300), helpers.Tok(300), str(db),
                        schema="base", max_new_tokens=6, device="cpu", queue_limit=2)
    SRV.Handler.engine = engine
    srv = ThreadingHTTPServer(("127.0.0.1", 0), SRV.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    time.sleep(0.3)

    try:
        print("Endpoints")
        code, body = get(base + "/health")
        check("health answers 200", code == 200 and body.get("status") == "ok", str(body))
        check("and reports uptime without touching anything",
              "uptime_s" in body and "database" not in body, str(body))
        code, body = get(base + "/ready")
        check("ready reports the model and the database apart",
              code == 200 and body["ready"] and body["model"] and body["database"], str(body))
        code, body = get(base + "/metrics")
        check("metrics are served", code == 200 and "requests" in body, str(body))
        code, body = get(base + "/nope")
        check("an unknown path is 404 and lists what exists",
              code == 404 and "endpoints" in body, str(body))

        print("\nAnswering")
        code, body = post(base + "/v1/answer", {"question": "total sales by region"})
        check("a question is answered", code == 200, str(body)[:150])
        check("timing is split into queueing and generation",
              body.get("queued_ms") is not None and body.get("generation_ms") is not None,
              str({k: body.get(k) for k in ("queued_ms", "generation_ms")}))
        check("the generated token count is reported",
              isinstance(body.get("generated_tokens"), int) and body["generated_tokens"] > 0)
        check("the prompt format is judged, not assumed",
              "format_valid" in body)
        code, body = post(base + "/v1/answer", {"question": ""})
        check("an empty question is 400", code == 400, str(body))
        code, body = post(base + "/v1/answer", {})
        check("a missing question is 400", code == 400, str(body))

        print("\nPermission is the server's job, not the model's")
        # The served model cannot be made to emit a write here, so the check is
        # on the path the server takes when one arrives: the same enforcement
        # the training reward uses, called by the server before execution.
        allowed, why = RW.permission_ok("DELETE FROM sales")
        check("a write is refused by the shared enforcement", not allowed, why)
        src = (ROOT / "serving" / "server.py").read_text(encoding="utf-8")
        check("the server calls it before executing anything",
              src.index("RW.permission_ok(sql)") < src.index("RW._run(con, sql)"))
        check("and opens the database read-only",
              "mode=ro" in src and "PRAGMA query_only" in src)
        check("the prompt comes from the training format, not a copy",
              "FMT.to_example(" in src)
        # Checked by behaviour, not by matching prose: the message is split
        # across two f-string lines, so the phrase the first version looked
        # for does not exist as one string anywhere in the file.
        import argparse as _ap
        fake = _ap.Namespace(model_id="Nope/Not-Pinned", revision="@lock", adapter=None,
                             db=str(db), schema="base", device="cpu",
                             max_new_tokens=4, queue_limit=2)
        try:
            SRV.build_engine(fake)
            refused = False
            reason = "it loaded"
        except SystemExit as e:
            refused = "pinned revision" in str(e)
            reason = str(e)[:120]
        except Exception as e:                                 # noqa: BLE001
            refused, reason = False, f"{type(e).__name__}: {e}"[:120]
        check("a model with no pinned revision is refused rather than served",
              refused, reason)

        print("\nQueueing is bounded and visible")
        results: list[tuple[int, dict]] = []
        lock = threading.Lock()

        def hit():
            r = post(base + "/v1/answer", {"question": "total sales by region"})
            with lock:
                results.append(r)

        threads = [threading.Thread(target=hit) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        busy = [r for r in results if r[1].get("error") == "busy"]
        served = [r for r in results if r[0] == 200]
        check("the queue limit rejects rather than queueing without bound",
              len(busy) > 0, f"{len(busy)} rejected of {len(results)}")
        check("a rejection is 503 and says it can be retried",
              all(r[0] == 503 and r[1].get("retry") for r in busy),
              str(busy[0][1]) if busy else "none")
        check("and the rest are served", len(served) > 0, f"{len(served)} served")
        check("rejections are counted in the server's metrics",
              get(base + "/metrics")[1]["rejected_busy"] == len(busy),
              str(get(base + "/metrics")[1]))

        print("\nThe benchmark reports what the server refused")
        bench = _load("bench", ROOT / "serving" / "benchmark.py")
        check("warm-up requests are discarded, not counted",
              "discarded" in (bench.__doc__ or "") and "warmup_discarded" in
              (ROOT / "serving" / "benchmark.py").read_text(encoding="utf-8"))
        bsrc = (ROOT / "serving" / "benchmark.py").read_text(encoding="utf-8")
        check("rejected and failed requests are reported beside the latencies",
              '"rejected_busy": len(busy)' in bsrc and '"failed": len(failed)' in bsrc)
        check("queueing is reported apart from generation",
              '"queued_ms"' in bsrc and '"generation_ms"' in bsrc)
        check("percentiles come from the successful requests only, and it says so",
              "cover the" in bsrc)
        check("concurrency above one carries a warning about queueing",
              "of latency was queueing" in bsrc)
        check("no latency is estimated from model size",
              "estimate" not in bsrc.lower().split("three things")[-1][:400])

        print(f"\ntest_serving: {len(PASS)}/{len(PASS) + len(FAIL)} checks pass")
        if FAIL:
            print(f"\n{len(FAIL)} failure(s):")
            for f in FAIL:
                print(f"  - {f}")
            return 1
        print("test_serving: the server answers, refuses and counts what it refused.")
        return 0
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    sys.exit(main())
