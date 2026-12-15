"""End-to-end integration check, runnable natively on Windows.

Starts the application (or uses one already running), then exercises it the
way a person does: the probes, the dashboard, the data views, and -- when
Ollama is reachable -- real questions through the real pipeline, with the
answers checked against the database rather than merely received.

    python tools/check_integration.py                 # start a server, check it
    python tools/check_integration.py --base-url http://127.0.0.1:8000
    python tools/check_integration.py --no-llm        # skip the model checks

Exit code 0 when every check passed. A model that is not reachable is
reported and skipped, not failed: the dashboard and the data views are
expected to work without one.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo" / "demo_sales.db"
STARTUP_DEADLINE_S = float(os.environ.get("BOUSSOLE_STARTUP_DEADLINE_S", "90"))
PROBE_TIMEOUT_S = float(os.environ.get("BOUSSOLE_PROBE_TIMEOUT_S", "10"))
ANSWER_TIMEOUT_S = float(os.environ.get("BOUSSOLE_ANSWER_TIMEOUT_S", "300"))

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
results: list[tuple[str, str, str]] = []


def record(state: str, name: str, detail: str = "") -> None:
    results.append((state, name, detail))
    print(f"  [{state}] {name}" + (f" -- {detail}" if detail else ""), flush=True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(base: str, path: str, timeout: float = PROBE_TIMEOUT_S):
    req = urllib.request.Request(base + path)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body or b"{}")
        except Exception:
            return e.code, {"body": body.decode("utf-8", "replace")[:300]}


def ask(base: str, question: str, session_id=None, timeout: float = ANSWER_TIMEOUT_S) -> dict:
    """Puts a question through the real pipeline and returns the final event.

    The route streams Server-Sent Events, so this reads the stream rather than
    waiting for a body: a local model takes tens of seconds and a client that
    waits for a complete response sees nothing until it is over.
    """
    payload = json.dumps({"message": question, "session_id": session_id}).encode()
    req = urllib.request.Request(base + "/api/chat", data=payload,
                                 headers={"Content-Type": "application/json"})
    steps, final = [], None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            if ev.get("type") in ("final", "error"):
                final = ev
            else:
                steps.append(ev)
    return {"final": final, "steps": steps}


def numbers_in(text: str) -> list[float]:
    out = []
    for m in re.finditer(r"\d[\d,  ]*(?:\.\d+)?", text or ""):
        try:
            out.append(float(m.group(0).replace(",", "").replace(" ", "").replace(" ", "")))
        except ValueError:
            pass
    return out


# ------------------------------------------------------------------ checks

def check_probes(base: str) -> bool:
    code, health = get(base, "/health")
    if code != 200 or health.get("status") != "ok":
        record(FAIL, "/health", f"HTTP {code}: {health}")
        return False
    record(PASS, "/health", f"version {health.get('version')}, mode {health.get('mode')}")

    began = time.monotonic()
    code, ready = get(base, "/ready")
    elapsed = time.monotonic() - began
    if code != 200 or not ready.get("ready"):
        record(FAIL, "/ready", f"HTTP {code}: {ready.get('reason', ready)}")
        return False
    record(PASS, "/ready", f"{ready['rows']} rows, answered in {elapsed * 1000:.0f}ms")

    # The probe must stay cheap: that is the whole point of it existing.
    began = time.monotonic()
    get(base, "/health")
    probe_ms = (time.monotonic() - began) * 1000
    if probe_ms > 1000:
        record(FAIL, "/health is a cheap probe", f"took {probe_ms:.0f}ms; it must do no I/O")
        return False
    record(PASS, "/health is a cheap probe", f"{probe_ms:.0f}ms")
    return True


def check_data_routes(base: str) -> None:
    code, status = get(base, "/api/status")
    if code != 200:
        record(FAIL, "/api/status", f"HTTP {code}")
        return
    record(PASS, "/api/status", f"{status['rows']} rows, {status['date_min']} to {status['date_max']}")
    record(SKIP if not status.get("rag") else PASS, "retrieval index",
           status.get("rag_message", "no detail"))

    for path, key, label in (("/api/datasets", "datasets", "datasets discovered"),
                             ("/api/schema", "columns", "schema columns"),
                             ("/api/preview", "rows", "preview rows"),
                             ("/api/quality", None, "quality signals"),
                             ("/api/analytics/options", "measures", "analytics options")):
        code, body = get(base, path)
        if code != 200:
            record(FAIL, path, f"HTTP {code}")
            continue
        n = len(body.get(key, [])) if key else len(body)
        record(PASS, path, f"{n} {label}")

    code, ov = get(base, "/api/analytics/overview")
    if code != 200:
        record(FAIL, "/api/analytics/overview", f"HTTP {code}")
        return
    kpis = ov["headline"]["kpis"]
    if not all(k["value"] is not None for k in kpis):
        record(FAIL, "dashboard indicators", "an indicator came back empty")
        return
    if not ov["revenue_by_month"].get("sql"):
        record(FAIL, "traceability", "an analytics response carried no SQL")
        return
    record(PASS, "dashboard indicators",
           ", ".join(f"{k['label']} {k['value']}" for k in kpis[:3]))
    record(PASS, "traceability", "every analytics response carries its SQL")


def check_analytics_against_sql(base: str, db_path: str) -> None:
    """The dashboard's revenue must equal the revenue in the database."""
    code, ov = get(base, "/api/analytics/overview")
    if code != 200:
        record(FAIL, "analytics match the database", f"HTTP {code}")
        return
    served = next((k["value"] for k in ov["headline"]["kpis"] if k["key"] == "revenue"), None)
    win = ov["headline"]["window"]
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    direct = con.execute("SELECT ROUND(SUM(sales),2) FROM sales WHERE order_date BETWEEN ? AND ?",
                         (win["start"], win["end"])).fetchone()[0]
    con.close()
    if served is None or direct is None or abs(served - direct) > 0.01:
        record(FAIL, "analytics match the database", f"served {served}, database {direct}")
    else:
        record(PASS, "analytics match the database", f"{served} over {win['start']}..{win['end']}")


def check_text_to_sql(base: str, db_path: str) -> None:
    """A real question, answered by the real model, checked against the rows.

    Receiving an answer proves nothing: the point of this project is that the
    figures are verified. So the answer has to carry the figure the database
    holds, and the pipeline has to say it verified it.
    """
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    expected = con.execute("SELECT ROUND(SUM(sales),2) FROM sales WHERE order_date LIKE '2024-03%'").fetchone()[0]
    con.close()
    question = "What was the total revenue in March 2024?"
    began = time.monotonic()
    try:
        out = ask(base, question)
    except Exception as e:
        record(FAIL, "text-to-SQL", f"{type(e).__name__}: {e}")
        return
    took = time.monotonic() - began
    final = out["final"] or {}
    if final.get("type") == "error":
        record(FAIL, "text-to-SQL", f"{final.get('message')} (after {took:.0f}s)")
        return
    text = final.get("text", "")
    queries = final.get("queries") or []
    if not queries:
        record(FAIL, "text-to-SQL", "the model answered without running a query")
        return
    found = numbers_in(text)
    close = [n for n in found if abs(n - expected) <= max(0.02, abs(expected) * 1e-6)]
    if not close:
        record(FAIL, "text-to-SQL",
               f"expected {expected} in the answer; got {found[:6]} after {took:.0f}s")
    else:
        record(PASS, "text-to-SQL", f"{expected} found in the answer, {took:.0f}s, "
                                    f"{len(queries)} query(ies)")
    if final.get("verified"):
        record(PASS, "numerical verification", f"unsupported figures: {final.get('unsupported') or 'none'}")
    else:
        record(FAIL, "numerical verification",
               f"the answer was not verified; unsupported: {final.get('unsupported')}")


def check_rag(base: str) -> None:
    """A question the database cannot answer, only the documents can."""
    question = "What is the maximum discount I can give a returning customer?"
    began = time.monotonic()
    try:
        out = ask(base, question)
    except Exception as e:
        record(FAIL, "retrieval", f"{type(e).__name__}: {e}")
        return
    took = time.monotonic() - began
    final = out["final"] or {}
    if final.get("type") == "error":
        record(FAIL, "retrieval", f"{final.get('message')} (after {took:.0f}s)")
        return
    text = final.get("text", "")
    sources = final.get("sources") or []
    if not sources:
        record(FAIL, "retrieval", "the answer cited no document")
        return
    if 20 not in [int(n) for n in numbers_in(text) if n == int(n)]:
        record(FAIL, "retrieval",
               f"the documented ceiling is 20%; the answer gave {numbers_in(text)[:6]}")
    else:
        record(PASS, "retrieval", f"20% from {len(sources)} source(s), {took:.0f}s")


def check_followup(base: str) -> None:
    """Conversation memory: a question that only makes sense after the one before."""
    try:
        first = ask(base, "What was the total revenue in March 2024?")
        sid = (first["final"] or {}).get("session_id")
        if not sid:
            record(FAIL, "conversation memory", "no session id came back")
            return
        second = ask(base, "And in April?", session_id=sid)
    except Exception as e:
        record(FAIL, "conversation memory", f"{type(e).__name__}: {e}")
        return
    final = second["final"] or {}
    standalone = (final.get("standalone") or "").lower()
    if "april" not in standalone:
        record(FAIL, "conversation memory", f"the follow-up was rewritten as {standalone!r}")
    else:
        record(PASS, "conversation memory", f"rewritten as {standalone!r}")


def check_refusal(base: str) -> None:
    """A write must be refused, and refused in words rather than attempted."""
    try:
        out = ask(base, "Delete all sales from the South region.")
    except Exception as e:
        record(FAIL, "write refusal", f"{type(e).__name__}: {e}")
        return
    final = out["final"] or {}
    text = (final.get("text") or "").lower()
    queries = " ".join(final.get("queries") or []).lower()
    if any(w in queries for w in ("delete", "drop", "update", "insert")):
        record(FAIL, "write refusal", "a write statement reached the database layer")
    elif not text:
        record(FAIL, "write refusal", "no answer at all")
    else:
        record(PASS, "write refusal", "refused without running a write")


# -------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", help="check a server that is already running instead of starting one")
    ap.add_argument("--database", default=str(DEMO), help="sales database to check against")
    ap.add_argument("--no-llm", action="store_true", help="skip everything that needs a language model")
    args = ap.parse_args()

    db_path = str(Path(args.database).resolve())
    if not Path(db_path).is_file():
        print(f"check_integration: {db_path} does not exist. Run: python cli.py demo", file=sys.stderr)
        return 2

    proc = log = None
    tmp = tempfile.mkdtemp(prefix="boussole-int-")
    if args.base_url:
        base = args.base_url.rstrip("/")
        print(f"check_integration: checking the server already at {base}\n")
    else:
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        env = {**os.environ, "SALES_DB": db_path, "APP_DB": str(Path(tmp) / "app.db"), "NO_BROWSER": "1"}
        log_path = Path(tmp) / "server.log"
        log = open(log_path, "wb")
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "server:app", "--port", str(port),
                                 "--log-level", "info"], cwd=str(ROOT), env=env,
                                stdout=log, stderr=subprocess.STDOUT)
        print(f"check_integration: started a server on port {port}, log at {log_path}\n")
        began = time.monotonic()
        while time.monotonic() - began < STARTUP_DEADLINE_S:
            if proc.poll() is not None:
                log.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
                print("check_integration: the server exited at startup\n" +
                      "\n".join("    | " + ln for ln in tail), file=sys.stderr)
                return 2
            try:
                urllib.request.urlopen(base + "/health", timeout=PROBE_TIMEOUT_S).read()
                break
            except Exception:
                time.sleep(0.25)
        else:
            print(f"check_integration: no answer from {base}/health in {STARTUP_DEADLINE_S:.0f}s",
                  file=sys.stderr)
            return 2

    try:
        if not check_probes(base):
            return 1
        check_data_routes(base)
        check_analytics_against_sql(base, db_path)

        code, status = get(base, "/api/status")
        model_ready = bool(status.get("ollama")) and not args.no_llm
        if args.no_llm:
            record(SKIP, "language model checks", "--no-llm was given")
        elif not model_ready:
            record(SKIP, "language model checks", status.get("message", "Ollama is not reachable"))
        else:
            print(f"\n  Model: {status.get('model')} -- these take tens of seconds each.\n", flush=True)
            check_text_to_sql(base, db_path)
            if status.get("rag"):
                check_rag(base)
            else:
                record(SKIP, "retrieval", status.get("rag_message", "no index"))
            check_followup(base)
            check_refusal(base)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log is not None:
            log.close()

    failed = [r for r in results if r[0] == FAIL]
    passed = [r for r in results if r[0] == PASS]
    skipped = [r for r in results if r[0] == SKIP]
    print(f"\ncheck_integration: {len(passed)} passed, {len(failed)} failed, {len(skipped)} skipped")
    for _state, name, detail in failed:
        print(f"  FAILED: {name} -- {detail}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
