#!/usr/bin/env python3
"""An inference server for a trained Boussole adapter.

What this serves. A question goes in, and what comes back is the model's
structured answer together with the rows its query actually returned and
whether the figures in its prose are supported by them. Returning the
generation alone would make the server a text endpoint; the point of this
project is that an answer arrives with its evidence.

Why it is written against the same pieces as training. The prompt comes from
`training/sft/format.py`, permission enforcement and result checking from
`training/rlvr/rewards.py`. A server that builds its own prompt is a second
implementation of the format, and the first thing to drift. If the model was
trained on one prompt and served on another, accuracy drops and nothing says
why.

Concurrency. One model, one GPU, and generation is not thread-safe: requests
are serialised through a lock and the queue is bounded. A server that accepts
unbounded concurrent generations on one card does not serve faster, it fails
later and less clearly. The wait is reported in every response so a client
can tell queueing from inference.

The endpoints follow the pattern the application already uses: `/health`
answers without touching anything, `/ready` says whether the model and
database are actually usable, and the work happens on `/v1/answer`.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_removed = [p for p in (str(ROOT), "", ".") if p in sys.path]
for _p in _removed:
    sys.path.remove(_p)
try:
    import torch
except ImportError:
    torch = None
finally:
    for _p in reversed(_removed):
        sys.path.insert(0, _p)

sys.path.insert(0, str(ROOT / "training" / "sft"))
sys.path.insert(0, str(ROOT / "training" / "rlvr"))
sys.path.insert(0, str(ROOT / "training" / "data"))
import format as FMT      # noqa: E402
import rewards as RW      # noqa: E402
import schemas as SCHEMAS  # noqa: E402

STARTED = time.time()


class Engine:
    """Holds the model and answers one question at a time."""

    def __init__(self, model, tokenizer, db_path: str, schema: str = "base",
                 max_new_tokens: int = 192, device: str = "cpu",
                 queue_limit: int = 8, timeout_s: float = 30.0):
        self.model = model
        self.tok = tokenizer
        self.db_path = db_path
        self.schema = schema
        self.max_new_tokens = max_new_tokens
        self.device = device
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._queue = threading.Semaphore(queue_limit)
        self.queue_limit = queue_limit
        self.stats = {"requests": 0, "rejected_busy": 0, "errors": 0,
                      "generated_tokens": 0, "generation_seconds": 0.0}
        self.schema_ddl = SCHEMAS.describe(schema)

    # ------------------------------------------------------------- health

    def ready(self) -> tuple[bool, dict]:
        detail = {"model": self.model is not None, "database": False, "schema": self.schema}
        try:
            con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            con.execute("SELECT 1").fetchone()
            con.close()
            detail["database"] = True
        except sqlite3.Error as e:
            detail["database_error"] = str(e)[:200]
        return bool(detail["model"] and detail["database"]), detail

    # ------------------------------------------------------------ answering

    def _generate(self, prompt: str) -> tuple[str, int, float]:
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=2048)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        n_prompt = enc["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        if self.device == "cuda":
            torch.cuda.synchronize()
        took = time.perf_counter() - t0
        new = out[0][n_prompt:]
        return self.tok.decode(new, skip_special_tokens=True), int(new.shape[0]), took

    def answer(self, question: str) -> dict:
        """The whole path: prompt, generate, enforce, execute, check."""
        if not self._queue.acquire(blocking=False):
            self.stats["rejected_busy"] += 1
            return {"error": "busy",
                    "detail": f"more than {self.queue_limit} requests are already waiting; "
                              f"one card generates one answer at a time",
                    "retry": True}
        queued_at = time.perf_counter()
        try:
            with self._lock:
                waited = time.perf_counter() - queued_at
                self.stats["requests"] += 1
                prompt = FMT.to_example(
                    {"question": question, "family": "served", "schema": self.schema,
                     "kind": "sql"}, self.schema_ddl).prompt
                try:
                    text, n_tokens, gen_s = self._generate(prompt)
                except Exception as e:                       # noqa: BLE001
                    self.stats["errors"] += 1
                    return {"error": "generation failed", "detail": str(e)[:300]}
                self.stats["generated_tokens"] += n_tokens
                self.stats["generation_seconds"] += gen_s

            obj = RW.extract_json(text) or {}
            sql = RW.extract_sql(text)
            result: dict = {"question": question, "schema": self.schema,
                            "intent": obj.get("intent"), "sql": sql,
                            "note": obj.get("note"),
                            "format_valid": bool(obj) and set(obj) >= {"intent", "sql", "note"},
                            "queued_ms": round(1000 * waited, 1),
                            "generation_ms": round(1000 * gen_s, 1),
                            "generated_tokens": n_tokens,
                            "tokens_per_second": round(n_tokens / gen_s, 1) if gen_s else None}

            if not sql:
                result["rows"] = None
                result["verified"] = None
                return result

            # Permission is enforced here, not by the model. A served model
            # that has learned to decline is not a substitute for a server
            # that refuses.
            allowed, why = RW.permission_ok(sql)
            result["permitted"] = allowed
            if not allowed:
                result["rows"] = None
                result["verified"] = False
                result["refused"] = why
                return result

            con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            con.execute("PRAGMA query_only = ON")
            try:
                cols, rows = RW._run(con, sql)
                result["columns"] = cols
                result["rows"] = rows[:200]
                result["n_rows"] = len(rows)
            except Exception as e:                            # noqa: BLE001
                result["rows"] = None
                result["query_error"] = str(e)[:200]
                result["verified"] = False
                return result
            finally:
                con.close()

            # Whether the prose is supported by the rows the query returned.
            # Served separately from the answer so a caller can decide what to
            # do with an unsupported figure rather than being handed one
            # silently.
            fidelity = RW.reward_numeric_fidelity(obj.get("note") or "", rows)
            result["verified"] = fidelity.components.get("numeric_fidelity") == 1.0
            result["verification_note"] = fidelity.notes[0] if fidelity.notes else ""
            return result
        finally:
            self._queue.release()


class Handler(BaseHTTPRequestHandler):
    engine: Engine = None       # set on the class before serving
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):      # quieter: one line per request
        sys.stderr.write(f"{self.address_string()} {fmt % a}\n")

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):                    # noqa: N802
        if self.path == "/health":
            # No I/O: a liveness probe that touches the database reports the
            # database's health as the process's, and a slow database then
            # gets the process restarted.
            self._send(200, {"status": "ok", "uptime_s": round(time.time() - STARTED, 1)})
        elif self.path == "/ready":
            ok, detail = self.engine.ready()
            self._send(200 if ok else 503, {"ready": ok, **detail})
        elif self.path == "/metrics":
            s = dict(self.engine.stats)
            s["mean_tokens_per_second"] = (
                round(s["generated_tokens"] / s["generation_seconds"], 1)
                if s["generation_seconds"] else None)
            self._send(200, s)
        else:
            self._send(404, {"error": "not found",
                             "endpoints": ["/health", "/ready", "/metrics", "/v1/answer"]})

    def do_POST(self):                   # noqa: N802
        if self.path != "/v1/answer":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError) as e:
            self._send(400, {"error": "bad request", "detail": str(e)[:200]})
            return
        question = (payload.get("question") or "").strip()
        if not question:
            self._send(400, {"error": "question is required"})
            return
        out = self.engine.answer(question)
        code = 503 if out.get("error") == "busy" else (500 if "error" in out else 200)
        self._send(code, out)


def build_engine(args) -> Engine:
    if torch is None:
        raise SystemExit("torch is not installed")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    revision = args.revision
    if revision == "@lock":
        lock = json.loads((ROOT / "gpu" / "models.lock.json").read_text(encoding="utf-8"))
        entry = lock.get(args.model_id) or {}
        revision = entry.get("revision")
        if not revision:
            raise SystemExit(f"{args.model_id} has no pinned revision in "
                             f"gpu/models.lock.json; serving an unpinned model makes a "
                             f"latency measurement unreproducible")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_id, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, revision=revision,
        dtype=torch.bfloat16 if device != "cpu" else torch.float32)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"adapter: {args.adapter}, rank {model.peft_config['default'].r}")
    model = model.to(device).eval()
    return Engine(model, tok, args.db, schema=args.schema,
                  max_new_tokens=args.max_new_tokens, device=device,
                  queue_limit=args.queue_limit)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", help="the trained adapter to serve")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="@lock")
    ap.add_argument("--db", default=str(ROOT / "training" / "datasets" / "_schemas" / "base.db"))
    ap.add_argument("--schema", default="base")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--device")
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--queue-limit", type=int, default=8)
    args = ap.parse_args()

    Handler.engine = build_engine(args)
    ok, detail = Handler.engine.ready()
    print(f"ready: {ok} {detail}")
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving on http://{args.host}:{args.port}  "
          f"(/health /ready /metrics /v1/answer)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
