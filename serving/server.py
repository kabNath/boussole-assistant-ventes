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
sys.path.insert(0, str(ROOT / "training" / "agentic"))
from dataclasses import asdict   # noqa: E402
import env as ENV          # noqa: E402
import format as FMT       # noqa: E402
import policy as POL       # noqa: E402
import rewards as RW       # noqa: E402
import schemas as SCHEMAS  # noqa: E402

STARTED = time.time()


class AgenticEngine:
    """Serves the agentic policy: the real multi-step loop, behind HTTP.

    A second engine rather than a flag inside the first, because the two
    differ in everything that matters. The SQL assistant builds one prompt
    with `training/sft/format.py`, generates once, and executes what comes
    back. The agentic assistant builds its prompts with
    `training/agentic/policy.py`, runs a trajectory through `BoussoleEnv`,
    and the tools, the budget and the error handling are the environment's.

    Serving one adapter through the other's format is the failure this
    separation prevents, and it is a quiet one: the model answers, the output
    parses, and accuracy is simply worse with nothing saying why. Each mode
    carries the format its adapter was trained on and refuses to be used with
    the other.
    """

    MODE = "agentic"

    def __init__(self, model, tokenizer, db_path: str, schema: str = "base",
                 max_new_tokens: int = 96, device: str = "cpu",
                 queue_limit: int = 8, budget_steps: int = 8,
                 budget_queries: int = 4, budget_seconds: float = 30.0):
        self.model = model
        self.tok = tokenizer
        self.db_path = db_path
        self.schema = schema
        self.max_new_tokens = max_new_tokens
        self.device = device
        self.queue_limit = queue_limit
        self.budget = ENV.Budget(steps=budget_steps, queries=budget_queries,
                                 seconds=budget_seconds, tokens=8000)
        self._lock = threading.Lock()
        self._queue = threading.Semaphore(queue_limit)
        self.stats = {"requests": 0, "rejected_busy": 0, "errors": 0,
                      "generated_tokens": 0, "generation_seconds": 0.0,
                      "budget_exhausted": 0, "answered": 0, "declined": 0}

    def ready(self) -> tuple[bool, dict]:
        detail = {"mode": self.MODE, "model": self.model is not None, "database": False,
                  "schema": self.schema, "budget": asdict(self.budget)}
        try:
            con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            con.execute("SELECT 1").fetchone()
            con.close()
            detail["database"] = True
        except sqlite3.Error as e:
            detail["database_error"] = str(e)[:200]
        return bool(detail["model"] and detail["database"]), detail

    def answer(self, question: str) -> dict:
        if not self._queue.acquire(blocking=False):
            self.stats["rejected_busy"] += 1
            return {"error": "busy", "retry": True,
                    "detail": f"more than {self.queue_limit} requests are waiting"}
        queued_at = time.perf_counter()
        try:
            with self._lock:
                waited = time.perf_counter() - queued_at
                self.stats["requests"] += 1
                item = {"question": question, "schema": self.schema, "kind": "sql",
                        "db": self.db_path, "family": "served", "serving": True}
                db_b = Path(self.db_path).with_name(
                    Path(self.db_path).stem + "_b.db")
                if db_b.is_file():
                    item["db_b"] = str(db_b)
                pol = POL.LLMPolicy(self.model, self.tok,
                                    max_new_tokens=self.max_new_tokens,
                                    temperature=0.0, device=self.device)
                t0 = time.perf_counter()
                try:
                    traj = ENV.rollout(item, pol, self.budget)
                except Exception as e:                        # noqa: BLE001
                    self.stats["errors"] += 1
                    return {"error": "rollout failed", "detail": str(e)[:300]}
                took = time.perf_counter() - t0
                tokens = sum(len(r.action_ids) for r in pol.records)
                self.stats["generated_tokens"] += tokens
                self.stats["generation_seconds"] += took

            steps = [{"n": i, "action": st.action, "arguments": st.arguments,
                      "reward": st.reward,
                      "observation": _compact(st.observation)}
                     for i, st in enumerate(traj.steps)]
            final = traj.steps[-1] if traj.steps else None
            if traj.outcome == "budget_exhausted":
                self.stats["budget_exhausted"] += 1
            elif final is not None and final.action == "answer":
                self.stats["answered"] += 1
            elif final is not None:
                self.stats["declined"] += 1

            rows, sql = None, None
            for st in reversed(traj.steps):
                if st.action == "run_sql" and isinstance(st.observation, dict):
                    rows = st.observation.get("rows")
                    sql = st.arguments.get("sql")
                    if rows is not None:
                        break
            out = {"mode": self.MODE, "question": question, "schema": self.schema,
                   "outcome": traj.outcome, "return": None,
                   "steps_taken": len(traj.steps),
                   "tools_used": sorted({st.action for st in traj.steps}),
                   "trajectory": steps,
                   "sql": sql, "rows": None if rows is None else rows[:200],
                   "final_action": final.action if final else None,
                   "answer": (final.arguments.get("text")
                              if final and final.action == "answer" else None),
                   "declined_reason": (final.arguments.get("reason")
                                       or final.arguments.get("question")
                                       if final and final.action in ("abstain", "clarify")
                                       else None),
                   "budget": asdict(self.budget),
                   # Derived from the trajectory, because `rollout` returns the
                   # trajectory and not the environment: `traj.spent` does not
                   # exist and silently returned {}.
                   "budget_spent": {
                       "steps": len(traj.steps),
                       "queries": sum(1 for st in traj.steps if st.action == "run_sql"),
                       "seconds": traj.seconds,
                       "tokens": tokens},
                   "queued_ms": round(1000 * waited, 1),
                   "generation_ms": round(1000 * took, 1),
                   "generated_tokens": tokens,
                   "tokens_per_second": round(tokens / took, 1) if took else None}
            if rows is not None and final and final.action == "answer":
                fidelity = final.observation.get("numeric_fidelity")
                out["verified"] = None if fidelity is None else fidelity == 1.0
            else:
                out["verified"] = None
            return out
        finally:
            self._queue.release()


def _compact(observation) -> dict:
    """An observation, small enough to return in a trajectory."""
    if not isinstance(observation, dict):
        return {}
    out = {}
    for k, v in observation.items():
        if k in ("question", "budget", "actions"):
            continue
        if k == "rows" and isinstance(v, list):
            out["rows"] = v[:5]
            out["n_rows"] = len(v)
        elif k == "schema" and isinstance(v, dict):
            out["schema_tables"] = sorted(v)
        else:
            out[k] = v
    return out


class Engine:
    """Serves the SQL assistant: one prompt, one generation, one execution.

    The format comes from `training/sft/format.py`, which is what the SFT
    adapter was trained on. Serving an agentic adapter through this path
    would hand it a prompt it has never seen.
    """

    MODE = "sql"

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
        # `mode` first, as the SQL engine reports it. It was missing here, so
        # the agentic server's /ready was the one that did not say which mode
        # it was in -- and an agentic adapter served in SQL mode is the
        # mistake this field exists to catch.
        detail = {"mode": self.MODE, "model": self.model is not None,
                  "database": False, "schema": self.schema,
                  "budget": asdict(self.budget) if getattr(self, "budget", None) else None}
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


def prometheus_text(engine) -> str:
    """The server's counters in Prometheus exposition format.

    Counters are counters and gauges are gauges, with the `_total` suffix the
    convention expects, so a rate() over them means what it should. Written by
    hand rather than pulling in a client library: there are nine numbers, and
    a dependency for nine numbers is a dependency to keep patched.
    """
    mode = getattr(engine, "MODE", "sql")
    st = engine.stats
    lines = [
        "# HELP boussole_requests_total Requests accepted for processing.",
        "# TYPE boussole_requests_total counter",
        f'boussole_requests_total{{mode="{mode}"}} {st.get("requests", 0)}',
        "# HELP boussole_rejected_busy_total Requests refused because the queue was full.",
        "# TYPE boussole_rejected_busy_total counter",
        f'boussole_rejected_busy_total{{mode="{mode}"}} {st.get("rejected_busy", 0)}',
        "# HELP boussole_errors_total Requests that failed during generation.",
        "# TYPE boussole_errors_total counter",
        f'boussole_errors_total{{mode="{mode}"}} {st.get("errors", 0)}',
        "# HELP boussole_generated_tokens_total Tokens generated.",
        "# TYPE boussole_generated_tokens_total counter",
        f'boussole_generated_tokens_total{{mode="{mode}"}} {st.get("generated_tokens", 0)}',
        "# HELP boussole_generation_seconds_total Seconds spent generating.",
        "# TYPE boussole_generation_seconds_total counter",
        f'boussole_generation_seconds_total{{mode="{mode}"}} '
        f'{st.get("generation_seconds", 0.0):.6f}',
        "# HELP boussole_queue_limit The bound on concurrent requests.",
        "# TYPE boussole_queue_limit gauge",
        f'boussole_queue_limit{{mode="{mode}"}} {getattr(engine, "queue_limit", 0)}',
        "# HELP boussole_up Whether the model and the database are both usable.",
        "# TYPE boussole_up gauge",
        f'boussole_up{{mode="{mode}"}} {1 if engine.ready()[0] else 0}',
    ]
    if mode == "agentic":
        lines += [
            "# HELP boussole_budget_exhausted_total Episodes that ran out of budget.",
            "# TYPE boussole_budget_exhausted_total counter",
            f'boussole_budget_exhausted_total{{mode="{mode}"}} '
            f'{st.get("budget_exhausted", 0)}',
            "# HELP boussole_answered_total Episodes that ended with an answer.",
            "# TYPE boussole_answered_total counter",
            f'boussole_answered_total{{mode="{mode}"}} {st.get("answered", 0)}',
            "# HELP boussole_declined_total Episodes that ended by declining.",
            "# TYPE boussole_declined_total counter",
            f'boussole_declined_total{{mode="{mode}"}} {st.get("declined", 0)}',
        ]
    return "\n".join(lines) + "\n"


class Handler(BaseHTTPRequestHandler):
    engine: Engine = None       # set on the class before serving
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):      # quieter: one line per request
        sys.stderr.write(f"{self.address_string()} {fmt % a}\n")

    def _send_text(self, code: int, body_text: str) -> None:
        body = body_text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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
            # Prometheus text format, because that is what a Prometheus
            # scrapes. An earlier version served JSON here while the
            # deployment annotated the port for scraping, so the scrape would
            # have succeeded and parsed nothing.
            self._send_text(200, prometheus_text(self.engine))
        elif self.path == "/metrics.json":
            stats = dict(self.engine.stats)
            stats["mean_tokens_per_second"] = (
                round(stats["generated_tokens"] / stats["generation_seconds"], 1)
                if stats["generation_seconds"] else None)
            stats["mode"] = getattr(self.engine, "MODE", "sql")
            self._send(200, stats)
        else:
            self._send(404, {"error": "not found",
                             "endpoints": ["/health", "/ready", "/metrics",
                                           "/metrics.json", "/v1/answer"]})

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


# Which adapter belongs with which mode. Recorded so a mismatch is caught
# rather than served: an agentic adapter behind the SQL endpoint answers,
# parses, and is simply worse, with nothing saying why.
# Ordered by specificity, not symmetric. The first pattern that matches the
# path decides, because the names overlap by construction: "sft_main" is a
# substring of "agentic_sft_main", so a symmetric check reads an agentic
# adapter as an SQL one in one direction and an SQL adapter as agentic in the
# other. Both false readings were produced before this was ordered.
ADAPTER_PATTERNS = (("agentic", "agentic"),
                    ("sql", "teacher_sft"),
                    ("sql", "distil"),
                    ("sql", "grpo"),
                    ("sql", "sft"))


def warn_on_mode_mismatch(mode: str, adapter: str | None) -> str | None:
    """Whether the adapter's name suggests it was trained for another mode.

    A heuristic on the path, deliberately: nothing in a PEFT adapter records
    which prompt format it was trained against, so the name is the only signal
    available. It warns rather than refuses, because a path can be anything --
    but a silent mismatch is the one failure here that produces plausible
    wrong answers instead of an error.
    """
    if not adapter:
        return None
    name = str(adapter).lower()
    looks_like = next((m for m, pattern in ADAPTER_PATTERNS if pattern in name), None)
    if looks_like is None:
        return (f"the adapter path {adapter!r} does not identify which mode it was trained "
                f"for. Make sure it matches --mode {mode}.")
    if looks_like == mode:
        return None
    return (f"the adapter path {adapter!r} looks like a {looks_like} adapter, and this "
            f"server is in {mode} mode. The two were trained on different prompt formats; "
            f"serving one through the other's format degrades it quietly. Start the server "
            f"with --mode {looks_like}, or pass --allow-mode-mismatch.")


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
    load: dict = {"dtype": torch.bfloat16 if device != "cpu" else torch.float32}
    if args.quantisation in ("nf4", "int8"):
        from transformers import BitsAndBytesConfig
        load = {"quantization_config": (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
            if args.quantisation == "nf4"
            else BitsAndBytesConfig(load_in_8bit=True))}
    model = AutoModelForCausalLM.from_pretrained(args.model_id, revision=revision, **load)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"adapter: {args.adapter}, rank {model.peft_config['default'].r}")
    if not getattr(model, "is_loaded_in_4bit", False):
        model = model.to(device)
    model = model.eval()

    warning = warn_on_mode_mismatch(args.mode, args.adapter)
    if warning:
        if args.allow_mode_mismatch:
            print(f"WARNING: {warning}")
        else:
            raise SystemExit(f"refusing to serve: {warning}")

    if args.mode == "agentic":
        return AgenticEngine(model, tok, args.db, schema=args.schema,
                             max_new_tokens=args.max_new_tokens, device=device,
                             queue_limit=args.queue_limit,
                             budget_steps=args.budget_steps,
                             budget_queries=args.budget_queries)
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
    ap.add_argument("--mode", default="sql", choices=["sql", "agentic"],
                    help="sql: one prompt, one generation, one execution, in the format "
                         "the SFT adapter was trained on. agentic: the real multi-step "
                         "loop through BoussoleEnv, in the format the agentic SFT adapter "
                         "was trained on.")
    ap.add_argument("--allow-mode-mismatch", action="store_true",
                    help="serve an adapter whose name suggests the other mode. The "
                         "warning is printed either way.")
    ap.add_argument("--quantisation", default="bf16",
                    choices=["bf16", "fp16", "nf4", "int8"])
    ap.add_argument("--budget-steps", type=int, default=8)
    ap.add_argument("--budget-queries", type=int, default=4)
    args = ap.parse_args()

    Handler.engine = build_engine(args)
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        sys.path.insert(0, str(ROOT / "serving"))
        import boussole_otel
        boussole_otel.enable(sys.modules[__name__], args.mode)
    ok, detail = Handler.engine.ready()
    print(f"ready: {ok} {detail}")
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving {args.mode} on http://{args.host}:{args.port} as "
          f"{args.quantisation}  (/health /ready /metrics /v1/answer)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
