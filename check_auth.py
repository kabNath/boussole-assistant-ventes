"""Checks password protection and the one-question-at-a-time lock of the HTTP server.
Fake model (no Ollama), temporary app.db. Usage: python check_auth.py"""
import json
import os
import sys
import tempfile
import threading
import time

tmp = tempfile.mkdtemp()
os.environ["APP_DB"] = os.path.join(tmp, "app.db")

import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import chatbot_core as cc  # noqa: E402
import memory  # noqa: E402
import server  # noqa: E402
import store  # noqa: E402

fails = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


calls = []          # (question, start, end)
SLEEP = {"s": 0.0}


def fake_answer(history, client=None, on_event=None, summary="", intent="auto"):
    q = history[-1]["content"]
    start = time.time()
    if on_event:
        on_event({"type": "thinking", "step": 0})
    time.sleep(SLEEP["s"])
    calls.append((q, start, time.time()))
    return {"text": f"Answer to {q}", "queries": [("SELECT 1", pd.DataFrame({"x": [1]}))], "sources": [],
            "verified": True, "unsupported": [], "corrections": 0}


cc.answer = fake_answer
cc._client = lambda: object()
memory.rewrite_standalone = lambda client, model, recent, q, summary="": q
memory.maybe_summarize = lambda *a, **k: None


def events(resp):
    return [json.loads(line[6:]) for line in resp.text.split("\n\n") if line.startswith("data: ")]


def hit(c, method, path, **kw):
    if method == "POST":
        return c.post(path, json=kw.pop("json", {"message": "hello", "no_cache": True}), **kw)
    return c.get(path, **kw)


ROUTES = [("GET", "/"), ("GET", "/api/sessions"), ("GET", "/api/status"), ("GET", "/api/kpis"), ("POST", "/api/chat")]

# a) password set
server.configure_auth(user="tester", password="s3cret")  # privacy-check: allow -- test fixture, not a real credential
c = TestClient(server.app)
for m, p in ROUTES:
    r = hit(c, m, p)
    check(f"{m} {p}: no credentials -> 401", r.status_code == 401)
    check(f"{m} {p}: WWW-Authenticate header", r.headers.get("www-authenticate") == 'Basic realm="Boussole"')
    check(f"{m} {p}: wrong password -> 401", hit(c, m, p, auth=("tester", "nope")).status_code == 401)
    check(f"{m} {p}: wrong user -> 401", hit(c, m, p, auth=("admin", "s3cret")).status_code == 401)
    check(f"{m} {p}: right credentials -> 200", hit(c, m, p, auth=("tester", "s3cret")).status_code == 200)
check("malformed Authorization header -> 401", c.get("/", headers={"Authorization": "Basic !!!"}).status_code == 401)
check("Bearer scheme -> 401", c.get("/", headers={"Authorization": "Bearer s3cret"}).status_code == 401)
check("no body of the app leaks on 401", "Boussole" not in c.get("/").text)
check("no chat work done for unauthenticated calls", not calls or all(q == "hello" for q, _, _ in calls))
n_before = len(calls)
hit(c, "POST", "/api/chat")
check("unauthenticated /api/chat does not run the model", len(calls) == n_before)

# b) password not set
server.configure_auth(user="tester", password="")
c = TestClient(server.app)
for m, p in ROUTES:
    check(f"{m} {p}: no password configured -> 200 without credentials", hit(c, m, p).status_code == 200)

# c) two concurrent questions never overlap; the second one is told it is queued
calls.clear()
SLEEP["s"] = 0.3
results = {}


def ask(tag, question):
    cl = TestClient(server.app)
    results[tag] = events(cl.post("/api/chat", json={"message": question, "no_cache": True}))


t1 = threading.Thread(target=ask, args=("a", "first question"))
t2 = threading.Thread(target=ask, args=("b", "second question"))
t1.start()
time.sleep(0.1)
t2.start()
time.sleep(0.1)
t_sess = time.time()
r = TestClient(server.app).get("/api/sessions")
check("other routes stay responsive while a question runs", r.status_code == 200 and time.time() - t_sess < 0.25)
t1.join()
t2.join()
check("both questions finished", all(any(e["type"] == "final" for e in results[k]) for k in ("a", "b")))
check("the model ran twice", len(calls) == 2)
if len(calls) == 2:
    (_, s1, e1), (_, s2, e2) = sorted(calls, key=lambda x: x[1])
    check("no overlap in time", s2 >= e1 - 1e-3)
types = {k: [e["type"] for e in v] for k, v in results.items()}
queued = [k for k, v in types.items() if "queued" in v]
check("exactly one request received 'queued'", len(queued) == 1)
check("queued comes before its final event", queued and types[queued[0]].index("queued") < types[queued[0]].index("final"))
check("the first request was not queued", queued and queued[0] == "b")
check("the lock is free afterwards", server.MODEL_LOCK.acquire(blocking=False) and (server.MODEL_LOCK.release() or True))

print()
print("RESULT:", "OK" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
