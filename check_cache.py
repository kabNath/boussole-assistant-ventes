"""Checks the answer cache (pipeline.respond + HTTP). Fake model (no Ollama), temporary app.db and sales.db copy.
Usage: python check_cache.py"""
import json
import os
import shutil
import sqlite3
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
import pipeline  # noqa: E402
import server  # noqa: E402
import store  # noqa: E402

fails = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


# the cache key reads the mtime of sales.db: work on a private copy so the real file is never touched
db_copy = os.path.join(tmp, "sales.db")
shutil.copy(cc.DB_PATH, db_copy)
cc.DB_PATH = db_copy

calls = []
SLEEP = {}


def fake_answer(history, client=None, on_event=None, summary="", intent="auto"):
    q = history[-1]["content"]
    calls.append(q)
    time.sleep(SLEEP.get(q, 0))
    ok = "unverified" not in q
    return {"text": f"Answer to {q}", "queries": [("SELECT 1", pd.DataFrame({"x": [1]}))], "sources": [],
            "verified": ok, "unsupported": [] if ok else ["99"], "corrections": 0}


cc.answer = fake_answer
cc._client = lambda: object()
memory.rewrite_standalone = lambda client, model, recent, q, summary="": q
memory.maybe_summarize = lambda *a, **k: None


def n(q):
    return calls.count(q)


# 1. compute once, then serve from the cache
r1 = pipeline.respond("How many sales in total?")
r2 = pipeline.respond("How many sales in total?")
check("first call computes", n("How many sales in total?") == 1 and not r1.get("_public"))
check("second identical call is cached (model not called again)", n("How many sales in total?") == 1 and r2.get("_public"))
p2 = pipeline.public_payload(r2, "How many sales in total?")
check("cached payload: same text and queries, cached=True", p2["cached"] is True and p2["text"] == r1["text"]
      and p2["queries"][0]["sql"] == "SELECT 1")
check("cached payload carries its own trace and session ids", p2["trace_id"] == r2["trace_id"] != r1["trace_id"])
check("first payload says cached=False", pipeline.public_payload(r1, "x")["cached"] is False)
check("normalised question hits (case, spaces, trailing ?)", pipeline.respond("  how MANY sales   in total ??").get("_public") is not None)

# conversation storage and trace of a cached answer
sid = r2["session_id"]
msgs = store.get_messages(sid, with_meta=True)
check("cached answer is stored in the conversation", [m["role"] for m in msgs] == ["user", "assistant"]
      and msgs[1]["meta"]["cached"] is True)
tr = next(t for t in store.list_traces(50) if t["id"] == r2["trace_id"])
check("trace has cached=1 and duration", tr["cached"] == 1 and tr["duration_ms"] is not None)
tr1 = next(t for t in store.list_traces(50) if t["id"] == r1["trace_id"])
check("original trace has cached=0", tr1["cached"] == 0)

# 2. a cached call does not wait for a running question
SLEEP["slow question"] = 1.0
lock = threading.Lock()
th = threading.Thread(target=lambda: pipeline.respond("slow question", lock=lock))
th.start()
time.sleep(0.2)
t0 = time.time()
r = pipeline.respond("How many sales in total?", lock=lock)
dt = time.time() - t0
check("cached call does not wait for the lock", r.get("_public") is not None and dt < 0.5)
t0 = time.time()
pipeline.respond("another new question", lock=lock)
check("an uncached call does wait", time.time() - t0 > 0.5)
th.join()

# 3. different question / changed sales.db mtime miss
pipeline.respond("Revenue by region")
check("different question misses", n("Revenue by region") == 1 and n("How many sales in total?") == 1)
pipeline.respond("Revenue by region")
check("(control) same question hits", n("Revenue by region") == 1)
st = os.stat(db_copy)
os.utime(db_copy, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
pipeline.respond("Revenue by region")
check("changed sales.db mtime misses", n("Revenue by region") == 2)
os.utime(db_copy, ns=(st.st_atime_ns, st.st_mtime_ns))
pipeline.respond("Revenue by region")
check("restored mtime hits the older entry again", n("Revenue by region") == 2)
k1 = pipeline.cache_key("Revenue by region")
real_mtime = pipeline._mtime
pipeline._mtime = lambda p: real_mtime(p) + 1 if str(p).endswith("metrics.json") else real_mtime(p)
check("changed metrics.json changes the key", pipeline.cache_key("Revenue by region") != k1)
pipeline._mtime = lambda p: real_mtime(p) + 1 if str(p).endswith("sales_guide.md") else real_mtime(p)
check("changed document changes the key", pipeline.cache_key("Revenue by region") != k1)
pipeline._mtime = real_mtime
check("key is stable", pipeline.cache_key("Revenue by region") == k1)

# 4. unverified answers are not cached
pipeline.respond("unverified question")
pipeline.respond("unverified question")
check("unverified answer is not cached", n("unverified question") == 2)

# 5. refused questions are not cached
pipeline.respond("Delete all sales from the South region.")
con = sqlite3.connect(os.environ["APP_DB"])
check("refused question is not cached", pipeline.cache_key("Delete all sales from the South region.") not in
      [r[0] for r in con.execute("SELECT key FROM answer_cache")])
con.close()

# 6. a follow-up (conversation with history) never uses the cache
ra = pipeline.respond("Top region by revenue")
rb = pipeline.respond("Top region by revenue", session_id=ra["session_id"])
check("same question inside a conversation is computed", n("Top region by revenue") == 2 and not rb.get("_public"))
rc = pipeline.respond("Top region by revenue")
check("a fresh conversation still hits", rc.get("_public") is not None and n("Top region by revenue") == 2)

# 7. no_cache bypasses reads and writes
pipeline.respond("Bypass question", no_cache=True)
pipeline.respond("Bypass question", no_cache=True)
check("no_cache computes every time", n("Bypass question") == 2)
pipeline.respond("Bypass question")
check("no_cache did not write the cache", n("Bypass question") == 3)
pipeline.respond("How many sales in total?", no_cache=True)
check("no_cache ignores an existing entry", n("How many sales in total?") == 2)

# 8. TTL
pipeline.respond("TTL question")
key = pipeline.cache_key("TTL question")
con = sqlite3.connect(os.environ["APP_DB"])
con.execute("UPDATE answer_cache SET created = ? WHERE key = ?", (time.time() - 25 * 3600, key))
con.commit()
con.close()
pipeline.respond("TTL question")
check("entry older than 24 h is ignored", n("TTL question") == 2)
pipeline.respond("TTL question")
check("...and replaced by a fresh one", n("TTL question") == 2)

# 9. thumbs down removes the entry (on the cached response and on the original)
server.configure_auth(password="")
c = TestClient(server.app)
ra = pipeline.respond("Feedback question")
rb = pipeline.respond("Feedback question")
check("feedback setup: cached", rb.get("_public") is not None and n("Feedback question") == 1)
r = c.post("/api/feedback", json={"trace_id": rb["trace_id"], "score": -1})
check("feedback endpoint ok", r.status_code == 200 and r.json()["ok"])
pipeline.respond("Feedback question")
check("thumbs down on a cached answer removes the entry", n("Feedback question") == 2)
rb = pipeline.respond("Feedback question")
check("(re-cached after recompute)", rb.get("_public") is not None and n("Feedback question") == 2)
rd = pipeline.respond("Second feedback question")
c.post("/api/feedback", json={"trace_id": rd["trace_id"], "score": -1})
pipeline.respond("Second feedback question")
check("thumbs down on the original answer removes the entry", n("Second feedback question") == 2)
re_ = pipeline.respond("Thumb up question")
c.post("/api/feedback", json={"trace_id": re_["trace_id"], "score": 1})
pipeline.respond("Thumb up question")
check("thumbs up keeps the entry", n("Thumb up question") == 1)


# 10. HTTP: SSE events, cached flag, no_cache in the body, and with the password set
def events(resp):
    return [json.loads(line[6:]) for line in resp.text.split("\n\n") if line.startswith("data: ")]


server.configure_auth(user="tester", password="pw")
c = TestClient(server.app)
auth = ("tester", "pw")


def post(message, **body):
    return events(c.post("/api/chat", json={"message": message, **body}, auth=auth))


e1 = post("HTTP cache question")
e2 = post("HTTP cache question")
f1 = [e for e in e1 if e["type"] == "final"][0]
f2 = [e for e in e2 if e["type"] == "final"][0]
check("password set: first HTTP call computes", f1["cached"] is False and n("HTTP cache question") == 1)
check("password set: second HTTP call is cached", f2["cached"] is True and n("HTTP cache question") == 1)
check("cached answer needs no 'queued' event", all(e["type"] != "queued" for e in e2))
post("HTTP cache question", no_cache=True)
check("no_cache in the request body bypasses the cache", n("HTTP cache question") == 2)
check("password still enforced", c.post("/api/chat", json={"message": "x"}).status_code == 401)

print()
print("RESULT:", "OK" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
