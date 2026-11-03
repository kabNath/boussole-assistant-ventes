"""Checks the conversation storage and API (sidebar backend) against a temporary app.db.
No Ollama needed. Usage: python check_conversations.py"""
import os
import sqlite3
import sys
import tempfile

tmp = tempfile.mkdtemp()
os.environ["APP_DB"] = os.path.join(tmp, "app.db")

import store  # noqa: E402

fails = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


# 1. migration of an old database (no title / meta columns)
old = os.path.join(tmp, "old.db")
con = sqlite3.connect(old)
con.executescript("""
CREATE TABLE sessions (id TEXT PRIMARY KEY, created REAL, updated REAL, summary TEXT DEFAULT '', summarized_upto INTEGER DEFAULT 0);
CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, created REAL);
INSERT INTO sessions(id, created, updated) VALUES ('old1', 1, 2);
INSERT INTO messages(session_id, role, content, created) VALUES ('old1', 'user', 'Legacy question', 1);
""")
con.commit()
con.close()
store.APP_DB = old
lst = store.list_sessions()
check("migration keeps old conversations", [s["id"] for s in lst] == ["old1"])
check("migration derives a title from the first question", lst and lst[0]["title"] == "Legacy question")
check("old messages readable with meta=None", store.get_messages("old1", with_meta=True)[0]["meta"] is None)
store.APP_DB = os.environ["APP_DB"]

# 2. creation, title, meta
a = store.ensure_session()
b = store.ensure_session()
check("empty sessions are not listed", store.list_sessions() == [])
store.add_message(a, "user", "How many units did we sell today?")
store.set_title_if_empty(a, "How many units did we sell today?")
meta = {"queries": [{"sql": "SELECT 1", "table": {"columns": ["x"], "rows": [[1]], "total": 1}}],
        "sources": [], "verified": True, "unsupported": [], "trace_id": "t1", "duration_ms": 1234}
store.add_message(a, "assistant", "Seven units.", meta)
msgs = store.get_messages(a, with_meta=True)
check("meta round-trips", msgs[1]["meta"] == meta and msgs[0]["meta"] is None)
check("plain get_messages has no meta key", "meta" not in store.get_messages(a)[0])
store.add_message(b, "user", "x" * 200)
store.set_title_if_empty(b, "x" * 200)
lst = store.list_sessions()
check("two conversations listed", len(lst) == 2)
check("most recent first", lst[0]["id"] == b)
check("long titles truncated", len(lst[0]["title"]) <= store.TITLE_MAX)
check("n_messages counted", {s["id"]: s["n_messages"] for s in lst}[a] == 2)
store.set_title_if_empty(a, "Another title")
check("title is not overwritten once set", [s for s in store.list_sessions() if s["id"] == a][0]["title"].startswith("How many"))

# 3. rename / delete
check("rename works", store.rename_session(a, "Daily units") is True)
check("rename rejects empty title", store.rename_session(a, "   ") is False)
check("rename unknown id", store.rename_session("nope", "T") is False)
check("renamed title listed", [s for s in store.list_sessions() if s["id"] == a][0]["title"] == "Daily units")
check("delete works", store.delete_session(a) is True)
check("deleted messages gone", store.get_messages(a) == [] and store.get_session(a) is None)
check("delete unknown id", store.delete_session("nope") is False)
check("one conversation left", [s["id"] for s in store.list_sessions()] == [b])

# 4. HTTP routes
try:
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    sid = store.ensure_session()
    store.add_message(sid, "user", "Hello")
    store.add_message(sid, "assistant", "Hi", {"verified": True, "queries": []})
    r = c.get("/api/sessions")
    check("GET /api/sessions", r.status_code == 200 and sid in [s["id"] for s in r.json()["sessions"]])
    r = c.get(f"/api/session/{sid}")
    j = r.json()
    check("GET /api/session/{id} returns messages with meta", j["exists"] and j["messages"][1]["meta"]["verified"] is True)
    check("GET unknown session", c.get("/api/session/zzz").json() == {"exists": False, "messages": []})
    check("PATCH renames", c.patch(f"/api/session/{sid}", json={"title": "Greeting"}).status_code == 200)
    check("PATCH unknown -> 404", c.patch("/api/session/zzz", json={"title": "T"}).status_code == 404)
    check("title visible in list", [s for s in c.get("/api/sessions").json()["sessions"] if s["id"] == sid][0]["title"] == "Greeting")
    check("DELETE removes", c.delete(f"/api/session/{sid}").json() == {"ok": True}
          and sid not in [s["id"] for s in c.get("/api/sessions").json()["sessions"]])
except ImportError as e:
    print("SKIP HTTP routes (" + str(e) + ")")

print()
print("RESULT:", "OK" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
