"""Application storage (sessions, messages, traces, feedback) in a SQLite database separate
from the sales database, which stays read-only."""
import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager

APP_DB = os.environ.get("APP_DB", "app.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, created REAL, updated REAL, summary TEXT DEFAULT '', summarized_upto INTEGER DEFAULT 0,
  title TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, created REAL, meta TEXT);
CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS traces (
  id TEXT PRIMARY KEY, session_id TEXT, created REAL, question TEXT, standalone TEXT, intent TEXT,
  answer TEXT, steps TEXT, n_sql INTEGER, n_docs INTEGER, verified INTEGER, unsupported TEXT,
  duration_ms INTEGER, error TEXT, model TEXT, feedback INTEGER, feedback_note TEXT);
CREATE INDEX IF NOT EXISTS idx_trace_session ON traces(session_id, created);
CREATE TABLE IF NOT EXISTS answer_cache (
  key TEXT PRIMARY KEY, payload TEXT, created REAL, hits INTEGER DEFAULT 0);
"""

TITLE_MAX = 60
CACHE_TTL_S = 24 * 3600


def _migrate(con):
    """Adds the columns introduced after the first version of app.db."""
    for table, col, ddl in (("sessions", "title", "TEXT DEFAULT ''"), ("messages", "meta", "TEXT"),
                            ("traces", "cached", "INTEGER DEFAULT 0"), ("traces", "cache_key", "TEXT")):
        cols = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        if col not in cols:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


@contextmanager
def connect():
    con = sqlite3.connect(APP_DB)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        _migrate(con)
        yield con
        con.commit()
    finally:
        con.close()


def new_id() -> str:
    return uuid.uuid4().hex[:16]


# ---- sessions & messages -------------------------------------------------

def ensure_session(session_id=None) -> str:
    with connect() as con:
        if session_id and con.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone():
            return session_id
        sid = session_id or new_id()
        con.execute("INSERT OR IGNORE INTO sessions(id, created, updated) VALUES (?,?,?)", (sid, time.time(), time.time()))
        return sid


def add_message(session_id, role, content, meta=None) -> int:
    """meta: optional JSON-serializable dict (queries, sources, verification...) stored with the message."""
    with connect() as con:
        cur = con.execute("INSERT INTO messages(session_id, role, content, created, meta) VALUES (?,?,?,?,?)",
                          (session_id, role, content, time.time(),
                           json.dumps(meta, ensure_ascii=False) if meta is not None else None))
        con.execute("UPDATE sessions SET updated=? WHERE id=?", (time.time(), session_id))
        return cur.lastrowid


def get_messages(session_id, since_id=0, with_meta=False):
    with connect() as con:
        rows = con.execute(
            "SELECT id, role, content, created, meta FROM messages WHERE session_id=? AND id>? ORDER BY id",
            (session_id, since_id)).fetchall()
    out = []
    for r in rows:
        d = {"id": r["id"], "role": r["role"], "content": r["content"]}
        if with_meta:
            d["created"] = r["created"]
            d["meta"] = json.loads(r["meta"]) if r["meta"] else None
        out.append(d)
    return out


def get_session(session_id):
    with connect() as con:
        r = con.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return dict(r) if r else None


def set_summary(session_id, summary, upto_id):
    with connect() as con:
        con.execute("UPDATE sessions SET summary=?, summarized_upto=? WHERE id=?", (summary, upto_id, session_id))


def clear_session(session_id):
    with connect() as con:
        con.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        con.execute("UPDATE sessions SET summary='', summarized_upto=0 WHERE id=?", (session_id,))


def make_title(text: str) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= TITLE_MAX else t[:TITLE_MAX - 1].rstrip() + "…"


def set_title_if_empty(session_id, text):
    with connect() as con:
        con.execute("UPDATE sessions SET title=? WHERE id=? AND (title IS NULL OR title='')",
                    (make_title(text), session_id))


def rename_session(session_id, title) -> bool:
    title = make_title(title)
    if not title:
        return False
    with connect() as con:
        return con.execute("UPDATE sessions SET title=? WHERE id=?", (title, session_id)).rowcount > 0


def list_sessions(limit=100):
    """Conversations with at least one message, most recently updated first."""
    with connect() as con:
        rows = con.execute(
            """SELECT s.id, s.title, s.created, s.updated, COUNT(m.id) AS n_messages
               FROM sessions s JOIN messages m ON m.session_id = s.id
               GROUP BY s.id ORDER BY s.updated DESC LIMIT ?""", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if not d["title"]:
                first = con.execute("SELECT content FROM messages WHERE session_id=? AND role='user' ORDER BY id LIMIT 1",
                                    (d["id"],)).fetchone()
                d["title"] = make_title(first["content"]) if first else "New conversation"
            out.append(d)
        return out


def delete_session(session_id) -> bool:
    with connect() as con:
        con.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        con.execute("DELETE FROM traces WHERE session_id=?", (session_id,))
        return con.execute("DELETE FROM sessions WHERE id=?", (session_id,)).rowcount > 0


# ---- traces & feedback ---------------------------------------------------

def save_trace(t: dict):
    with connect() as con:
        con.execute(
            """INSERT OR REPLACE INTO traces(id, session_id, created, question, standalone, intent, answer, steps,
               n_sql, n_docs, verified, unsupported, duration_ms, error, model, feedback, feedback_note, cached, cache_key)
               VALUES (:id,:session_id,:created,:question,:standalone,:intent,:answer,:steps,:n_sql,:n_docs,
               :verified,:unsupported,:duration_ms,:error,:model,:feedback,:feedback_note,:cached,:cache_key)""",
            {"cached": 0, "cache_key": None, **t, "steps": json.dumps(t.get("steps", []), ensure_ascii=False),
             "unsupported": json.dumps(t.get("unsupported", []), ensure_ascii=False),
             "feedback": t.get("feedback"), "feedback_note": t.get("feedback_note")})


def set_feedback(trace_id, score: int, note: str = ""):
    with connect() as con:
        cur = con.execute("UPDATE traces SET feedback=?, feedback_note=? WHERE id=?", (score, note, trace_id))
        if cur.rowcount and score == -1:   # a wrong answer must not be served again from the cache
            row = con.execute("SELECT cache_key FROM traces WHERE id=?", (trace_id,)).fetchone()
            if row and row["cache_key"]:
                con.execute("DELETE FROM answer_cache WHERE key=?", (row["cache_key"],))
        return cur.rowcount > 0


# ---- answer cache --------------------------------------------------------

def cache_get(key, ttl=CACHE_TTL_S):
    """Stored public payload for this key, or None (missing or older than ttl seconds)."""
    with connect() as con:
        r = con.execute("SELECT payload, created FROM answer_cache WHERE key=?", (key,)).fetchone()
        if not r:
            return None
        if time.time() - r["created"] > ttl:
            con.execute("DELETE FROM answer_cache WHERE key=?", (key,))
            return None
        con.execute("UPDATE answer_cache SET hits = hits + 1 WHERE key=?", (key,))
        return json.loads(r["payload"])


def cache_put(key, payload: dict):
    with connect() as con:
        con.execute("DELETE FROM answer_cache WHERE created < ?", (time.time() - CACHE_TTL_S,))
        con.execute("INSERT OR REPLACE INTO answer_cache(key, payload, created, hits) VALUES (?,?,?,0)",
                    (key, json.dumps(payload, ensure_ascii=False), time.time()))


def cache_delete(key):
    with connect() as con:
        return con.execute("DELETE FROM answer_cache WHERE key=?", (key,)).rowcount > 0


def list_traces(limit=50, only_bad=False):
    with connect() as con:
        q = "SELECT * FROM traces" + (" WHERE feedback=-1 OR verified=0 OR error IS NOT NULL" if only_bad else "")
        rows = con.execute(q + " ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["steps"] = json.loads(d["steps"] or "[]")
            d["unsupported"] = json.loads(d["unsupported"] or "[]")
            out.append(d)
        return out


def stats():
    with connect() as con:
        r = con.execute("""SELECT COUNT(*) n, AVG(duration_ms) avg_ms,
            SUM(CASE WHEN verified=1 THEN 1 ELSE 0 END) ok,
            SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) errors,
            SUM(CASE WHEN feedback=1 THEN 1 ELSE 0 END) up, SUM(CASE WHEN feedback=-1 THEN 1 ELSE 0 END) down
            FROM traces""").fetchone()
        return dict(r)
