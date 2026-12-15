"""Isolation gate: no visitor of a shared deployment may reach another's data.

Starts the application in shared mode on a free port against a throwaway
app.db, then acts as two separate browsers and asserts that neither can see,
read, rename, delete or rate anything belonging to the other, and that one
visitor's dataset selection does not change what the other reads.

Exit code 0 when every assertion holds. This is the gate a public deployment
has to pass, so it fails loudly rather than reporting a warning.

    python tools/check_isolation.py
"""
from __future__ import annotations

import http.cookiejar as cookiejar
import json
import os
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


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def visitor():
    jar = cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar)), jar


def call(opener, base, path, data=None, method=None):
    req = urllib.request.Request(
        base + path, method=method,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with opener.open(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, {}


def seed(db_path, rows):
    """Plants one conversation and one trace per owner, as if each had chatted."""
    con = sqlite3.connect(db_path)
    for owner, sid, txt in rows:
        con.execute("INSERT OR REPLACE INTO sessions(id,created,updated,title,owner) VALUES (?,1,2,?,?)",
                    (sid, txt, owner))
        con.execute("INSERT INTO messages(session_id,role,content,created) VALUES (?,'user',?,3)", (sid, txt))
        con.execute("""INSERT OR REPLACE INTO traces(id,session_id,created,question,standalone,intent,answer,
                       steps,n_sql,n_docs,verified,unsupported,duration_ms,error,model,owner)
                       VALUES (?,?,1,?,?,'sql','a','[]',1,0,1,'[]',5,NULL,'m',?)""",
                    ("tr-" + sid, sid, txt, txt, owner))
    con.commit()
    con.close()


def main() -> int:
    if not DEMO.exists():
        print(f"check_isolation: {DEMO} is missing. Run: python tools/make_demo_dataset.py", file=sys.stderr)
        return 2

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    tmp = tempfile.mkdtemp(prefix="boussole-iso-")
    app_db = str(Path(tmp) / "app.db")
    env = {**os.environ, "BOUSSOLE_MODE": "shared", "BOUSSOLE_SECRET": "isolation-check",
           "APP_DB": app_db, "SALES_DB": str(DEMO), "NO_BROWSER": "1"}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "server:app", "--port", str(port),
                             "--log-level", "warning"], cwd=str(ROOT), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    fails: list[str] = []
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(base + "/api/status", timeout=2).read()
                break
            except Exception:
                if proc.poll() is not None:
                    err = (proc.stderr.read() or b"").decode("utf-8", "replace")[-800:]
                    print(f"check_isolation: the server exited at startup\n{err}", file=sys.stderr)
                    return 2
                time.sleep(0.5)
        else:
            print("check_isolation: the server did not answer within 30s", file=sys.stderr)
            return 2

        A, jar_a = visitor()
        B, jar_b = visitor()
        call(A, base, "/api/sessions")          # also creates app.db's schema
        call(B, base, "/api/sessions")
        ca = [c.value for c in jar_a if c.name == "bsl_owner"]
        cb = [c.value for c in jar_b if c.name == "bsl_owner"]
        if not ca or not cb:
            print("check_isolation: no owner cookie was issued in shared mode", file=sys.stderr)
            return 1
        if ca[0] == cb[0]:
            fails.append("the two visitors were given the same owner")
        oa, ob = ca[0].split(".")[0], cb[0].split(".")[0]
        seed(app_db, [(oa, "conv-a", "revenue for A"), (ob, "conv-b", "margin for B")])

        _, la = call(A, base, "/api/sessions")
        _, lb = call(B, base, "/api/sessions")
        ida = {s["id"] for s in la["sessions"]}
        idb = {s["id"] for s in lb["sessions"]}
        if "conv-b" in ida:
            fails.append("A sees B's conversation in the list")
        if "conv-a" in idb:
            fails.append("B sees A's conversation in the list")
        if "conv-a" not in ida:
            fails.append("A cannot see their own conversation")

        if call(A, base, "/api/session/conv-b")[1].get("exists"):
            fails.append("A can read B's conversation by its id")
        if not call(B, base, "/api/session/conv-b")[1].get("exists"):
            fails.append("B cannot read their own conversation")
        if call(A, base, "/api/session/conv-b", {"title": "taken"}, "PATCH")[0] != 404:
            fails.append("A can rename B's conversation")
        if call(A, base, "/api/session/conv-b", method="DELETE")[1].get("ok"):
            fails.append("A can delete B's conversation")
        if not call(B, base, "/api/session/conv-b")[1].get("exists"):
            fails.append("B's conversation was destroyed by A")

        _, ta = call(A, base, "/api/traces")
        if any(t["id"] == "tr-conv-b" for t in ta["traces"]):
            fails.append("A sees B's trace")
        if ta["stats"]["n"] != 1:
            fails.append(f"trace statistics are not scoped (n={ta['stats']['n']}, expected 1)")
        if call(A, base, "/api/feedback", {"trace_id": "tr-conv-b", "score": -1})[1].get("ok"):
            fails.append("A can rate B's trace")

        _, ds = call(A, base, "/api/datasets")
        ids = [d["id"] for d in ds["datasets"]]
        if len(ids) >= 2:
            other = next(i for i in ids if i != ds["active"])
            call(A, base, "/api/dataset", {"id": other})
            if call(B, base, "/api/status")[1]["dataset"] == other:
                fails.append("A's dataset selection changed what B reads")
            if call(A, base, "/api/status")[1]["dataset"] != other:
                fails.append("A's own dataset selection did not take effect")
        else:
            print(f"check_isolation: only one dataset found ({ids}); "
                  "the per-visitor dataset assertion was skipped", file=sys.stderr)

        req = urllib.request.Request(base + "/api/sessions", headers={"Cookie": f"bsl_owner={oa}.deadbeef"})
        with urllib.request.urlopen(req, timeout=30) as r:
            forged = json.loads(r.read())
        if any(s["id"] == "conv-a" for s in forged["sessions"]):
            fails.append("a cookie with an invalid signature reached A's conversations")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    if fails:
        print("check_isolation: FAILED", file=sys.stderr)
        for f in fails:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("check_isolation: every isolation assertion holds (shared mode)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
