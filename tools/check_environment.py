"""One command that says whether this machine can run Boussole, and what is missing.

    python tools/check_environment.py
    python tools/check_environment.py --db demo/demo_sales.db

Checks, in the order in which they break things:
  1. Python packages the application imports.
  2. The sales database: present, readable, and what period it covers.
  3. Ollama: reachable, and both the chat and the embedding model installed.
  4. The RAG index.
  5. The evaluation case files.

Nothing is installed and nothing is downloaded. Every failure prints the exact
command that fixes it, and the exit code is non-zero so CI can use it.
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OK, BAD, WARN = "  OK  ", " FAIL ", " WARN "
problems: list[str] = []


def line(status: str, label: str, detail: str = "") -> None:
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))


def fail(label: str, detail: str, fix: str) -> None:
    line(BAD, label, detail)
    print(f"         fix: {fix}")
    problems.append(label)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", help="override SALES_DB for this check")
    a = ap.parse_args()
    if a.db:
        os.environ["SALES_DB"] = a.db
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    print(f"Boussole environment check — {ROOT}\n")

    # 1. packages
    for mod, pkg in [("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("pandas", "pandas"),
                     ("numpy", "numpy"), ("ollama", "ollama"), ("chromadb", "chromadb")]:
        try:
            __import__(mod)
            line(OK, f"package {mod}")
        except ImportError:
            fail(f"package {mod}", "not importable", f"pip install {pkg}")

    # 2. database
    try:
        import chatbot_core as cc
        db = Path(cc.DB_PATH)
        if not db.exists():
            fail("database", f"{cc.DB_PATH} does not exist",
                 "python load_data.py sales_data.csv --db sales.db")
        else:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            n, lo, hi = con.execute(
                "SELECT COUNT(*), MIN(order_date), MAX(order_date) FROM sales").fetchone()
            con.close()
            line(OK, "database", f"{cc.DB_PATH} — {n} rows, {lo} to {hi}")
    except Exception as e:
        fail("database", f"{type(e).__name__}: {e}", "check SALES_DB and the sales table")
        return finish()

    # 3. Ollama
    ok, msg = cc.check_ollama()
    if ok:
        line(OK, "Ollama", msg)
    else:
        line(BAD, "Ollama", "")
        for detail_line in msg.splitlines():          # not `line`: that is this module's printer
            print(f"         {detail_line}")
        problems.append("Ollama")

    # 4. RAG index
    try:
        import rag
        if rag.index_exists():
            line(OK, "RAG index", f"collection in {rag.CHROMA_DIR}"
                 if hasattr(rag, "CHROMA_DIR") else "present")
        else:
            fail("RAG index", "no index built", "python ingest_docs.py")
    except Exception as e:
        fail("RAG index", f"{type(e).__name__}: {e}", "python ingest_docs.py")

    # 5. evaluation sets
    import json
    for name in ("cases.json", "cases_heldout.json", "cases_heldout2.json"):
        p = ROOT / "evals" / name
        if not p.exists():
            line(WARN, f"evals/{name}", "absent")
            continue
        try:
            cases = json.loads(p.read_text(encoding="utf-8"))
            line(OK, f"evals/{name}", f"{len(cases)} cases")
        except Exception as e:
            fail(f"evals/{name}", f"unreadable ({type(e).__name__})", "check the JSON")

    return finish()


def finish() -> int:
    print()
    if problems:
        print(f"{len(problems)} problem(s): {', '.join(problems)}")
        print("Boussole will not work correctly until these are resolved.")
        return 1
    print("Everything required is present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
