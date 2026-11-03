"""Local server of the Boussole app: API + web interface.

Run: python server.py   then open http://localhost:8000
"""
import json
import os
import queue
import threading
import webbrowser
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

import chatbot_core as cc
import pipeline
import rag
import semantic
import store

app = FastAPI(title="Boussole")
STATIC = Path(__file__).parent / "static"


class ChatReq(BaseModel):
    message: str
    session_id: Optional[str] = None


class FeedbackReq(BaseModel):
    trace_id: str
    score: int                  # 1 = helpful, -1 = wrong or useless
    note: str = ""
    promote_sql: bool = False   # positive feedback: promote the query to a validated example


class RenameReq(BaseModel):
    title: str


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    ok, msg = cc.check_ollama()
    info = {"ollama": ok, "message": msg, "model": cc.MODEL, "rag": rag.index_exists(),
            "rows": 0, "date_min": None, "date_max": None}
    try:
        with cc._connect() as con:
            n, lo, hi = con.execute("SELECT COUNT(*), MIN(order_date), MAX(order_date) FROM sales").fetchone()
        info.update(rows=n, date_min=lo, date_max=hi)
    except Exception as e:
        info["db_error"] = str(e)
    return info


@app.get("/api/kpis")
def kpis():
    """Indicators for the reference day (today, or the last day of the data) + 14 days of history."""
    with cc._connect() as con:
        cols = {r[1] for r in con.execute("PRAGMA table_info(sales)")}
        hi = con.execute("SELECT MAX(order_date) FROM sales").fetchone()[0]
        ref = min(date.today().isoformat(), hi)
        ref_d = date.fromisoformat(ref)
        prev = (ref_d - timedelta(days=1)).isoformat()
        start = (ref_d - timedelta(days=13)).isoformat()

        orders = "COUNT(DISTINCT order_id)" if "order_id" in cols else "COUNT(*)"
        profit = "COALESCE(SUM(profit),0)" if "profit" in cols else "0"
        base = "SUM(unit_price*quantity)" if "unit_price" in cols else "SUM(sales)"   # margin rate base
        q = f"SELECT COALESCE(SUM(sales),0), COALESCE(SUM(quantity),0), {orders}, {profit}, COALESCE({base},0) FROM sales WHERE order_date = ?"
        cur = con.execute(q, (ref,)).fetchone()
        old = con.execute(q, (prev,)).fetchone()

        days = [(ref_d - timedelta(days=13 - i)).isoformat() for i in range(14)]
        daily = {d: (s, u) for d, s, u in con.execute(
            "SELECT order_date, SUM(sales), SUM(quantity) FROM sales WHERE order_date BETWEEN ? AND ? GROUP BY 1",
            (start, ref))}
        series = [round(daily.get(d, (0, 0))[0], 2) for d in days]
        units_series = [daily.get(d, (0, 0))[1] for d in days]
        top = con.execute(
            "SELECT product_name, SUM(quantity) q FROM sales WHERE order_date = ? GROUP BY 1 ORDER BY q DESC LIMIT 1",
            (ref,)).fetchone()

    def card(key, label, i, series_vals=None):
        v, p = float(cur[i]), float(old[i])
        delta = None if p == 0 else round((v - p) / p * 100, 1)
        return {"key": key, "label": label, "value": round(v, 2), "delta": delta, "series": series_vals or []}

    margin = (float(cur[3]) / float(cur[4]) * 100) if float(cur[4]) else 0
    margin_prev = (float(old[3]) / float(old[4]) * 100) if float(old[4]) else 0
    return {
        "ref_date": ref,
        "is_today": ref == date.today().isoformat(),
        "cards": [
            card("revenue", "Revenue", 0, series),
            card("units", "Units sold", 1, units_series),
            card("orders", "Sales" if "order_id" not in cols else "Orders", 2),
            {"key": "margin", "label": "Estimated margin" if "unit_cost" in cols else "Margin", "value": round(margin, 1), "unit": "%",
             "delta": round(margin - margin_prev, 1) if margin_prev else None, "delta_unit": "pt", "series": []},
        ],
        "top_product": {"name": top[0], "qty": top[1]} if top else None,
    }


@app.post("/api/chat")
def chat(req: ChatReq):
    """Streamed answer (Server-Sent Events): progress, then the final result."""
    q: "queue.Queue" = queue.Queue()

    def worker():
        try:
            r = pipeline.respond(req.message, req.session_id, on_event=q.put)
            if r["error"]:
                q.put({"type": "error", "message": r["error"], "session_id": r["session_id"]})
            else:
                q.put({"type": "final", **pipeline.public_payload(r, req.message)})
        except Exception as e:
            q.put({"type": "error", "message": str(e)})
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        while True:
            ev = q.get()
            if ev is None:
                break
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/sessions")
def sessions(limit: int = 100):
    """Conversation list for the sidebar (only conversations that have messages)."""
    return {"sessions": store.list_sessions(limit)}


@app.get("/api/session/{session_id}")
def session(session_id: str):
    s = store.get_session(session_id)
    if not s:
        return {"exists": False, "messages": []}
    return {"exists": True, "id": s["id"], "title": s.get("title") or "", "summary": s["summary"],
            "messages": store.get_messages(session_id, with_meta=True)}


@app.patch("/api/session/{session_id}")
def rename_session(session_id: str, req: RenameReq):
    if not store.rename_session(session_id, req.title):
        raise HTTPException(status_code=404, detail="Unknown conversation or empty title")
    return {"ok": True}


@app.delete("/api/session/{session_id}")
def delete_session(session_id: str):
    return {"ok": store.delete_session(session_id)}


@app.post("/api/feedback")
def feedback(req: FeedbackReq):
    ok = store.set_feedback(req.trace_id, req.score, req.note)
    promoted = False
    if ok and req.score == 1 and req.promote_sql:
        t = next((x for x in store.list_traces(500) if x["id"] == req.trace_id), None)
        sqls = [s["sql"] for s in (t or {}).get("steps", []) if s.get("type") == "sql_start"]
        if t and len(sqls) == 1 and t["verified"]:
            ref, _, _ = cc.reference_date()   # today's date becomes a reusable parameter
            promoted = semantic.add_example(t["standalone"] or t["question"], sqls[-1].replace(ref, "{ref}"))
    return {"ok": ok, "promoted": promoted}


@app.get("/api/traces")
def traces(limit: int = 50, bad: bool = False):
    return {"stats": store.stats(), "traces": store.list_traces(limit, only_bad=bad)}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.2, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
