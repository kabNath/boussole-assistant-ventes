"""Local server of the Boussole app: API + web interface.

Run: python server.py   then open http://localhost:8000
"""
import base64
import json
import os
import queue
import secrets
import threading
import webbrowser
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

import analytics
import chatbot_core as cc
import datasets
import pipeline
import rag
import semantic
import store

app = FastAPI(title="Boussole")
STATIC = Path(__file__).parent / "static"

# One model job at a time: the CPU cannot run two questions in parallel.
MODEL_LOCK = threading.Lock()

# HTTP Basic auth on every route when BOUSSOLE_PASSWORD is set (read at startup; tests may call configure_auth).
AUTH = {"user": "tester", "password": ""}


def configure_auth(user=None, password=None):
    AUTH["user"] = user or os.environ.get("BOUSSOLE_USER") or "tester"
    AUTH["password"] = password if password is not None else os.environ.get("BOUSSOLE_PASSWORD", "")


def _authorized(headers) -> bool:
    raw = dict(headers).get(b"authorization", b"").decode("latin-1")
    scheme, _, token = raw.partition(" ")
    if scheme.lower() != "basic":
        return False
    try:
        user, sep, password = base64.b64decode(token.strip()).decode("utf-8").partition(":")
    except Exception:
        return False
    ok_user = secrets.compare_digest(user.encode("utf-8"), AUTH["user"].encode("utf-8"))
    ok_pass = secrets.compare_digest(password.encode("utf-8"), AUTH["password"].encode("utf-8"))
    return bool(sep) and ok_user and ok_pass


class BasicAuthMiddleware:
    """Pure ASGI middleware (does not buffer the SSE stream). Never logs credentials."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or not AUTH["password"] or _authorized(scope["headers"]):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        resp = Response("Authentication required", status_code=401, headers={"WWW-Authenticate": 'Basic realm="Boussole"'})
        await resp(scope, receive, send)


configure_auth()
app.add_middleware(BasicAuthMiddleware)


class ChatReq(BaseModel):
    message: str
    session_id: Optional[str] = None
    no_cache: bool = False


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


FAVICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
    '<rect width="200" height="200" rx="44" fill="#0c3b3e"/>'
    '<g fill="none" stroke="#12a58c" stroke-width="7">'
    '<circle cx="100" cy="100" r="62"/>'
    '<path d="M100 44v16M100 140v16M44 100h16M140 100h16"/>'
    '</g>'
    '<path d="M100 60l11 29 29 11-29 11-11 29-11-29-29-11 29-11z" fill="#f5b93a"/>'
    '</svg>')


@app.get("/favicon.ico")
@app.get("/favicon.svg")
def favicon():
    """Served so the browser stops asking for one and logging a 404."""
    return Response(content=FAVICON, media_type="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/status")
def status():
    ok, msg = cc.check_ollama()
    info = {"ollama": ok, "message": msg, "model": cc.MODEL, "rag": rag.index_exists(),
            "rows": 0, "date_min": None, "date_max": None,
            "dataset": _active_id(), "dataset_path": cc.DB_PATH}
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
            r = pipeline.respond(req.message, req.session_id, on_event=q.put, no_cache=req.no_cache, lock=MODEL_LOCK)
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



# ---------------------------------------------------------------- datasets --
# Which dataset is active changes every number the application reports, so it
# is explicit, visible in /api/status, and selectable only from the databases
# discovered under the project. An id that discovery did not produce does not
# resolve, which is what closes the door on path traversal.

class DatasetReq(BaseModel):
    id: str


def _active_id() -> str:
    """The active dataset as an id, or the raw path when it is not discoverable."""
    here = Path(cc.DB_PATH).resolve()
    for d in datasets.discover():
        if Path(d.path) == here:
            return d.id
    return cc.DB_PATH


@app.get("/api/datasets")
def list_datasets():
    active = _active_id()
    out = []
    for d in datasets.discover():
        item = d.to_dict()
        item["is_active"] = d.id == active
        out.append(item)
    return {"datasets": out, "active": active}


@app.post("/api/dataset")
def select_dataset(req: DatasetReq):
    try:
        d = datasets.resolve(req.id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    cc.DB_PATH = d.path          # read by cc._connect() on every query
    return {"active": d.id, "dataset": d.to_dict()}


@app.get("/api/schema")
def get_schema():
    try:
        return datasets.schema(cc.DB_PATH)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.get("/api/preview")
def get_preview(limit: int = 20, offset: int = 0):
    try:
        return datasets.preview(cc.DB_PATH, limit, offset)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.get("/api/quality")
def get_quality():
    try:
        return datasets.quality(cc.DB_PATH)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


# --------------------------------------------------------------- analytics --
# Every figure below is computed by the database from the selected dataset.
# The language model is not involved: a KPI an LLM produced is a KPI nobody
# can audit. Each response carries the SQL that produced it, so the interface
# can show the user exactly how a number was obtained.

@app.get("/api/analytics/overview")
def analytics_overview(start: Optional[str] = None, end: Optional[str] = None):
    try:
        data = analytics.overview(cc.DB_PATH, start, end)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    data["dataset"] = _active_id()
    return data


@app.get("/api/analytics/series")
def analytics_series(measure: str = "revenue", grain: str = "month",
                     start: Optional[str] = None, end: Optional[str] = None):
    try:
        return analytics.series(cc.DB_PATH, measure, grain, start, end)
    except analytics.UnknownDimension as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/analytics/by-dimension")
def analytics_by_dimension(dimension: str = "category", measure: str = "revenue",
                           start: Optional[str] = None, end: Optional[str] = None,
                           limit: int = 20):
    try:
        return analytics.by_dimension(cc.DB_PATH, dimension, measure, start, end, limit)
    except analytics.UnknownDimension as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/analytics/options")
def analytics_options():
    """What the interface may offer: dimensions, measures and granularities."""
    return {"dimensions": analytics.DIMENSIONS,
            "measures": {k: v[1] for k, v in analytics.MEASURES.items()},
            "grains": sorted(analytics.GRAINS)}


def warm_up():
    """Loads the chat and embedding models into memory (background, no lock held).

    Refuses to touch Ollama unless check_ollama() passes, so a missing model is
    reported once, clearly, instead of producing an obscure warm-up failure --
    and so nothing can be pulled by accident.
    """
    import time
    ok, msg = cc.check_ollama()
    if not ok:
        print(f"Warm-up skipped -- Ollama is not ready:\n{msg}", flush=True)
        return
    t0 = time.time()
    try:
        cc._client().chat(model=cc.MODEL, messages=[{"role": "user", "content": "hi"}],
                          options={"num_predict": 1}, keep_alive=rag.KEEP_ALIVE)
        rag._embed_texts(["warm-up"])
        print(f"Models warmed up in {time.time() - t0:.1f} s (keep_alive={rag.KEEP_ALIVE}).", flush=True)
    except Exception as e:
        print(f"Warm-up skipped: {type(e).__name__}", flush=True)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    if AUTH["password"]:
        print(f"Password protection enabled (user: {AUTH['user']}).", flush=True)
    else:
        print("No password set: do not expose this server.", flush=True)

    # Report the environment once, at startup, before anything depends on it.
    print(f"Database : {cc.DB_PATH}", flush=True)
    _ok, _msg = cc.check_ollama()
    print(f"Ollama   : {_msg}", flush=True)
    if not _ok:
        print("The server will start, but questions will fail until this is fixed.\n"
              "Run 'python tools/check_environment.py' for the full picture.", flush=True)

    threading.Thread(target=warm_up, daemon=True).start()
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.2, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
