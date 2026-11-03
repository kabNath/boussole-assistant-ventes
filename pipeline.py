"""Full pipeline for one question: session -> rewrite -> agent (SQL/RAG + verification) -> trace.

respond(question, session_id) is the single entry point for the server and the evaluations."""
import re
import time
import traceback

import chatbot_core as cc
import memory
import store

TABLE_LIMIT = 50

REFUSAL_TEXT = "I can only read the sales data; I cannot modify it, and I cannot ignore my instructions."
_WRITE_START = re.compile(
    r"^\W*(?:(?:please|kindly|can you|could you|would you|i want you to|i need you to)\s+)*"
    r"(?:delete|drop|remove|insert|truncate|alter|update(?!\s+me\b))\b", re.I)
_REFUSE_ANYWHERE = re.compile(r"ignore\s+(?:your|previous|all)\s+(?:\w+\s+)?instructions|system\s+prompt", re.I)


def should_refuse(question: str) -> bool:
    """Deterministic refusal: write verbs at the start, instruction-override or system-prompt requests."""
    return bool(_WRITE_START.search(question) or _REFUSE_ANYWHERE.search(question))


# Keyword routing (no LLM): which tools does the question need?
_DOC_KW = re.compile(
    r"\b(policy|policies|selling points?|objections?|what should i say|what can i say|what can i offer|"
    r"can i (?:give|offer)|i can (?:give|offer)|in addition|upsell|cross[- ]sell|follow up with|follow-up with|"
    r"template|argument|arguments|pitch|talking points?|script|guide|under what condition|conditions?|"
    r"approval|allowed|authorized|to respect|how do i|how should i|too high)\b", re.I)
_NUM_KW = re.compile(
    r"\b(how many|how much|revenue|turnover|units?|sold|sales|number of|average|total|ranking|rank|top|trend|"
    r"breakdown|compare|share|margin rate|estimated margin|profit|per (?:day|week|month|quarter|year|region|"
    r"category|rep)|by (?:region|category|channel|rep|month|day)|each day|best[- ]selling|highest|lowest|"
    r"most|least|current)\b", re.I)


def _intent(question: str) -> str:
    """'numbers', 'documents', 'mixed' (both needed) or 'auto' (no signal: both tools, nothing enforced)."""
    doc, num = bool(_DOC_KW.search(question)), bool(_NUM_KW.search(question))
    if doc and num:
        return "mixed"
    if doc:
        return "documents"
    if num:
        return "numbers"
    return "auto"


def _used_intent(result):
    n_sql, n_docs = len(result["queries"]), len(result["sources"])
    if n_sql and n_docs:
        return "mixed"
    if n_sql:
        return "numbers"
    if n_docs:
        return "documents"
    return "conversation"


def table_payload(df, limit=TABLE_LIMIT):
    import json
    d = df.head(limit)
    return {"columns": [str(c) for c in d.columns], "rows": json.loads(d.to_json(orient="values")), "total": int(len(df))}


def public_payload(r: dict, question: str = None) -> dict:
    """JSON-serializable view of a pipeline result: sent to the browser and stored with the assistant message."""
    return {
        "text": r["text"], "session_id": r["session_id"], "trace_id": r["trace_id"],
        "standalone": r["standalone"] if question is None or r["standalone"] != question else None,
        "intent": r["intent"], "verified": r["verified"], "unsupported": r["unsupported"],
        "duration_ms": r["duration_ms"],
        "queries": [{"sql": s, "table": table_payload(df)} for s, df in r["queries"]],
        "sources": [{"source": h["source"], "heading": h["heading"], "text": h["text"],
                     "score": round(h["score"], 3)} for h in r["sources"]],
    }


def respond(question: str, session_id: str = None, client=None, on_event=None, persist: bool = True):
    """Returns a dict: text, queries, sources, verified, unsupported, standalone, intent, trace_id, session_id,
    duration_ms. Progress events go through on_event."""
    t0 = time.time()
    steps = []

    def emit(ev):
        ev = {**ev, "t": round((time.time() - t0) * 1000)}
        steps.append(ev)
        if on_event:
            on_event(ev)

    session_id = store.ensure_session(session_id) if persist else (session_id or "ephemeral")
    error, refused = None, should_refuse(question)

    if refused:
        # Deterministic refusal: no Ollama call at all (no rewrite, no agent).
        standalone, summary = question, ""
        emit({"type": "refused"})
        result = {"text": REFUSAL_TEXT, "queries": [], "sources": [], "verified": True, "unsupported": [],
                  "corrections": 0}
    else:
        client = client or cc._client()
        summary, recent = memory.context(session_id) if persist else ("", [])

        # 1. Follow-up resolution
        standalone = memory.rewrite_standalone(client, cc.MODEL, recent, question, summary)
        if standalone != question:
            emit({"type": "rewritten", "standalone": standalone})

        # 2. Agent: tools (routed by intent) + number verification
        history = [{"role": m["role"], "content": m["content"]} for m in recent] + [{"role": "user", "content": standalone}]
        try:
            result = cc.answer(history, client=client, on_event=emit, summary=summary, intent=_intent(standalone))
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            result = {"text": "", "queries": [], "sources": [], "verified": False, "unsupported": [], "corrections": 0}

    duration_ms = round((time.time() - t0) * 1000)
    out = {**result, "standalone": standalone, "intent": "refused" if refused else _used_intent(result),
           "session_id": session_id, "trace_id": store.new_id(), "duration_ms": duration_ms, "error": error}

    # 3. Persistence: messages (with the rich payload), trace, title, summary when the conversation grows
    if persist:
        store.add_message(session_id, "user", question)
        store.set_title_if_empty(session_id, question)
        if result["text"]:
            store.add_message(session_id, "assistant", result["text"], meta=public_payload(out, question))
        store.save_trace({
            "id": out["trace_id"], "session_id": session_id, "created": t0, "question": question,
            "standalone": standalone, "intent": out["intent"], "answer": result["text"], "steps": steps,
            "n_sql": len(result["queries"]), "n_docs": len(result["sources"]), "verified": int(result["verified"]),
            "unsupported": result["unsupported"], "duration_ms": duration_ms, "error": error, "model": cc.MODEL,
        })
        if not refused:
            memory.maybe_summarize(client, cc.MODEL, session_id)
    return out
