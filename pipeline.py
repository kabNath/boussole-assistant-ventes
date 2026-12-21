"""Full pipeline for one question: session -> rewrite -> agent (SQL/RAG + verification) -> trace.

respond(question, session_id) is the single entry point for the server and the evaluations."""
import hashlib
import re
import time
import traceback
from pathlib import Path

import chatbot_core as cc
import memory
import rag
import semantic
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


def independent_parts(question):
    """Split explicit, independent requests only. Leave dependent mixed questions together."""
    chunks = re.split(r"(?<=[?.!;])\s+(?:also\b[ ,]*|separately\b[ ,]*|in addition,?\s+)",
                      question.strip(), flags=re.I)
    if len(chunks) != 2 or any(not x or should_refuse(x) for x in chunks):
        return None
    types = [_intent(x) for x in chunks]
    if set(types) != {"documents", "numbers"}:
        return None
    if re.search(r"\b(it|that amount|these|those|them|their|above result|same|that region|this customer|that customer|based on|using (?:this|that)|apply (?:this|the|that))\b", chunks[1], re.I):
        return None
    return list(zip(types, chunks, strict=True))


def scoped_answer(history, client, emit, summary):
    q = history[-1]["content"]
    parts = independent_parts(q) if len(history) == 1 and not summary else None
    if not parts:
        return cc.answer(history, client=client, on_event=emit, summary=summary, intent=_intent(q))

    failed = {"text": "I could not verify both parts of this request. Please ask them separately.",
              "queries": [], "sources": [], "verified": False, "unsupported": [], "corrections": 0}
    if not rag.index_exists():
        return failed
    answers = []
    for intent, clause in parts:
        part = cc.answer([{"role": "user", "content": clause}], client=client, on_event=emit,
                         intent=intent, independent=True)
        if not part["verified"] or not part["text"].strip() or part["unsupported"]:
            return failed
        if intent == "numbers":
            if not part["queries"] or part["sources"]:
                return failed
        else:
            if part["queries"] or not part["sources"]:
                return failed
            cited = [s for s in part["sources"] if s["source"].lower() in part["text"].lower()]
            if not cited:
                return failed
            # Keep policy percentages grounded even when the shared verifier ignores small integers.
            def percentages(text):
                return {float(x.replace(",", ".")) for x in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", text)}
            evidence = "\n".join(s["text"] for s in cited)
            customer = re.search(r"\b(new|returning) customers?\b", clause, re.I)
            if customer and re.search(r"\b(?:maximum|limit|cap)\b", clause, re.I) and "discount" in clause.lower():
                relevant = [line for line in evidence.splitlines()
                            if re.search(r"\b" + customer.group(1) + r" customers?\b", line, re.I)]
                if not relevant or not percentages(part["text"]):
                    return failed
                evidence = "\n".join(relevant)
            if not percentages(part["text"]) <= percentages(evidence):
                return failed
        answers.append(part)
    return {"text": "\n\n".join(a["text"] for a in answers),
            "queries": [x for a in answers for x in a["queries"]],
            "sources": [x for a in answers for x in a["sources"]],
            "verified": True, "unsupported": [], "corrections": sum(a["corrections"] for a in answers)}


def _used_intent(result):
    n_sql, n_docs = len(result["queries"]), len(result["sources"])
    if n_sql and n_docs:
        return "mixed"
    if n_sql:
        return "numbers"
    if n_docs:
        return "documents"
    return "conversation"


def normalize_question(q: str) -> str:
    q = re.sub(r"\s+", " ", q.strip().lower())
    return re.sub(r"[\s?.!]+$", "", q)


def _mtime(path) -> int:
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return 0


def cache_key(question: str) -> str:
    """Any change to the question, model, reference date, data, semantic layer or documents gives a new key."""
    # The dataset is part of the key: the same question against two datasets has
    # two different answers, and in shared mode they belong to two visitors.
    db = cc.active_db()
    parts = ["scoped-mixed-v2-business-corpus", rag.COLLECTION, normalize_question(question), cc.MODEL, cc.reference_date()[0], db, str(_mtime(db)),
             str(_mtime(semantic.SEM_DIR / "metrics.json")), str(_mtime(semantic.SEM_DIR / "examples.json"))]
    docs = Path(rag.DOCS_DIR)
    parts += [f"{f.name}:{_mtime(f)}" for f in sorted(docs.rglob("*")) if f.is_file()] if docs.exists() else []
    return hashlib.sha256("".join(parts).encode("utf-8")).hexdigest()


def table_payload(df, limit=TABLE_LIMIT):
    import json
    d = df.head(limit)
    return {"columns": [str(c) for c in d.columns], "rows": json.loads(d.to_json(orient="values")), "total": int(len(df))}


def public_payload(r: dict, question: str = None) -> dict:
    """JSON-serializable view of a pipeline result: sent to the browser and stored with the assistant message."""
    if r.get("_public"):   # answer served from the cache: the stored payload, with this request's identifiers
        return {**r["_public"], "session_id": r["session_id"], "trace_id": r["trace_id"],
                "duration_ms": r["duration_ms"], "cached": True, "standalone": None}
    return {
        "text": r["text"], "session_id": r["session_id"], "trace_id": r["trace_id"],
        "standalone": r["standalone"] if question is None or r["standalone"] != question else None,
        "intent": r["intent"], "verified": r["verified"], "unsupported": r["unsupported"],
        "duration_ms": r["duration_ms"], "cached": False,
        "queries": [{"sql": s, "table": table_payload(df)} for s, df in r["queries"]],
        "sources": [{"source": h["source"], "heading": h["heading"], "text": h["text"],
                     "score": round(h["score"], 3)} for h in r["sources"]],
    }


def respond(question: str, session_id: str = None, client=None, on_event=None, persist: bool = True,
            no_cache: bool = False, lock=None, owner=None):
    """Returns a dict: text, queries, sources, verified, unsupported, standalone, intent, trace_id, session_id,
    duration_ms, cached. Progress events go through on_event.

    Cache: only a question with no conversation history; no_cache bypasses it (reads and writes).
    lock: when given, model work runs one question at a time (a "queued" event is emitted while waiting);
    refusals and cached answers never wait for it."""
    t0 = time.time()
    steps = []

    def emit(ev):
        ev = {**ev, "t": round((time.time() - t0) * 1000)}
        steps.append(ev)
        if on_event:
            on_event(ev)

    session_id = store.ensure_session(session_id, owner=owner) if persist else (session_id or "ephemeral")
    error, refused = None, should_refuse(question)
    key, hit, held = None, None, False

    try:
        if refused:
            # Deterministic refusal: no Ollama call at all (no rewrite, no agent).
            standalone, summary = question, ""
            emit({"type": "refused"})
            result = {"text": REFUSAL_TEXT, "queries": [], "sources": [], "verified": True, "unsupported": [],
                      "corrections": 0}
        else:
            summary, recent = memory.context(session_id) if persist else ("", [])
            if not no_cache and not recent and not summary:   # a follow-up depends on its context: never cached
                key = cache_key(question)
                hit = store.cache_get(key)
            if hit:
                standalone = question
                emit({"type": "cached"})
                result = {"text": hit["text"], "queries": [(q["sql"], None) for q in hit["queries"]],
                          "sources": hit["sources"], "verified": True, "unsupported": [], "corrections": 0,
                          "_public": hit}
            else:
                if lock is not None:   # one model job at a time on this machine
                    if not lock.acquire(blocking=False):
                        emit({"type": "queued"})
                        lock.acquire()
                    held = True
                    t0 = time.time()
                client = client or cc._client()

                # 1. Follow-up resolution
                standalone = memory.rewrite_standalone(client, cc.MODEL, recent, question, summary)
                if standalone != question:
                    emit({"type": "rewritten", "standalone": standalone})

                # 2. Agent: tools (routed by intent) + number verification
                history = [{"role": m["role"], "content": m["content"]} for m in recent] + [{"role": "user", "content": standalone}]
                try:
                    result = scoped_answer(history, client, emit, summary)
                except Exception as e:
                    error = f"{type(e).__name__}: {e}"
                    traceback.print_exc()
                    result = {"text": "", "queries": [], "sources": [], "verified": False, "unsupported": [], "corrections": 0}

        duration_ms = round((time.time() - t0) * 1000)
        intent = "refused" if refused else (hit["intent"] if hit else _used_intent(result))
        out = {**result, "standalone": standalone, "intent": intent,
               "session_id": session_id, "trace_id": store.new_id(), "duration_ms": duration_ms, "error": error}

        stored = False
        if key and not hit and not error and result["verified"] and result["text"]:
            store.cache_put(key, public_payload(out, question))
            stored = True

        # 3. Persistence: messages (with the rich payload), trace, title, summary when the conversation grows
        if persist:
            store.add_message(session_id, "user", question)
            store.set_title_if_empty(session_id, question)
            if result["text"]:
                store.add_message(session_id, "assistant", result["text"], meta=public_payload(out, question))
            store.save_trace({
                "id": out["trace_id"], "session_id": session_id, "owner": owner, "created": t0, "question": question,
                "standalone": standalone, "intent": out["intent"], "answer": result["text"], "steps": steps,
                "n_sql": len(result["queries"]), "n_docs": len(result["sources"]), "verified": int(result["verified"]),
                "unsupported": result["unsupported"], "duration_ms": duration_ms, "error": error, "model": cc.MODEL,
                "cached": int(bool(hit)), "cache_key": key if (hit or stored) else None,
            })
            if not refused and not hit:
                memory.maybe_summarize(client, cc.MODEL, session_id)
        return out
    finally:
        if held:
            lock.release()
