"""Server-side conversation memory:
- resolves follow-ups ("and yesterday?", "what about that region?") into a standalone question;
- recursive summary of long conversations;
- short window of recent messages + summary handed to the agent."""
import re

import rag
import store

RECENT_WINDOW = 6          # recent messages kept as is
SUMMARIZE_AFTER = 12       # beyond this many unsummarized messages, summarize
MAX_SUMMARY_LINES = 8

_FOLLOWUP = re.compile(
    r"^\s*(and |then |also |same |ok |okay |what about |how about |now )|"
    r"\b(that|this|those|these|it|them|the same|there|that one|this one|that product|this region|"
    r"this category|this customer|this segment)\b|^\s*\w{0,25}\s*\?\s*$", re.I)


def looks_like_followup(question: str, has_history: bool) -> bool:
    if not has_history:
        return False
    q = question.strip()
    return len(q.split()) <= 6 or bool(_FOLLOWUP.search(q))


def _chat(client, model, messages):
    resp = client.chat(model=model, messages=messages, options={"temperature": 0, "num_ctx": 4096},
                       keep_alive=rag.KEEP_ALIVE)
    return (resp.message.content or "").strip()


def rewrite_standalone(client, model, recent, question: str, summary: str = "") -> str:
    """Rewrites the question as a standalone question if it depends on context. Otherwise returns it unchanged."""
    if not looks_like_followup(question, bool(recent or summary)):
        return question
    hist = "\n".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:400]}" for m in recent)
    prompt = (
        "You rewrite a user's last question so that it can be understood on its own, without the context.\n"
        "Replace pronouns and references (\"and yesterday?\", \"for that region\") with what they refer to in the exchange.\n"
        "Keep the language, the intent and the previous filters if they are implicit (same product, same period).\n"
        "If the question is already standalone, return it word for word.\n"
        "Answer ONLY with the rewritten question, no explanation.\n\n"
        + (f"Conversation summary:\n{summary}\n\n" if summary else "")
        + f"Recent exchange:\n{hist}\n\nLast question: {question}"
    )
    try:
        out = _chat(client, model, [{"role": "user", "content": prompt}])
        out = out.strip().strip('"').splitlines()[0].strip() if out else ""
        if 3 <= len(out) <= 400:
            return out
    except Exception:
        pass
    return question


def maybe_summarize(client, model, session_id: str):
    """Recursive summary: merges the old summary and the older messages, keeps the recent ones intact."""
    s = store.get_session(session_id)
    if not s:
        return
    msgs = store.get_messages(session_id, since_id=s["summarized_upto"])
    if len(msgs) < SUMMARIZE_AFTER:
        return
    old = msgs[:-RECENT_WINDOW]          # the recent window stays in the conversation as it is
    text = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in old)
    prompt = (
        f"Update the summary of a conversation between a salesperson and a sales analysis assistant.\n"
        f"Keep the facts useful for what follows: products, periods, regions or customers mentioned, key figures given, "
        f"preferences expressed. At most {MAX_SUMMARY_LINES} lines, one piece of information per line, no commentary.\n\n"
        f"Previous summary:\n{s['summary'] or '(empty)'}\n\nNew exchanges:\n{text}"
    )
    try:
        new = _chat(client, model, [{"role": "user", "content": prompt}])
        if new:
            store.set_summary(session_id, "\n".join(new.splitlines()[:MAX_SUMMARY_LINES]), old[-1]["id"])
    except Exception:
        pass


def context(session_id: str):
    """(summary, recent messages) to give to the agent."""
    s = store.get_session(session_id)
    if not s:
        return "", []
    msgs = store.get_messages(session_id, since_id=s["summarized_upto"])
    return s["summary"] or "", msgs[-RECENT_WINDOW:]
