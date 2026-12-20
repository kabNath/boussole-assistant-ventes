"""100 % local agent: Ollama model + two tools, with number verification.

- run_sql     : read-only SQL queries on the sales database (figures, rankings)
- search_docs : RAG search in the sales documents (policies, category sheets, guides)
"""
import json
import contextvars
import os
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import date

import pandas as pd

import rag
import semantic
import timewindow
import verify

def _default_db() -> str:
    """Which database to read when SALES_DB says nothing.

    `sales.db` was the default because it was the file the evaluation
    baselines were measured on. It is no longer shipped -- the dataset it was
    built from states no licence, so this project cannot redistribute it (see
    docs/DATA_AND_PRIVACY.md) -- and a fresh clone would otherwise point at a
    file that is not there. It is still preferred when a local copy exists, so
    an existing working tree keeps behaving as it did; otherwise the synthetic
    demo database is used, which `boussole demo` builds and which the public
    measurements were taken on.
    """
    for candidate in ("sales.db", os.path.join("demo", "demo_sales.db")):
        if os.path.exists(candidate):
            return candidate
    return "sales.db"


DB_PATH = os.environ.get("SALES_DB") or _default_db()

# Which database a query reads is per-request, not per-process. A shared
# deployment lets each visitor pick their own dataset, and assigning to the
# module-level DB_PATH would change the database under every request already
# in flight. A ContextVar is scoped to the asyncio task or the thread serving
# one request, so a selection cannot leak out of it.
_db_override: "contextvars.ContextVar[str | None]" = contextvars.ContextVar("boussole_db", default=None)


def active_db() -> str:
    """The database this request must read: the per-request one, else DB_PATH."""
    return _db_override.get() or DB_PATH


def use_db(path: str | None):
    """Binds a database for the current request. Returns the token to reset with."""
    return _db_override.set(str(path) if path else None)


def reset_db(token) -> None:
    _db_override.reset(token)
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
# Default corrected 2026-12-15: it was qwen2.5:14b, which is not installed on the
# reference machine and which no measurement in this repository used. The published
# 14/16 baseline on evals/cases_heldout2.json is a qwen2.5:7b result, so the default
# now matches the baseline. Override with OLLAMA_MODEL; nothing is downloaded
# automatically -- an absent model is reported, not fetched.
MAX_ROWS = 200
MAX_STEPS = 6
MAX_CORRECTIONS = 1       # regenerations allowed when a number is not supported

TIME_CAP_S = float(os.environ.get("QUESTION_TIMEOUT_S", "240"))   # wall-clock cap per question
NUM_PREDICT = 700
MAX_NUDGES = 2            # corrective user messages per question (no tool used, missing tool, unfinished text)

NUDGE_TEXT = ("Use a tool first (run_sql for figures, search_docs for rules and documents) "
              "to get the information, then answer.")
VERIFY_RETRY_PREFIX = "These numbers in your answer do not appear in any query result: "
NUDGE_MISSING_SQL = ("You have not run any SQL query yet. Call run_sql now to get the figures, "
                     "then give the final answer covering both parts of the question.")
NUDGE_MISSING_DOCS = ("You have not searched the documents yet. Call search_docs now to get the rule, "
                      "then give the final answer covering both parts of the question.")
NUDGE_UNFINISHED = ("Do not announce what you will do: call the tool now (run_sql or search_docs), "
                    "then give the final answer.")
NO_PERIOD_TEXT = "The question gives no period: remove the date filter and use all the data."
TIMEOUT_TEXT = ("I ran out of time (limit: %d s) before finishing this question. "
                "Please try a shorter or more specific question.")
NUDGE_MARGIN_AMOUNT = ("'Estimated margin' is an amount: use ROUND(SUM(profit),2). "
                       "Use the rate formula only if the question asks for a rate or percentage.")
NUDGE_MARGIN_RATE = ("The question asks for a margin rate: use ROUND(SUM(profit)*100.0/SUM(unit_price*quantity),1), "
                     "not a plain SUM(profit).")
NUDGE_TEXTS = (NUDGE_TEXT, NUDGE_MISSING_SQL, NUDGE_MISSING_DOCS, NUDGE_UNFINISHED,
               NUDGE_MARGIN_AMOUNT, NUDGE_MARGIN_RATE)


def is_nudge(content: str) -> bool:
    """True for the corrective user messages added by the agent loop (not real questions)."""
    return content in NUDGE_TEXTS or content.startswith(VERIFY_RETRY_PREFIX)


BLOCKED = re.compile(r"\b(attach|detach|pragma|load_extension)\b", re.I)
UNFINISHED = re.compile(r"\b(I will|I'll|let me(?! know)|now I)\b.*\b(run|execute|query|search|check)\b", re.I | re.S)
DIALECT_HINTS = [
    (re.compile(r"%Q|\bQUARTER\s*\(", re.I),
     "SQLite has no %Q or QUARTER(). Quarter = (CAST(strftime('%m', order_date) AS INTEGER)+2)/3."),
    (re.compile(r"\bDATE_TRUNC\b", re.I),
     "SQLite has no DATE_TRUNC. Month = strftime('%Y-%m', order_date); start of month = date(order_date,'start of month')."),
    (re.compile(r"\bEXTRACT\s*\(", re.I),
     "SQLite has no EXTRACT(). Use CAST(strftime('%Y', order_date) AS INTEGER) ('%m' for month, '%d' for day)."),
]
_WHERE = re.compile(r"\bwhere\b(.*?)(?=\bgroup\s+by\b|\border\s+by\b|\bhaving\b|\blimit\b|\bunion\b|$)", re.I | re.S)


_RATE_DIVISION = re.compile(r"/\s*(?:NULLIF\s*\(\s*)?SUM\s*\(\s*unit_price\s*\*\s*quantity\s*\)", re.I)


def margin_guard(question: str, sql: str):
    """Corrective text when the SQL contradicts the question about margin (amount vs rate), else None."""
    asks_rate = bool(semantic.RATE_WORDS.search(question.lower()))
    divides = bool(_RATE_DIVISION.search(sql))
    if divides and not asks_rate:
        return NUDGE_MARGIN_AMOUNT
    if asks_rate and semantic.MARGIN_WORDS.search(question.lower()) and "profit" in sql.lower() and "/" not in sql:
        return NUDGE_MARGIN_RATE
    return None


def filters_on_date(sql: str) -> bool:
    """True if a WHERE clause of the query filters on order_date."""
    return any("order_date" in m.group(1).lower() for m in _WHERE.finditer(sql))

SQL_TOOL = {
    "type": "function",
    "function": {
        "name": "run_sql",
        "description": (
            "Runs ONE read-only SQLite query (SELECT or WITH) on the sales table "
            f"and returns the result as CSV (max {MAX_ROWS} rows). Use it for any FIGURE or ranking "
            "(sales, quantities, margins, best-selling products). Use aggregations "
            "(SUM, COUNT, GROUP BY, ORDER BY, LIMIT)."
        ),
        "parameters": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "A single SQLite query"}},
            "required": ["sql"],
        },
    },
}

DOCS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": (
            "Searches the internal sales documents (discount policy, sales guide, category sheets, "
            "objection handling, email templates). Use it for rules, sales arguments and advice, "
            "never for sales figures."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Question or keywords to look up"}},
            "required": ["query"],
        },
    },
}


def _tools(intent: str = "auto"):
    """Tools offered to the model: documents -> search_docs only, numbers -> run_sql only, otherwise both."""
    docs_ok = rag.index_exists()
    if intent == "documents" and docs_ok:
        return [DOCS_TOOL]
    if intent == "numbers":
        return [SQL_TOOL]
    return [SQL_TOOL] + ([DOCS_TOOL] if docs_ok else [])


@contextmanager
def _connect():
    # Read-only: no write is possible, whatever the model generates.
    # SQLite's own context manager does not close the connection.
    with closing(sqlite3.connect(f"file:{active_db()}?mode=ro", uri=True)) as con:
        con.execute("PRAGMA query_only = ON")
        yield con


def run_query(sql: str):
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        raise ValueError("One query at a time.")
    if not re.match(r"^(select|with)\b", s, re.I):
        raise ValueError("Only SELECT / WITH queries are allowed.")
    if BLOCKED.search(s):
        raise ValueError("Keyword not allowed.")
    for rx, hint in DIALECT_HINTS:
        if rx.search(s):
            raise ValueError(hint)
    with _connect() as con:
        df = pd.read_sql_query(s, con)
    return df.head(MAX_ROWS), len(df) > MAX_ROWS


def _client():
    from ollama import Client
    return Client(host=OLLAMA_HOST, timeout=TIME_CAP_S)


def installed_models():
    """Model names Ollama reports, or an exception if the server is unreachable."""
    listing = _client().list()
    return [getattr(m, "model", None) or m.get("model", "") for m in listing.models]


def _present(wanted, names):
    """A bare name matches any tag of it: 'qwen2.5' matches 'qwen2.5:7b'."""
    return any(n == wanted or (":" not in wanted and n.startswith(wanted + ":"))
               for n in names)


def check_ollama():
    """Returns (ok, message): is the server reachable, with both models present?

    Checks the embedding model as well as the chat model: a missing embedding
    model leaves the chat model working and silently breaks every RAG answer,
    which is harder to diagnose than an outright failure.

    Never downloads anything. A model that is absent is named in the message
    together with the exact pull command, so the operator decides whether to
    spend the bandwidth and the disk.
    """
    try:
        names = installed_models()
    except ImportError as e:
        # A missing client library is not an unreachable server; saying so sends
        # the operator to restart a service that was never the problem.
        return False, (f"The Python package 'ollama' is not installed ({e}). "
                       f"Run: pip install ollama")
    except Exception as e:
        return False, (f"Ollama is unreachable at {OLLAMA_HOST} ({type(e).__name__}: {e}). "
                       f"Start it with 'ollama serve', or set OLLAMA_HOST.")

    missing = []
    if not _present(MODEL, names):
        missing.append((MODEL, "chat model (OLLAMA_MODEL)"))
    if not _present(rag.EMBED_MODEL, names):
        missing.append((rag.EMBED_MODEL, "embedding model (OLLAMA_EMBED_MODEL)"))

    if missing:
        lines = [f"{len(missing)} model(s) missing from Ollama at {OLLAMA_HOST}:"]
        for name, role in missing:
            lines.append(f"  - {name} ({role}) -> ollama pull {name}")
        lines.append(f"Installed: {', '.join(sorted(names)) if names else '(none)'}")
        lines.append("Nothing is downloaded automatically.")
        return False, "\n".join(lines)

    return True, f"ok (chat {MODEL}, embeddings {rag.EMBED_MODEL})"


def reference_date():
    """Reference date: today, or the last day of the data if the data stops before today."""
    with _connect() as con:
        hi = con.execute("SELECT MAX(order_date) FROM sales").fetchone()[0]
    today = date.today().isoformat()
    return (today if hi >= today else hi), hi, today


def build_system_prompt(question: str = "", summary: str = "") -> str:
    with _connect() as con:
        cols = con.execute("PRAGMA table_info(sales)").fetchall()
        lo, hi = con.execute("SELECT MIN(order_date), MAX(order_date) FROM sales").fetchone()
        n = con.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
        samples = {}
        for c in ("region", "segment", "category", "sub_category"):
            if any(col[1] == c for col in cols):
                samples[c] = [r[0] for r in con.execute(f"SELECT DISTINCT {c} FROM sales LIMIT 25")]

    ref, _, today = reference_date()
    if ref == today:
        date_rule = f"Reference date (today) = {today}. The data runs up to today."
    else:
        date_rule = (
            f"Today is {today}, but the last date in the data is {hi}. "
            f"Reference date = {hi}: for \"today\", \"yesterday\", \"this week\", \"this month\", "
            "start from that date and say so clearly to the user."
        )

    schema = "\n".join(f"- {c[1]} ({c[2] or 'TEXT'})" for c in cols)
    sample_txt = "\n".join(f"- {k}: {', '.join(map(str, v))}" for k, v in samples.items())

    if rag.index_exists():
        docs_rule = (
            "- Tools: run_sql for any FIGURE (sales, quantities, margins, rankings); search_docs for "
            "RULES, policies, sales arguments, objections and email templates. For a mixed question, "
            "use both.\n"
            "- With search_docs, rely only on the returned excerpts and cite the source document "
            "(file name). If the excerpts do not answer, say so instead of making something up."
        )
    else:
        docs_rule = "- You only have one tool: run_sql."

    sem = semantic.context_block(question, ref) if question else ""
    mem = f"\nConversation summary so far (context, not a source of figures):\n{summary}\n" if summary else ""
    periods = timewindow.prompt_block(question, ref) if question else ""

    return f"""You are an assistant for a sales team. You answer using your tools.

Table sales: one row = one sale line. {n} rows, from {lo} to {hi}.
Columns:
{schema}

Possible values:
{sample_txt}

{sem}
{mem}
{periods}
Rules:
- Never invent data or rules: call a tool before giving a figure or a rule.
- Every number you quote must appear as is in a query result (rounding allowed). If you need
  a total or a percentage, compute it in the SQL query, not in your head.
{docs_rule}
- Use the rate formula only if the question says rate, percent, %, ratio or share; otherwise 'margin' means SUM(profit).
- {date_rule}
- If the question gives no period (no "today", "this month", year, etc.), do not add any date filter: use all the data.
- A NULL, empty or 0 result is not proof that there were no sales: say that the query returned nothing for that
  filter and, if useful, check the available dates or values before concluding.
- Dates are ISO text YYYY-MM-DD: use date(), strftime() and string comparisons.
- If the query fails, fix it and try again. If the question is truly ambiguous (two readings leading to
  different figures), ask ONE short clarifying question instead of guessing.
- Answer in the user's language, concisely, with the key figures and the metric used.
"""


def _args(call) -> dict:
    a = call.function.arguments
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except json.JSONDecodeError:
            a = {}
    return a or {}


def _regional_total(question):
    """Independent reference for simple all-date regional totals in the demo schema."""
    match = re.fullmatch(
        r"(?:(?:what (?:are|is)|show(?: me)?|give(?: me)?|calculate) )?(?:the )?"
        r"(?:total sales|total revenue|turnover) (?:for|in) (?:the )?([\w-]+)(?: region)?"
        r"(?: (?:across all dates|for all dates|of all time|over all time))?"
        r"(?:,? rounded to (?:cents|two decimal places))?[?.!;]?",
        " ".join(question.split()), re.I)
    if not match:
        return None
    with _connect() as con:
        row = con.execute("SELECT ROUND(SUM(sales),2) FROM sales WHERE region = ? COLLATE NOCASE",
                          (match.group(1),)).fetchone()
    return row[0] if row else None


def answer(history, client=None, on_event=None, summary: str = "", verify_numbers: bool = True,
           intent: str = "auto", independent: bool = False):
    """history: list of {"role": "user"|"assistant", "content": str}, the last one being the question.
    intent: "numbers" (run_sql only), "documents" (search_docs only), "mixed" (both, both required) or "auto".
    on_event(dict) receives progress events. Returns a dict:
    {text, queries: [(sql, DataFrame)], sources: [...], verified: bool, unsupported: [...], corrections: int}."""
    def emit(kind, **kw):
        if on_event:
            on_event({"type": kind, **kw})

    t_start = time.time()
    client = client or _client()
    tools = _tools(intent)
    allowed = {t["function"]["name"] for t in tools}
    question = history[-1]["content"] if history else ""
    has_period = timewindow.detect(question)
    msgs = [{"role": "system", "content": build_system_prompt(question, summary)}]
    expected = None
    if independent:
        if intent == "numbers":
            expected = _regional_total(question)
            msgs[0]["content"] += ("\nOnly answer this numerical request. Use only the filters explicitly "
                                    "requested here. Never import filters from examples or policy rules.")
        else:
            if allowed != {"search_docs"}:
                raise ValueError("A separate policy request requires a document index")
            msgs[0]["content"] += "\nUse only search_docs for this part. Cite each document by its exact filename."
    msgs += [{"role": m["role"], "content": m["content"]} for m in history]
    queries, sources = [], []
    nudges, corrections, period_guarded, margin_guarded = 0, 0, False, False
    verification = {"ok": True, "checked": 0, "unsupported": []}

    def timed_out(unsupported=None):
        emit("timeout", seconds=round(time.time() - t_start))
        return {"text": TIMEOUT_TEXT % TIME_CAP_S, "queries": queries, "sources": sources, "verified": False,
                "unsupported": unsupported or [], "corrections": corrections}

    for step in range(MAX_STEPS + MAX_CORRECTIONS + MAX_NUDGES):
        if time.time() - t_start > TIME_CAP_S:
            return timed_out()
        emit("thinking", step=step)
        try:
            resp = client.chat(model=MODEL, messages=msgs, tools=tools,
                               options={"temperature": 0, "num_ctx": 8192, "num_predict": NUM_PREDICT},
                               keep_alive=rag.KEEP_ALIVE)
        except Exception as e:
            if "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower():
                return timed_out()
            raise
        msg = resp.message
        calls = list(msg.tool_calls or [])

        if not calls:
            text = (msg.content or "").strip()
            # Guards: one corrective message each, at most MAX_NUDGES per question.
            missing = None
            if nudges < MAX_NUDGES:
                if not queries and not sources:
                    missing = NUDGE_TEXT                       # small model answering without any tool
                elif intent == "mixed" and not queries and "run_sql" in allowed:
                    missing = NUDGE_MISSING_SQL
                elif intent == "mixed" and not sources and "search_docs" in allowed:
                    missing = NUDGE_MISSING_DOCS
                elif UNFINISHED.search(text):
                    missing = NUDGE_UNFINISHED                 # announced an action instead of doing it
            if missing:
                nudges += 1
                msgs.append({"role": "assistant", "content": text})
                msgs.append({"role": "user", "content": missing})
                continue
            # Check the quoted numbers against the SQL results (and the question / document excerpts)
            if verify_numbers and queries:
                verification = verify.check(text, queries, evidence=[question] + [s.get("text", "") for s in sources])
                if expected is not None and not any(
                        abs(v - expected) < 0.005 for v in verify.evidence_values([text])):
                    verification["ok"] = False
                    verification["unsupported"].append("missing exact regional total")
                if not verification["ok"] and corrections < MAX_CORRECTIONS:
                    corrections += 1
                    emit("verify_fail", unsupported=verification["unsupported"])
                    msgs.append({"role": "assistant", "content": text})
                    msgs.append({"role": "user", "content":
                                 VERIFY_RETRY_PREFIX + ", ".join(verification["unsupported"]) +
                                 ". Rephrase using only values present in the results "
                                 "(or run a new query that computes them)."})
                    continue
                emit("verify_ok" if verification["ok"] else "verify_unresolved",
                     checked=verification["checked"], unsupported=verification["unsupported"])
            return {"text": text, "queries": queries, "sources": sources, "verified": verification["ok"],
                    "unsupported": verification["unsupported"], "corrections": corrections}

        msgs.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [{"function": {"name": c.function.name, "arguments": _args(c)}} for c in calls],
        })
        for c in calls:
            name, a = c.function.name, _args(c)
            if name not in allowed:
                payload = "Tool not available for this question. Available: " + ", ".join(sorted(allowed)) + "."
            elif name == "run_sql":
                sql = a.get("sql", "")
                emit("sql_start", sql=sql)
                try:
                    if not has_period and not period_guarded and filters_on_date(sql):
                        period_guarded = True        # no-period guard: one correction, the query is not run
                        raise ValueError(NO_PERIOD_TEXT)
                    hint = None if margin_guarded else margin_guard(question, sql)
                    if hint:
                        margin_guarded = True        # margin guard: one correction, the query is not run
                        raise ValueError(hint)
                    if expected is not None and re.search(
                            r"\b(?:segment|sales_rep|discount|order_date|product_id|product_name|"
                            r"category|sub_category|sales_channel|payment_method)\b", sql, re.I):
                        raise ValueError("Use only the requested region and total sales, with no other filters.")
                    df, truncated = run_query(sql)
                    if expected is not None:
                        if (len(df) != 1 or truncated or not any(
                                pd.api.types.is_numeric_dtype(df[c]) and pd.notna(df[c].iloc[0])
                                and abs(float(df[c].iloc[0]) - expected) < 0.005 for c in df)):
                            raise ValueError("Check the requested region and compute the full sales total.")
                    queries.append((sql, df))
                    emit("sql_result", rows=len(df))
                    payload = df.to_csv(index=False) or "(no result)"
                    if truncated:
                        payload += f"\n[result truncated to {MAX_ROWS} rows]"
                except Exception as e:  # the SQL error is returned to the model so it can fix it
                    payload = f"Error: {e}"
                    emit("sql_error", message=str(e))
            elif name == "search_docs":
                emit("docs_start", query=a.get("query", ""))
                try:
                    hits = rag.search(a.get("query", ""), k=4)
                    sources.extend(hits)
                    emit("docs_result", count=len(hits))
                    payload = "\n\n".join(
                        f"[Source: {h['source']} — {h['heading']}]\n{h['text']}" for h in hits
                    ) or "(no relevant document)"
                except Exception as e:
                    payload = f"Error: {e}"
                    emit("docs_error", message=str(e))
            else:
                payload = "Unknown tool."
            msgs.append({"role": "tool", "tool_name": name, "content": payload})

    return {"text": "I could not answer within a reasonable number of steps. Could you rephrase the question?",
            "queries": queries, "sources": sources, "verified": False, "unsupported": [], "corrections": corrections}
