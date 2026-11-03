"""Semantic layer: metric glossary (a single definition of revenue, margin, etc.)
and validated query examples, retrieved by similarity and injected into the SQL prompt."""
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np

SEM_DIR = Path(os.environ.get("SEMANTIC_DIR", "semantic"))
_cache = {"mtime": None, "metrics": None, "examples": None, "vecs": None}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def _tokens(s: str):
    return set(re.findall(r"[a-z0-9]{2,}", _norm(s)))


# Evals: test questions whose too-similar examples are dropped from the search, to measure the model's
# ability to generalize rather than copy an example. Empty in production.
HOLDOUT: list = []
HOLDOUT_JACCARD = 0.6


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / (len(ta | tb) or 1)


def _withheld(example_q: str) -> bool:
    return any(jaccard(example_q, h) >= HOLDOUT_JACCARD for h in HOLDOUT)


def load():
    mp, ep = SEM_DIR / "metrics.json", SEM_DIR / "examples.json"
    mt = (mp.stat().st_mtime if mp.exists() else 0, ep.stat().st_mtime if ep.exists() else 0)
    if _cache["mtime"] != mt:
        _cache.update(mtime=mt, vecs=None,
                      metrics=json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"metrics": [], "dimensions": [], "time_rules": []},
                      examples=json.loads(ep.read_text(encoding="utf-8")) if ep.exists() else [])
    return _cache["metrics"], _cache["examples"]


def _example_vectors(examples):
    """Example embeddings via Ollama; None if unavailable (falls back to lexical matching)."""
    if _cache["vecs"] is not None:
        return _cache["vecs"] if _cache["vecs"] is not False else None
    try:
        import rag
        v = rag._normalize(rag._embed_texts([f"search_query: {e['q']}" for e in examples]))
        _cache["vecs"] = v
        return v
    except Exception:
        _cache["vecs"] = False
        return None


def similar_examples(question: str, k: int = 3):
    _, examples = load()
    if not examples:
        return []
    vecs = _example_vectors(examples)
    if vecs is not None:
        try:
            import rag
            q = rag._normalize(rag._embed_texts([f"search_query: {question}"]))[0]
            scores = vecs @ q
        except Exception:
            vecs = None
    if vecs is None:  # lexical similarity (word Jaccard)
        qt = _tokens(question)
        scores = np.array([len(qt & _tokens(e["q"])) / (len(qt | _tokens(e["q"])) or 1) for e in examples])
    order = [i for i in np.argsort(-scores) if not _withheld(examples[i]["q"])][:k]
    return [examples[i] for i in order if scores[i] > 0]


RATE_WORDS = re.compile(r"(?<![a-z0-9])(rate|rates|percent|percentage|ratio|share)(?![a-z0-9])|%")
MARGIN_WORDS = re.compile(r"(?<![a-z0-9])(margin|margins|profit|profits|profitability|profitable)(?![a-z0-9])")


def matched_metrics(question: str):
    metrics, _ = load()
    qn = _norm(question)
    hits = []
    for m in metrics.get("metrics", []):
        if any(re.search(r"(?<![a-z0-9])" + re.escape(_norm(s)) + r"(?![a-z0-9])", qn)
               for s in [m["name"], *m.get("synonyms", [])]):
            hits.append(m)
    # margin: an amount (SUM(profit)) unless the question says rate / percent / % / ratio / share
    has_rate_word = bool(RATE_WORDS.search(qn))
    by_name = {m["name"]: m for m in metrics.get("metrics", [])}
    amount, rate = by_name.get("estimated margin"), by_name.get("margin rate")
    if amount and rate and MARGIN_WORDS.search(qn):
        hits = [h for h in hits if h not in (amount, rate)]
        hits.append(rate if has_rate_word else amount)
    return hits


def context_block(question: str, ref_date: str, k: int = 3) -> str:
    """Text block to inject into the agent's system prompt."""
    metrics, _ = load()
    lines = ["Official metric definitions (use exactly these formulas, do not invent others):"]
    qn = _norm(question)
    if not MARGIN_WORDS.search(qn):
        hidden = {"estimated margin", "margin rate"}
    elif RATE_WORDS.search(qn):
        hidden = {"estimated margin"}
    else:
        hidden = {"margin rate"}
    hits = matched_metrics(question)
    for m in metrics.get("metrics", []):
        if m["name"] in hidden:
            continue
        star = " <-" if m in hits else ""
        lines.append(f"- {m['name']} = {m['sql']} ({m['note']}){star}")
    if metrics.get("dimensions"):
        lines.append("Dimensions: " + "; ".join(
            f"{d['name']} -> {d['column']}" + (f" (detail: {d.get('sub') or d.get('detail')})" if d.get('sub') or d.get('detail') else "")
            for d in metrics["dimensions"]))
    if metrics.get("time_rules"):
        lines.append("Time rules: " + "; ".join(metrics["time_rules"]))
    ex = similar_examples(question, k)
    if ex:
        lines.append("\nValidated queries close to the question (adapt them rather than starting from scratch):")
        for e in ex:
            lines.append(f"Q: {e['q']}\nSQL: {e['sql'].replace('{ref}', ref_date)}")
    return "\n".join(lines)


def add_example(question: str, sql: str):
    """Promotes a validated query (after positive feedback) into the examples base."""
    _, examples = load()
    if any(_norm(e["q"]) == _norm(question) for e in examples):
        return False
    examples.append({"q": question, "sql": sql})
    (SEM_DIR / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    _cache["mtime"] = None
    return True
