"""Local RAG: document chunking, Ollama embeddings, ChromaDB vector index.

Embeddings are computed by Ollama (nomic-embed-text) and passed to Chroma explicitly:
Chroma downloads no model and nothing leaves the machine. The index is persisted in
the <CHROMA_DIR> folder (SQLite + HNSW, cosine similarity).
"""
import os
import re
import unicodedata
from pathlib import Path

import numpy as np

from paths import asset_dir

DOCS_DIR = os.environ.get("DOCS_DIR") or str(asset_dir("docs"))
BUSINESS_DOCS = ("category_sheets.md", "discount_policy.md", "sales_guide.md")
CHROMA_DIR = os.environ.get("CHROMA_DIR", "chroma_db")
# Use a new default collection so a previously indexed technical README is
# not silently retrieved after the corpus change. Leave old collections intact.
COLLECTION = os.environ.get("RAG_COLLECTION", "docs-business-v2")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")   # keeps the models loaded between questions
CHUNK_CHARS = 800
ADD_BATCH = 500  # Chroma limits the size of an add batch

_state = {"client": None, "path": None}


# --------------------------------------------------------------------------- embeddings

def _embed_texts(texts):
    """Embeddings via Ollama, in batches of 32."""
    from ollama import Client

    client = Client(host=OLLAMA_HOST)
    out = []
    for i in range(0, len(texts), 32):
        out += client.embed(model=EMBED_MODEL, input=texts[i:i + 32], keep_alive=KEEP_ALIVE).embeddings
    return np.array(out, dtype=np.float32)


def _normalize(m):
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


# --------------------------------------------------------------------------- chunking

def chunk_text(text: str, source: str):
    """Splits by heading sections, then by paragraphs (~800 characters)."""
    sections, heading, buf = [], Path(source).stem, []
    for line in text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))

    chunks = []
    for heading, body in sections:
        cur = ""
        for para in re.split(r"\n\s*\n", body):
            if cur and len(cur) + len(para) > CHUNK_CHARS:
                chunks.append({"source": source, "heading": heading, "text": cur.strip()})
                cur = ""
            cur += para + "\n\n"
        if cur.strip():
            chunks.append({"source": source, "heading": heading, "text": cur.strip()})
    return chunks


# --------------------------------------------------------------------------- ChromaDB

def _client():
    """Persistent Chroma client (telemetry disabled), reused within the process."""
    if _state["client"] is None or _state["path"] != CHROMA_DIR:
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as e:
            raise RuntimeError("chromadb is not installed: pip install chromadb") from e
        _state["client"] = chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False))
        _state["path"] = CHROMA_DIR
    return _state["client"]


def _collection():
    return _client().get_collection(COLLECTION)


def corpus_files(docs_dir=None):
    """Default: shipped business policies only. Explicit paths opt into a custom corpus."""
    root = Path(docs_dir if docs_dir is not None else DOCS_DIR)
    if docs_dir is None and not os.environ.get("DOCS_DIR"):
        files = [root / name for name in BUSINESS_DOCS]
        missing = [p.name for p in files if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing demo business documents: {', '.join(missing)}")
        return files
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"})


def build_index(docs_dir=None):
    """(Re)builds the whole index. Embeddings are computed before touching the old index:
    if Ollama fails, the existing index stays intact."""
    chunks = []
    for f in corpus_files(docs_dir):
        chunks += chunk_text(f.read_text(encoding="utf-8"), f.name)
    if not chunks:
        raise SystemExit(f"No .md or .txt document found in '{docs_dir or DOCS_DIR}'.")
    texts = [f"search_document: {c['heading']}\n{c['text']}" for c in chunks]
    vecs = _normalize(_embed_texts(texts))

    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:  # first indexing: the collection does not exist yet
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    ids = [f"{c['source']}::{i}" for i, c in enumerate(chunks)]
    for i in range(0, len(chunks), ADD_BATCH):
        part = slice(i, i + ADD_BATCH)
        col.add(
            ids=ids[part],
            embeddings=vecs[part].tolist(),
            documents=[c["text"] for c in chunks[part]],
            metadatas=[{"source": c["source"], "heading": c["heading"]} for c in chunks[part]],
        )
    return len(chunks)


def index_exists() -> bool:
    if not os.path.isdir(CHROMA_DIR):
        return False
    try:
        return _collection().count() > 0
    except Exception:
        return False


# --------------------------------------------------------------------------- search

_STOP = set("the a an of and or to in on for by with without is are was were what which who whom how when where that this "
            "these those it its my our your their at as be do does not no more less very from into about can".split())


def _lex_tokens(s: str):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return {t for t in re.findall(r"[a-z0-9]{2,}", s) if t not in _STOP}


def search(query: str, k: int = 4, alpha: float = 0.7):
    """Hybrid search: Chroma returns a pool of candidates by cosine similarity (weight alpha), then a
    lexical overlap (weight 1 - alpha) re-ranks them. The lexical part catches exact terms
    (category names, percentages) that the embedding may smooth out."""
    if not index_exists():
        raise FileNotFoundError("Document index missing: run 'python ingest_docs.py'.")
    col = _collection()
    pool = min(col.count(), max(30, k * 5))
    q = _normalize(_embed_texts([f"search_query: {query}"]))[0]
    res = col.query(query_embeddings=[q.tolist()], n_results=pool, include=["documents", "metadatas", "distances"])
    qt = _lex_tokens(query)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0], strict=False):
        cos = 1.0 - float(dist)  # Chroma cosine distance = 1 - similarity
        lex = len(qt & _lex_tokens(meta["heading"] + " " + doc)) / (len(qt) or 1)
        hits.append({"source": meta["source"], "heading": meta["heading"], "text": doc,
                     "score": alpha * cos + (1 - alpha) * lex})
    hits.sort(key=lambda h: -h["score"])
    return hits[:k]
