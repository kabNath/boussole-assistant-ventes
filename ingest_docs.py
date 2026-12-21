"""Builds the RAG index from the three bundled business documents by default.
A supplied folder (or DOCS_DIR) opts into a custom Markdown/text corpus.
Use a separate RAG_COLLECTION for a custom corpus.

Prerequisite: ollama pull nomic-embed-text
Usage       : python ingest_docs.py [docs_folder]
"""
import sys

import rag

if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        n = rag.build_index(folder)
    except FileNotFoundError:
        raise
    except Exception as e:
        if "not found" in str(e).lower() or "pull" in str(e).lower():
            raise SystemExit(f"Embedding model missing. Run: ollama pull {rag.EMBED_MODEL}\n({e})") from e
        raise
    print(f"{n} chunks indexed in ChromaDB ({rag.CHROMA_DIR}/, collection '{rag.COLLECTION}') with {rag.EMBED_MODEL}")
