"""CPU-only regression for demo corpus selection; no Ollama or Chroma required."""
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import rag


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in rag.BUSINESS_DOCS:
            (root / name).write_text("# Policy\nExample", encoding="utf-8")
        (root / "QUICKSTART.md").write_text("not business policy", encoding="utf-8")
        (root / "notes.txt").write_text("custom notes", encoding="utf-8")
        nested = root / "nested"
        nested.mkdir()
        (nested / "more.md").write_text("custom", encoding="utf-8")
        (root / "ignore.csv").write_text("data", encoding="utf-8")
        with patch.dict(os.environ, {}, clear=True), patch.object(rag, "DOCS_DIR", str(root)):
            assert {p.name for p in rag.corpus_files()} == set(rag.BUSINESS_DOCS)
            assert {p.name for p in rag.corpus_files(root)} == {
                *rag.BUSINESS_DOCS, "QUICKSTART.md", "notes.txt", "more.md",
            }
            with patch.dict(os.environ, {"DOCS_DIR": str(root)}):
                assert rag.corpus_files() == rag.corpus_files(root)
            (root / rag.BUSINESS_DOCS[0]).unlink()
            try:
                rag.corpus_files()
            except FileNotFoundError:
                pass
            else:
                raise AssertionError("Missing business source was silently omitted")
    print("RAG corpus: PASS (default, explicit custom corpus, missing file)")


if __name__ == "__main__":
    main()
