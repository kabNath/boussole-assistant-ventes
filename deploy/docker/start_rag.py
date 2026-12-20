"""Start the application using a versioned, persistent index of the demo documents."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path("/app")
docs = [root / "docs" / name for name in
        ("category_sheets.md", "discount_policy.md", "sales_guide.md")]
fingerprint = hashlib.sha256(os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text").encode())
for p in [*docs, root / "rag.py", root / "ingest_docs.py"]:
    fingerprint.update(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
folder = Path("/data/rag") / fingerprint.hexdigest()
folder.mkdir(parents=True, exist_ok=True)
corpus = folder / "docs"
corpus.mkdir(exist_ok=True)
os.environ.update(DOCS_DIR=str(corpus), CHROMA_DIR=str(folder / "index"))
marker = folder / "ready"
if not marker.is_file():
    for p in docs:
        shutil.copyfile(p, corpus / p.name)
    subprocess.run([sys.executable, "ingest_docs.py", str(corpus)], cwd=root, check=True, timeout=420)
    state = "built"
else:
    state = "reused"
subprocess.run([sys.executable, "-c",
                "import rag,sys; sys.exit(0 if rag.index_exists() else 1)"],
               cwd=root, check=True, timeout=90)
if state == "built":
    marker.touch()
print("RAG_INDEX", state, folder.name, flush=True)
os.execv(sys.executable, [sys.executable, "cli.py", "serve", "--host", "0.0.0.0",
                         "--port", "8000", "--no-browser"])
