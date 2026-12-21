# Quickstart

Boussole runs on your own machine. Nothing it reads leaves it.

## Windows, in one command

```powershell
git clone https://github.com/kabNath/boussole-assistant-ventes.git
cd boussole-assistant-ventes
.\deploy\windows\Start-Boussole.ps1
```

The script checks the prerequisites, creates a virtual environment, installs
the dependencies, builds the synthetic dataset, runs the tests and the
isolation gate, starts Ollama if it is installed but not running, starts the
application and waits until it answers. It prints OK, SKIP, WARN or FAIL for
each step: a WARN means something is reduced (no model, no retrieval), a FAIL
means the application is not running and the script stops.

It never downloads a language model. If one is missing it tells you the
command. See `docs/RUNNING_ON_WINDOWS.md` for the options.

## Any platform, by hand

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install .                 # add ".[rag]" for document questions
boussole demo                 # builds demo/demo_sales.csv and .db
boussole serve
```

Then open http://127.0.0.1:8000.

## The model

The dashboard, the data explorer and the schema views work with no model at
all. Questions need [Ollama](https://ollama.com/download) and two models:

```bash
ollama pull qwen2.5:7b          # ~4.4 GB -- writes the queries and the answers
ollama pull nomic-embed-text    # ~262 MB -- retrieval over docs/
```

`qwen2.5:7b` is the default; set `OLLAMA_MODEL` to use another. A 7B model on
a CPU takes tens of seconds per answer. That is normal and is why identical
questions are cached.

## Your own data

```bash
python load_data.py path/to/sales.csv --db my_sales.db
SALES_DB=my_sales.db boussole serve
```

Column names are matched against a list of aliases, so the usual headers are
recognised without renaming anything. Before putting real data in, read
`docs/DATA_AND_PRIVACY.md`: it says what is written where, and what
`tools/privacy_check.py` refuses to let into the repository.

## Three ways to check it works

```bash
boussole check                 # what this environment can and cannot do
boussole isolation             # no visitor can reach another's data
python tools/privacy_check.py  # nothing sensitive is about to be committed
```

## Build or rebuild the RAG index

```bash
python -m pip install ".[rag]"
ollama pull nomic-embed-text
python ingest_docs.py
```

Without an explicit corpus, only the three synthetic business documents are indexed.
The default collection is now `docs-business-v2`; an old `docs` collection is left intact and is not reused automatically.
For a custom folder, set both values for indexing **and** serving in the same shell:

```bash
export DOCS_DIR=/absolute/path/to/your/documents
export RAG_COLLECTION=my-documents-v1
python ingest_docs.py
boussole serve
```

An explicit directory includes its Markdown and TXT files recursively. Do not mix technical notes or confidential documents into a public demo corpus. Keep the same embedding model between indexing and serving.
