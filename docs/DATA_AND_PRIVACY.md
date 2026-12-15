# Data, provenance and privacy

Written 2026-12-15. This repository is **synthetic-only by policy**: no real
customer, supplier, price list or sales figure belongs in it, and the checks
below exist to keep it that way once real data is in play elsewhere.

## 1. The two datasets, kept apart

| | `sales_data.csv` → `sales.db` | `demo/demo_sales.csv` → `demo/demo_sales.db` |
|---|---|---|
| Origin | Kaggle, third-party | generated here by `tools/make_demo_dataset.py` |
| Rows / period | 1000, 2023-01-01 → 2024-01-01 | 3651, 2023-01-01 → 2024-12-31 |
| Purpose | **evaluation baseline** | **public demonstration** |
| Licence | CC0 (public domain) | ours, no restriction |
| In Git | tracked | CSV tracked, `.db` ignored (regenerable) |

They are deliberately not merged. The 14/16 evaluation result was measured on
`sales.db`; replacing it would change every gold answer and silently invalidate
that number. Migrating the evaluations to the demo dataset is a separate,
documented decision, not a side effect of a demo.

## 2. Provenance and licence of the original dataset

Identified as the Kaggle dataset *sales dataset* by **vinothkannaece**
(`kaggle.com/datasets/vinothkannaece/sales-dataset`), licence **CC0: Public
Domain**. Its published description matches this file on every distinguishing
point: five sales representatives named Alice, Bob, Charlie, David and Eve;
regions North, South, East and West; sale dates drawn from 2023; quantities
between 1 and 50; product identifiers described by the author as "randomly
generated for practice purposes".

Two consequences:

- the content is **synthetic by the author's own description**, so no third
  party's commercial information is involved;
- **CC0 permits redistribution**, including in a public release, with no
  attribution requirement — though crediting the source is good practice and
  costs nothing.

*Confidence*: the match is by column names and value sets, which is strong but
not a receipt. Confirm against the download you actually used before the first
public release. If it turns out to be a different Kaggle dataset, re-check the
licence: sibling "sales data" datasets on Kaggle carry CC0, MIT, Apache 2.0,
CC BY 4.0 and CC BY-NC-SA 4.0, and the last of those would forbid commercial
redistribution.

## 3. Choosing the database explicitly

`chatbot_core.py` already reads the path from the environment, so no code
change is needed to switch:

```bash
SALES_DB=sales.db            python server.py    # evaluation baseline (default)
SALES_DB=demo/demo_sales.db  python server.py    # public demonstration
SALES_DB=demo/demo_sales.db  python run_evals.py --cases evals/cases.json
```

Related variables, all read from the environment and none to be written into a
file: `APP_DB`, `CHROMA_DIR`, `DOCS_DIR`, `SEMANTIC_DIR`, `RAG_COLLECTION`,
`OLLAMA_HOST`, `OLLAMA_MODEL`, `OLLAMA_EMBED_MODEL`, `OLLAMA_KEEP_ALIVE`,
`QUESTION_TIMEOUT_S`, `PORT`, `NO_BROWSER`, `BOUSSOLE_USER`,
`BOUSSOLE_PASSWORD`.

**The database in use should also be visible in the interface**, so that a
demonstration can never be mistaken for the real thing. That is a UI change,
listed in the backlog, not yet made.

## 4. Source files versus generated files

Confusing the two is how a repository ends up with a corrupted database or a
stale answer:

| Source (hand-made or downloaded) | Generated (rebuild, never edit) |
|---|---|
| `sales_data.csv` | `sales.db` |
| `demo/demo_sales.csv` | `demo/demo_sales.db` |
| `docs/*.md` | `chroma_db/` |
| `evals/cases*.json` | `evals/report*.json`, `evals/report*.md` |
| `tools/make_demo_dataset.py` | `app.db`, `*.db-journal`, `*-wal`, `*-shm` |

`sales.db` is the one deliberate exception: it is generated, but it stays
tracked because reproducing the 14/16 baseline requires that exact file.

Rebuild commands:

```bash
python load_data.py sales_data.csv --db sales.db
python tools/make_demo_dataset.py && python load_data.py demo/demo_sales.csv --db demo/demo_sales.db
python ingest_docs.py        # rebuilds the vector store from docs/
```

## 5. What must never reach Git

`.gitignore` now covers SQLite sidecars (`-journal`, `-wal`, `-shm`), the
generated demo database, tunnel logs, `.env` and secret files, and a set of
name patterns reserved for real data (`data/real/`, `private/`, `*_real.*`,
`*_client*.csv`, `*_customer*.csv`, `*_confidential*`, `*_prod*.csv`).

Ignoring is not enough on its own, so `tools/privacy_check.py` refuses the
commit:

```bash
python tools/privacy_check.py            # what is staged
python tools/privacy_check.py --all      # every tracked file
printf '#!/bin/sh\nexec python tools/privacy_check.py\n' > .git/hooks/pre-commit
chmod +x .git/hooks/pre-commit
```

It looks for API keys, passwords, private keys, GitHub and OpenAI-style tokens,
AWS key ids, quick-tunnel URLs, generated artefacts, suspicious file names and
data files above 5 MB that are not on the synthetic allow-list. A line that is
a deliberate test fixture carries `# privacy-check: allow` with a reason, so
every exemption is visible in review.

Verified on 2026-12-15: 56 tracked files, nothing reported; and with a planted
fake key, the check fails as it should.

## 6. Open item — a public tunnel URL

`tunnel.log` contains a `trycloudflare.com` hostname from a quick tunnel. Such
a URL is unauthenticated: anyone holding it reaches whatever was being served.
The file is now ignored by Git, but **that does not close the tunnel**. If the
tunnel is still running, stop it; if the URL was shared, treat it as burned and
use a new one. Quick tunnels are also ephemeral, so a stale URL in a log is
usually harmless — the point is to stop it reaching a commit, and to stop
relying on one for anything that needs authentication.

## 7. No user data is deleted

Nothing in this policy removes conversation history or stored sessions.
`app.db` is ignored by Git — it is not published — but it stays on disk and
belongs to the user.
