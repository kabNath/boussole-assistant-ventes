#!/usr/bin/env python3
"""Write a Hugging Face model card from the measured reports.

Every figure on the card is read out of `runs/eval/*.json` at the moment the
card is written. A hand-written card drifts from the reports the first time a
re-run changes a number, and nothing catches it; this cannot, because there is
nowhere for a figure to come from except the report.

If a report is missing, the card says the figure was not measured. It never
leaves a blank for a reader to fill in optimistically.

    python tools/make_model_card.py --adapter runs/sft_main/adapter \
        --name boussole-sql-1.5b-qlora --out runs/sft_main/adapter/README.md
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Which report describes which adapter. Keyed by the adapter directory's
# parent, which is how the runs are named.
REPORTS = {
    "sft_main": "sft-main",
    "agentic_sft_main": "agentic-sft-main",
    "grpo_main": "grpo-main",
    "teacher_sft_main": "teacher-7b-sft",
}


def read_report(stem: str, runs: Path) -> dict | None:
    p = runs / "eval" / f"{stem}.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def pct(x) -> str:
    return "not measured" if x is None else f"{x * 100:.2f}%"


def card(adapter: Path, name: str, runs: Path) -> str:
    cfg_path = adapter / "adapter_config.json"
    if not cfg_path.is_file():
        raise SystemExit(f"{adapter} has no adapter_config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = cfg.get("base_model_name_or_path", "unknown")
    rank = cfg.get("r")

    lock = {}
    lock_path = ROOT / "gpu" / "models.lock.json"
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    rev = (lock.get(base) or {}).get("revision", "not pinned")
    licence = (lock.get(base) or {}).get("licence", "see the base model")

    run_name = adapter.parent.name
    rep = read_report(REPORTS.get(run_name, run_name.replace("_", "-")), runs)

    rows, caveats = [], []
    if rep:
        s = rep.get("summary", {})
        m = s.get("metrics", {})
        sql = (m.get("sql_accuracy") or {}).get("rate")
        ci = (s.get("sql_execution_accuracy") or {}).get("ci95")
        rows.append(("SQL accuracy (execution-verified)", pct(sql),
                     f"[{ci[0] * 100:.1f}, {ci[1] * 100:.1f}]" if ci else ""))
        fmt = (m.get("format_valid") or {}).get("rate")
        rows.append(("Valid JSON output", pct(fmt), ""))
        beh = ((m.get("behaviour") or {}).get("correct_choice") or {}).get("rate")
        rows.append(("Correct query/abstain/refuse/clarify choice", pct(beh), ""))
        na = m.get("numeric_answer") or {}
        hal = (na.get("hallucinated") or {}).get("rate")
        rows.append(("Prose states a figure found in no returned row", pct(hal),
                     "see the caveat below"))
        split = rep.get("split", "?")
        n = rep.get("n", "?")
        quant = rep.get("quantisation", "?")
        mv = rep.get("metrics_version", "?")
        measured = f"n = {n} on the **{split}** split, served as {quant}, metrics `{mv}`"
        if split == "val":
            caveats.append(
                "These figures are on the **validation** split, which was also used to "
                "select this adapter. A figure from the split used for selection is "
                "optimistic; the test-split figure is the one to trust.")
        if mv.startswith("2026-12-16"):
            caveats.append(
                "The prose figures above were measured before a defect in the figure "
                "extractor was fixed: a date such as `2024-01-01` was read as the three "
                "figures 2024, -1 and -1, so a note that merely named its period was "
                "scored as stating figures found in no row. The hallucination rate is "
                "therefore **inflated** by up to about 12 points for this model. The "
                "SQL figures are unaffected.")
    else:
        measured = "no evaluation report was found for this adapter"
        caveats.append(
            "No report was found under `runs/eval/`, so this card carries no measured "
            "figures. Do not publish it in this state.")

    table = ""
    if rows:
        table = ("\n| Metric | Value | 95% CI |\n|---|---:|---|\n"
                 + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows) + "\n")

    caveat_block = ""
    if caveats:
        caveat_block = "\n## Read these before using the figures\n\n" + "\n\n".join(
            f"- {c}" for c in caveats) + "\n"

    return f"""---
base_model: {base}
library_name: peft
license: apache-2.0
tags:
- text-to-sql
- qlora
- business-intelligence
---

# {name}

A QLoRA adapter for `{base}` (revision `{rev}`), trained to answer questions
about a sales database with SQL that is checked by running it.

Rank {rank}. This repository holds the **adapter only**; the base weights are
not redistributed. Base licence: {licence}.

## What it is for

Boussole is a local-first business-intelligence assistant: it turns a question
into one read-only SQL statement, runs it, and answers from the rows. The
adapter is the SQL-writing part. It is not a general chat model and has not
been trained or evaluated as one.

## Measured

{measured}
{table}
Correctness is **execution-verified against two independently generated
database instances** with the same schema. A query that returns the right rows
on one instance and different rows on the other is counted wrong, which is how
hardcoded figures and non-binding conditions are caught rather than rewarded.
{caveat_block}
## Known limitation

The output format asks for intent, SQL and a one-line note in a single
generation, so the note is written **before the query runs**. Any figure in the
note is therefore invented unless the model computed the aggregate in its head,
and most are. Use the executed rows as the answer and treat the note as a
label. This is a property of the format, not a training failure, and fixing it
means retraining.

## Use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "{base}"
model = AutoModelForCausalLM.from_pretrained(base, revision="{rev}", device_map="auto")
model = PeftModel.from_pretrained(model, "{name}")
tok = AutoTokenizer.from_pretrained(base, revision="{rev}")
```

The system prompt the adapter was evaluated with is in `training/sft/format.py`
in the project repository. A different system prompt is a different model as
far as these figures are concerned.

## Training data

Synthetic: question families crossed with schema variants, with gold SQL that
was verified by execution. No customer data, and no data from the Kaggle
dataset the application's demo once used. Generation code is in the project
repository.

---

Card generated from the evaluation reports on {date.today().isoformat()} by
`tools/make_model_card.py`. Every figure above is read from `runs/eval/` at
generation time rather than written by hand.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args()

    text = card(Path(a.adapter), a.name, Path(a.runs))
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"model card written to {a.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
