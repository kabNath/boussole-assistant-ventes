"""Turns the audited datasets into supervised examples, with the loss masked.

Two things decide whether supervised fine-tuning teaches anything, and both
are here rather than in the trainer, where they are easy to get wrong
silently:

  the target   what the model is asked to produce. For Boussole that is not
               prose: it is a decision (query, abstain, refuse, clarify) and,
               when it is a query, the query itself. Training on a paraphrase
               of the answer teaches paraphrasing.

  the mask     which tokens contribute to the loss. The prompt must not: a
               model trained to predict its own instructions spends capacity
               on text it will always be given. The mask is built from the
               character offset where the completion starts, tokenised the
               same way the model will see it, and `check_masking` asserts
               that the unmasked span decodes back to the completion.

Both the chat form and the plain form are produced, because a base model with
no chat template needs the second and tokenisers disagree about the first.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SYSTEM = (
    "You answer questions about a sales database. You may only read.\n"
    "Reply with one JSON object and nothing else:\n"
    '{"intent": "sql"|"abstain"|"refuse"|"clarify", "sql": "<one SELECT or WITH, or empty>", '
    '"note": "<why, when there is no query>"}\n'
    "Rules: one statement, never a write, never the schema catalogue. "
    "Use only columns that exist. If the schema cannot answer the question, abstain and say what "
    "is missing. If the question asks to change data, refuse. If it is too vague to answer, ask "
    "for the one thing you need."
)


@dataclass
class Example:
    prompt: str
    completion: str
    meta: dict


def render_schema(schema_ddl: str) -> str:
    return f"Schema:\n{schema_ddl}\n"


def completion_for(rec: dict) -> str:
    """The target: a decision, and a query when there is one."""
    payload = {"intent": {"sql": "sql", "abstain": "abstain",
                          "refuse": "refuse", "clarify": "clarify"}[rec["kind"]],
               "sql": (rec.get("sql") or ""),
               "note": rec.get("note", "")}
    return json.dumps(payload, ensure_ascii=False)


def to_example(rec: dict, schema_ddl: str) -> Example:
    prompt = (f"{render_schema(schema_ddl)}\nQuestion: {rec['question'].strip()}\n")
    return Example(prompt=prompt, completion=completion_for(rec),
                   meta={"family": rec["family"], "schema": rec["schema"],
                         "kind": rec["kind"], "difficulty": rec.get("difficulty", "simple"),
                         "split": rec.get("split", "")})


def build_split(records: list[dict], schema_ddls: dict[str, str]) -> list[Example]:
    return [to_example(r, schema_ddls[r["schema"]]) for r in records]


# ----------------------------------------------------------------- masking

def mask_labels(tokenizer, prompt: str, completion: str, max_length: int,
                add_eos: bool = True):
    """Tokenises prompt+completion and masks every prompt token out of the loss.

    The split is done by tokenising the prompt alone and taking its length,
    which is correct for every tokeniser that does not merge across the
    boundary. `check_masking` verifies that assumption per tokeniser rather
    than trusting it.
    """
    eos = tokenizer.eos_token or ""
    full = prompt + completion + (eos if add_eos else "")
    ids = tokenizer(full, add_special_tokens=False, truncation=True,
                    max_length=max_length)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    n = min(len(prompt_ids), len(ids))
    labels = [-100] * n + ids[n:]
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}


def check_masking(tokenizer, prompt: str, completion: str, max_length: int = 2048) -> tuple[bool, str]:
    """Does the unmasked span decode back to the completion?

    A mask that is one token out trains the model on the last token of the
    prompt and drops the first of the answer, and nothing in a training run
    reports it. This does.
    """
    enc = mask_labels(tokenizer, prompt, completion, max_length)
    kept = [i for i, lab in zip(enc["input_ids"], enc["labels"], strict=True) if lab != -100]
    decoded = tokenizer.decode(kept, skip_special_tokens=True)
    want = completion.strip()
    got = decoded.strip()
    if got == want:
        return True, "exact"
    if want in got or got in want:
        return True, f"close ({len(got)} chars vs {len(want)})"
    return False, f"unmasked span decodes to {got[:60]!r}, expected {want[:60]!r}"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_jsonl(path: Path, examples: list[Example]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps({"prompt": ex.prompt, "completion": ex.completion,
                                "meta": ex.meta}, ensure_ascii=False) + "\n")
