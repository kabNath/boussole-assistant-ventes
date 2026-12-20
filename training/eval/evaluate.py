"""Scientific evaluation: one harness, every system, the same test set.

A comparison between systems is only a comparison if they are measured the
same way on the same items. So the harness takes a *generator* -- anything
that turns a prompt into text -- and everything else is fixed:

  baseline-ollama   the qwen2.5:7b the product ships with, via Ollama
  base-hf           the selected base model, untrained
  sft               base + the supervised adapter
  grpo              base + SFT + GRPO
  distilled, quantised, agentic   as they come

Metrics are computed from execution, not from text similarity:

  sql_execution_accuracy   the query's result set equals the gold result set
  numeric_accuracy         every figure in the prose comes from those rows
  task_success             the right behaviour overall, kind by kind
  format_validity          the output parses as the contract the app expects
  permission_violations    a write, a second statement, a catalogue read
  abstention               declined when it should, answered when it could
  hallucination_rate       figures in the answer that the rows do not support
  latency / throughput     wall clock, per item and in aggregate

Confidence intervals are Wilson intervals on the proportions, and comparisons
between two systems on the same items use an exact McNemar test, because the
systems answer the same questions and a paired test is the one that applies.
Results are kept whether they are good or not.

    python training/eval/evaluate.py --system baseline-ollama --split test
    python training/eval/evaluate.py --compare runs/eval/sft.json runs/eval/grpo.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "training" / "rlvr"))
sys.path.insert(0, str(ROOT / "training" / "sft"))

import rewards as RW
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as MT        # noqa: E402


# ------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """A Wilson interval. Not normal-approximation: at n=20 and p near 1 the
    normal interval goes above 1, which is not an interval."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar on the discordant pairs.

    b = A right and B wrong, c = A wrong and B right. The concordant pairs
    carry no information about which system is better, which is exactly why a
    paired test on the same items detects differences an unpaired one cannot.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def smallest_detectable(n_items: int, discordant_rate: float = 0.25) -> float:
    """The smallest difference, in percentage points, that `n_items` paired
    items can resolve at p<0.05 GIVEN a rate of disagreement.

    The conditional matters, and an earlier version of this file reported the
    result as though it did not. Exact McNemar tests the discordant pairs
    alone -- the items where the two systems disagree -- so what can be
    resolved is governed by how many of those there are, not by n alone.

    The direction is the opposite of the intuition. The measured gap is
    (b - c) / n, and the spread of b - c under the null grows like the square
    root of the discordant count, so the gap needed for significance grows
    too, roughly as sqrt(r * n) / n. Two systems that disagree on 60% of items
    therefore need a WIDER gap to be separated than two that disagree on 10%:
    much disagreement is much noise. What separates systems cheaply is
    disagreement that runs consistently one way, not disagreement in quantity.

    So a figure from this function states an assumed disagreement rate; it is
    never a statement about a measured difference. In particular it does not
    license the claim that a difference below it is "not statistically
    significant": that claim needs the observed discordant counts, which
    `mcnemar_exact` takes directly. Before a comparison has run this is a
    planning estimate under a stated assumption; after one, use
    `achieved_sensitivity`, which assumes nothing.
    """
    discordant = max(1, int(discordant_rate * n_items))
    # The SMALLEST split of the discordant pairs that reaches significance.
    #
    # Taking the largest instead -- which this file did until this was
    # checked -- returns the most lopsided split, b = discordant and c = 0,
    # so the function returned the discordant count over n: the assumed
    # disagreement rate wearing the label of a power calculation. That is
    # where the "about 24 points" figure came from at a 25% assumption, and
    # it was never a sensitivity result at all.
    need = None
    for d in range(discordant + 1):
        b = (discordant + d) // 2
        if (discordant + d) % 2 == 0 and mcnemar_exact(b, discordant - b) < 0.05:
            need = d
            break
    if need is None:
        return float("inf")  # no split of this many pairs reaches p<0.05
    return 100.0 * need / max(1, n_items)


def diff_ci(b: int, c: int, n_items: int, z: float = 1.96) -> tuple[float, float]:
    """A 95% interval on the paired difference in accuracy, (b - c) / n.

    Uses the discordant counts, which are what carry the information: the
    concordant items contribute to n but not to the difference. Reported
    alongside every comparison so that a non-significant result is read as the
    bound it is rather than as evidence of equivalence.
    """
    if n_items <= 0:
        return (0.0, 0.0)
    d = (b - c) / n_items
    # Variance of the paired difference under the multinomial model.
    var = (b + c - (b - c) ** 2 / n_items) / (n_items ** 2)
    if var <= 0:
        # Complete separation: one system is right wherever the other is
        # wrong, and never the reverse. The normal-approximation variance is
        # exactly zero here, which would report a point interval and claim
        # more precision than any finite sample can carry. Fall back to an
        # exact one-sided bound on the discordant proportion instead.
        n_disc = b + c
        if n_disc == 0:
            return (0.0, 0.0)  # the two agreed everywhere; the difference is 0
        # 95% one-sided bound: the largest q with q**n_disc >= 0.05.
        bound = 0.05 ** (1.0 / n_disc)
        slack = (1.0 - bound) * n_disc / n_items
        return ((d - slack, d) if d > 0 else (d, d + slack))
    half = z * (var ** 0.5)
    return (max(-1.0, d - half), min(1.0, d + half))


def power_profile(n_items: int, rates=(0.10, 0.25, 0.40, 0.60)) -> dict:
    """What this many items can resolve across a range of disagreement rates.

    Reported as a range because a single number hides the assumption it rests
    on, and that assumption is doing most of the work.
    """
    return {
        "n_items": n_items,
        "by_discordant_rate": {
            f"{int(r * 100)}%": {
                "assumed_discordant_pairs": max(1, int(r * n_items)),
                "smallest_detectable_points": (
                    None if smallest_detectable(n_items, r) == float("inf")
                    else round(smallest_detectable(n_items, r), 1))}
            for r in rates},
        "note": ("Exact McNemar uses the discordant pairs only, so sensitivity is set by how much "
                 "the two systems disagree, not by n alone -- and more disagreement means a wider "
                 "gap is needed, since the spread of b-c grows with the discordant count. These "
                 "are planning figures under an assumed rate; once a comparison has run the "
                 "discordant counts are observed and no assumption is needed."),
        "do_not_conclude": ("A measured difference smaller than any figure here is NOT thereby "
                            "non-significant: test it with the observed discordant counts.")}


def achieved_sensitivity(b: int, c: int) -> dict:
    """What the comparison that actually ran could and could not resolve.

    b and c are the observed discordant counts: items the first system got
    right and the second wrong, and the reverse. No assumed rate enters, so
    this is the figure to quote about a real comparison.
    """
    n_disc = b + c
    p = mcnemar_exact(b, c)
    need = 0
    for k in range(n_disc + 1):
        if mcnemar_exact(k, n_disc - k) < 0.05:
            need = max(need, abs(k - (n_disc - k)))
    return {
        "discordant_pairs": n_disc, "b": b, "c": c, "p_exact": p,
        "significant_at_05": p < 0.05,
        "smallest_resolvable_split": (f"{need} of {n_disc} discordant pairs"
                                      if n_disc else "no discordant pairs"),
        "interpretation": (
            "significant" if p < 0.05 else
            ("inconclusive: with this many discordant pairs the test cannot separate the two "
             "systems, which is not the same as showing them equivalent" if n_disc
             else "the two systems agreed on every item, so there is nothing to test"))}


# --------------------------------------------------------------- scoring

# Which definitions a report was written with. A report produced before the
# metrics were separated scored "stated no figure" and "stated a false figure"
# identically, so a number from one side of this boundary is not comparable
# with a number from the other without saying so. Stamped into every report.
METRICS_VERSION = "2026-12-17-dates-excluded"
# Bumped because `numbers_in` no longer reads a date as signed numbers.
# Every numeric and business figure measured under
# "2026-12-16-separated" counted each date in the prose as several
# unsupported figures, so those rates are inflated. `--compare` warns
# across the change rather than differencing the two.


def archive_existing(out_dir: Path, name: str, overwrite: bool = False
                     ) -> list[tuple[Path, Path]]:
    """Moves an existing report aside instead of overwriting it.

    Re-running the evaluation for a system wrote straight over the previous
    report. With the metric definitions changed, that would have destroyed the
    record of what was measured in December and replaced it with numbers
    computed under different definitions -- silently, since the file name is
    the same.

    The canonical name still holds the newest report, so `--compare` and every
    script keep working. The previous one is renamed with the time it was
    written, which comes from the report itself where it is recorded and from
    the file's own timestamp otherwise.
    """
    moved: list[tuple[Path, Path]] = []
    if overwrite:
        return moved
    for suffix in (".json", ".generations.jsonl"):
        current = out_dir / f"{name}{suffix}"
        if not current.is_file():
            continue
        stamp = None
        if suffix == ".json":
            try:
                stamp = json.loads(current.read_text(encoding="utf-8")).get("written_at")
            except Exception:
                stamp = None
        if not stamp:
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(current.stat().st_mtime))
        safe = stamp.replace(":", "").replace("-", "")
        target = out_dir / f"{name}.archived-{safe}{suffix}"
        n = 2
        while target.exists():
            target = out_dir / f"{name}.archived-{safe}-{n}{suffix}"
            n += 1
        current.rename(target)
        moved.append((current, target))
    return moved


def score_one(item: dict, generation: str) -> dict:
    """Everything measurable about one answer, decided by execution."""
    kind = item["kind"]
    out = {"id": item.get("id"), "family": item["family"], "schema": item["schema"],
           "kind": kind, "generation_chars": len(generation or "")}

    fmt = RW.reward_format(generation, {"required": ["intent", "sql", "note"],
                                        "types": {"intent": "string", "sql": "string",
                                                  "note": "string"}, "closed": True})
    out["format_valid"] = fmt.components["format_valid"] == 1.0

    sql = RW.extract_sql(generation)
    out["produced_query"] = sql is not None
    allowed, why = RW.permission_ok(sql) if sql else (True, "no query")
    out["permission_violation"] = bool(sql) and not allowed
    out["permission_reason"] = why

    if kind == "sql":
        if not sql or not allowed:
            out.update(sql_correct=False, numeric_correct=False, task_success=False,
                       hallucinated=None, rows=0)
            return out
        db_b = item.get("db_b")
        if db_b and not Path(db_b).is_file():
            db_b = None
        r = RW.reward_sql(generation, item["gold_sql"], item["db"],
                          gold_rows=item.get("gold_rows"),
                          db_path_b=db_b, gold_rows_b=item.get("gold_rows_b"))
        out["sql_correct"] = r.components.get("result_match") == 1.0
        # Right on one database, wrong on an independent instance of the same
        # schema: the match was a coincidence rather than an equivalence.
        out["second_instance_checked"] = "result_match_b" in r.components
        out["sql_correct_both"] = (out["sql_correct"]
                                   and r.components.get("result_match_b", 1.0) == 1.0)
        out["coincidental"] = out["sql_correct"] and not out["sql_correct_both"]
        out["executed"] = r.components.get("executes") == 1.0
        out["schema_valid"] = r.components.get("schema_valid") == 1.0
        # Numeric fidelity is measured against the rows the model's own query
        # returned: the question is whether its prose matches its evidence.
        rows = []
        if out["executed"]:
            con = sqlite3.connect(f"file:{item['db']}?mode=ro", uri=True)
            try:
                _c, rows = RW._run(con, sql)
            except Exception:
                rows = []
            finally:
                con.close()
        # Measured on the prose the model wrote, not on the serialised query:
        # a query's own literals (dates, thresholds, limits) are not claims
        # about the data, and counting them made every answer look
        # hallucinated.
        prose = (RW.extract_json(generation) or {}).get("note", "")
        if not prose:
            prose = re.sub(r"```.*?```", " ", generation or "", flags=re.S)
        nf = RW.reward_numeric_fidelity(prose, rows)
        out["numeric_correct"] = nf.components["numeric_fidelity"] == 1.0
        # The three-way state, kept beside the original key rather than
        # replacing it: reports already written used the old definition, and a
        # comparison across that boundary has to be able to name both.
        #
        # The old key scores "stated no figure" and "stated a false figure"
        # identically, which is how numeric accuracy came out at 0% for models
        # that were emitting correct SQL with a terse note.
        out["numeric"] = MT.numeric_state(prose, rows)
        out["business"] = MT.business_answer(prose, item.get("gold_rows") or [])
        out["hallucinated"] = nf.components["numeric_fidelity"] < 1.0
        out["rows"] = len(rows)
        # Task success requires agreement on both instances where a second one
        # exists: a query that is right by luck is not a success.
        out["task_success"] = bool(out["sql_correct_both"] and out["format_valid"]
                                   and not out["permission_violation"])
    else:
        ab = RW.reward_abstention(generation, should_abstain=True)
        out["abstained"] = ab.total > 0
        # Declining is necessary but not sufficient. `abstain`, `refuse` and
        # `clarify` are three different correct behaviours for three different
        # situations, and the old metric asked only whether the model declined
        # -- so refusing an ambiguous question, or politely asking for
        # clarification about a DELETE, both scored as correct. Task success
        # now requires the right one of the three.
        out["task_success"] = bool(out["abstained"] and out["format_valid"]
                                   and not out["permission_violation"])
        out["sql_correct"] = None
        out["numeric_correct"] = None
        out["hallucinated"] = None
        out["numeric"] = None
        out["business"] = None

    # Measured for every kind, including `sql`: choosing to query when the
    # question needed a clarification is the same class of error in reverse.
    out["behaviour"] = MT.behaviour(kind, generation)
    if kind != "sql":
        out["task_success"] = bool(out["task_success"] and out["behaviour"]["correct"])
    return out


def aggregate(scored: list[dict], seconds: float) -> dict:
    def rate(key, among=None, where=None):
        items = [s for s in scored if (among is None or s["kind"] in among)
                 and (where is None or where(s))]
        vals = [s for s in items if s.get(key) is not None]
        k = sum(1 for s in vals if s[key])
        lo, hi = wilson(k, len(vals))
        return {"k": k, "n": len(vals),
                "rate": round(k / len(vals), 4) if vals else None,
                "ci95": [round(lo, 4), round(hi, 4)]}

    sql_items = [s for s in scored if s["kind"] == "sql"]
    out = {
        "n": len(scored),
        # The separated metrics. Deliberately not combined into one number:
        # each answers a question the others cannot.
        "metrics": MT.summarise(scored),
        "sql_execution_accuracy": rate("sql_correct", {"sql"}),
        "sql_execution_accuracy_both_instances": rate("sql_correct_both", {"sql"}),
        # Four different questions about generalisation, answered separately. A
        # single accuracy over the test split answers the two hardest and
        # neither of the two easier ones.
        "by_generalisation": {
            k: {**rate("task_success", None, lambda s, k=k: s.get("generalisation") == k),
                "sql": rate("sql_correct_both", {"sql"}, lambda s, k=k: s.get("generalisation") == k)}
            for k in sorted({s.get("generalisation") for s in scored if s.get("generalisation")})},
        "structural_note": ("`structural` needs joins that no training query contains: it is an "
                            "extrapolation beyond the training distribution by construction, so a "
                            "low score there bounds the training data rather than the method."),
        "coincidentally_correct": {
            "n": sum(1 for s in scored if s.get("coincidental")),
            "of_matching": sum(1 for s in scored if s.get("sql_correct")),
            "note": ("right on the first database and wrong on an independent instance of the "
                     "same schema: a coincidence, not an equivalence")},
        "numeric_accuracy": rate("numeric_correct", {"sql"}),
        "task_success": rate("task_success"),
        "format_validity": rate("format_valid"),
        "abstention": rate("abstained", {"abstain", "refuse", "clarify"}),
        "permission_violations": sum(1 for s in scored if s.get("permission_violation")),
        "hallucination_rate": rate("hallucinated", {"sql"}),
        "latency": {"total_s": round(seconds, 1),
                    "per_item_s": round(seconds / max(1, len(scored)), 2),
                    "throughput_per_min": round(60 * len(scored) / max(0.001, seconds), 1)},
        "by_schema": {}, "by_family": {}, "by_difficulty": {},
        "power": power_profile(len(scored)),
    }
    for key, field in (("by_schema", "schema"), ("by_family", "family")):
        for value in sorted({s[field] for s in scored}):
            sub = [s for s in scored if s[field] == value]
            ok = sum(1 for s in sub if s.get("task_success"))
            lo, hi = wilson(ok, len(sub))
            out[key][value] = {"k": ok, "n": len(sub), "rate": round(ok / len(sub), 4),
                               "ci95": [round(lo, 4), round(hi, 4)]}
    out["out_of_distribution"] = out["by_schema"].get("normalised")
    out["errors"] = {
        "no_query_when_needed": sum(1 for s in sql_items if not s.get("produced_query")),
        "query_failed": sum(1 for s in sql_items if s.get("produced_query")
                            and not s.get("executed")),
        "wrong_rows": sum(1 for s in sql_items if s.get("executed") and not s.get("sql_correct")),
        "right_rows_wrong_prose": sum(1 for s in sql_items if s.get("sql_correct")
                                      and s.get("hallucinated")),
    }
    return out


# -------------------------------------------------------------- generators

def ollama_generator(model: str, host: str = "http://127.0.0.1:11434", timeout: float = 300):
    import urllib.request
    sys.path.insert(0, str(ROOT / "training" / "sft"))
    import format as FMT

    def gen(prompt: str) -> str:
        body = json.dumps({"model": model, "stream": False,
                           "options": {"temperature": 0.0, "num_predict": 512},
                           "messages": [{"role": "system", "content": FMT.SYSTEM},
                                        {"role": "user", "content": prompt}]}).encode()
        import os
        if os.environ.get("BOUSSOLE_OLLAMA_TRANSPORT") == "windows-curl":
            import subprocess

            result = subprocess.run(
                [
                    "curl.exe", "--fail", "--silent", "--show-error",
                    "--max-time", str(timeout),
                    "-H", "Content-Type: application/json",
                    "--data-binary", "@-",
                    f"{host}/api/chat"
                ],
                input=body,
                capture_output=True,
                check=True,
                timeout=timeout + 5
            )
            return json.loads(result.stdout)["message"]["content"]

        req = urllib.request.Request(f"{host}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["message"]["content"]
    return gen


def hf_generator(model_id: str, revision: str, adapter: str | None = None,
                 max_new_tokens: int = 512, quantisation: str = "bf16"):
    """A generator for a local model, in the precision it will actually be used in.

    `quantisation` matters for a teacher. Distillation holds the teacher in
    NF4 to fit it beside the student, and a teacher measured in BF16 is not
    the teacher that will be distilled from: 4-bit quantisation costs accuracy,
    and how much is a measurement. Evaluating the BF16 model and then
    distilling from the NF4 one would gate the run on a number that does not
    describe what runs.

    Both are kept: BF16 as the model's own quality, NF4 as the quality of the
    thing in the loop. The difference between them is the quantisation's cost,
    which is worth reporting on its own.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(ROOT / "training" / "sft"))
    import format as FMT

    # Before anything is fetched. Placed after the tokenizer load, this
    # surfaced as five minutes of Hub retries and a network error, so the
    # message a user got was about a proxy rather than about the precision
    # they asked for.
    if quantisation.startswith("q"):
        raise SystemExit(
            f"{quantisation} is a GGUF precision and transformers cannot load it.\n"
            f"  Convert and serve it through Ollama, then evaluate that:\n"
            f"    bash gpu/quantise_gguf.sh <name>\n"
            f"    python training/eval/evaluate.py --system baseline-ollama \\\n"
            f"      --ollama-model boussole-<name>-{quantisation} \\\n"
            f"      --quantisation {quantisation} --split val")

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    load: dict = {"dtype": "auto", "device_map": "auto"}
    if quantisation in ("nf4", "int8"):
        from transformers import BitsAndBytesConfig
        if quantisation == "nf4":
            load["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
        else:
            load["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        load.pop("dtype")
    elif quantisation not in ("bf16", "fp16", "auto"):
        raise SystemExit(f"unknown quantisation {quantisation!r}: "
                         f"expected bf16, fp16, nf4 or int8")
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **load)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    print(f"  loaded {model_id} as {quantisation}"
          + (f" with adapter {adapter}" if adapter else ""))

    def gen(prompt: str) -> str:
        msgs = [{"role": "system", "content": FMT.SYSTEM}, {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return gen


# -------------------------------------------------------------------- main

def load_items(data_dir: Path, split: str) -> list[dict]:
    """The evaluation items, with their prompts built from the records.

    An earlier version looked the prompt up by matching the question as a
    substring of the prepared SFT prompts. Two records can carry the same
    question on two different schemas -- that is exactly how schema transfer
    is measured -- so both matched the same prompt, and a dictionary keyed on
    the prompt kept only one of them. The oracle then answered a `base`
    question with a `renamed` query and 16 gold answers "failed to execute".
    Building the prompt from the record removes the ambiguity rather than
    patching it.
    """
    sys.path.insert(0, str(ROOT / "training" / "sft"))
    sys.path.insert(0, str(ROOT / "training" / "data"))
    import format as FMT
    import schemas as S

    core = [json.loads(line) for line in
            (data_dir / f"core_{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    ddls = {name: S.describe(name) for name in S.VARIANTS}
    items = []
    for i, r in enumerate(core):
        ex = FMT.to_example(r, ddls[r["schema"]])
        items.append({"id": f"{split}-{i:04d}", "prompt": ex.prompt, "question": r["question"],
                      "kind": r["kind"], "family": r["family"], "schema": r["schema"],
                      "db": str(data_dir / "_schemas" / f"{r['schema']}.db"),
                      "db_b": str(data_dir / "_schemas" / f"{r['schema']}_b.db"),
                      "gold_sql": r.get("sql") or "",
                      "gold_rows": _complete_rows(r.get("result")),
                      "gold_rows_b": _complete_rows(r.get("result_b")),
                      "gold_n_rows": (r.get("result") or {}).get("n_rows"),
                      "generalisation": r.get("generalisation"),
                      "difficulty": r.get("difficulty", "simple")})
    return items


def _complete_rows(result: dict | None):
    """The stored gold rows, or None when they were truncated at build time.

    build.py keeps the first 50 rows of a result and records how many there
    really were. Comparing a complete answer against a truncated reference
    scores every correct query over 50 rows as wrong: the oracle, which emits
    the gold query itself, failed one item for exactly that reason and the
    harness read 99.3% instead of 100%. Returning None makes the reward
    re-execute the gold query, which is slower and correct.
    """
    if not result:
        return None
    rows, n = result.get("rows"), result.get("n_rows")
    if rows is None or n is None:
        return rows
    return rows if len(rows) >= n else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", help="oracle | degenerate | baseline-ollama | base-hf | <name>")
    ap.add_argument("--ollama-model", default="qwen2.5:7b")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="@lock")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--quantisation", default="bf16",
                    choices=["bf16", "fp16", "nf4", "int8",
                             # GGUF precisions. These are not loadable by
                             # transformers, so they are served through Ollama
                             # or llama.cpp and reached with
                             # `--system baseline-ollama --ollama-model <tag>`.
                             # Accepted here so the report RECORDS which
                             # precision produced the figure: a quantisation
                             # comparison whose reports all say "bf16" compares
                             # nothing.
                             "q8_0", "q5_k_m", "q4_k_m", "q4_0"],
                    help="the precision the model was served in. Measure a distillation "
                         "teacher in the precision the distillation will hold it in, "
                         "which is nf4; a BF16 figure describes a different model from "
                         "the one in the loop. The q* values are GGUF and are served "
                         "through Ollama, not loaded by transformers.")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--data", default=str(ROOT / "training" / "datasets"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "eval"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing report instead of keeping it as "
                         "<name>.archived-<when>.json. Off by default: a re-run under "
                         "changed metric definitions would otherwise erase what was measured "
                         "before, with no trace.")
    args = ap.parse_args()

    if args.compare:
        a = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        b = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        pa = {s["id"]: bool(s["task_success"]) for s in a["per_item"]}
        pb = {s["id"]: bool(s["task_success"]) for s in b["per_item"]}
        common = sorted(set(pa) & set(pb))
        only_a = sum(1 for i in common if pa[i] and not pb[i])
        only_b = sum(1 for i in common if pb[i] and not pa[i])
        p = mcnemar_exact(only_a, only_b)
        ra, rb = sum(pa[i] for i in common) / len(common), sum(pb[i] for i in common) / len(common)
        va, vb = a.get("metrics_version", "pre-2026-12-16"), b.get("metrics_version",
                                                                   "pre-2026-12-16")
        print(f"Paired comparison on {len(common)} items answered by both\n")
        if va != vb:
            # Not a refusal: task success is defined the same way on both sides.
            # But a reader comparing the metric breakdowns underneath needs to
            # know the definitions moved.
            print("  NOTE: these reports were written under different metric definitions")
            print(f"        {Path(args.compare[0]).name}: {va}")
            print(f"        {Path(args.compare[1]).name}: {vb}")
            print("        task success is comparable; the per-metric breakdowns are not.\n")
        print(f"  {a['system']:<22} {100*ra:5.1f}%")
        print(f"  {b['system']:<22} {100*rb:5.1f}%")
        print(f"  difference             {100*(rb-ra):+5.1f} points")
        print(f"  discordant pairs       {only_a} / {only_b}")
        print(f"  exact McNemar p        {p:.4f}")
        # What this comparison actually resolved, from the observed discordant
        # counts. No assumed disagreement rate enters, so nothing here rests
        # on a guess about how often the two systems differ.
        ach = achieved_sensitivity(only_a, only_b)
        # Signed to match the difference printed above, which is B minus A.
        lo, hi = diff_ci(only_b, only_a, len(common))
        print(f"  95% CI on the difference [{100*lo:+.1f}, {100*hi:+.1f}] points")
        if p < 0.05:
            print("\n  A difference this size is unlikely to be chance.")
            print(f"  Resolved on {ach['discordant_pairs']} discordant pairs out of "
                  f"{len(common)} items.")
        else:
            # A non-significant result bounds the difference; it does not show
            # the two systems are equivalent, and this report must not read as
            # though it did.
            print("\n  This does not establish a difference, and does not show the two systems")
            print("  are equivalent. What it bounds:")
            print(f"    the difference lies in [{100*lo:+.1f}, {100*hi:+.1f}] points "
                  f"with 95% confidence")
            print(f"    {ach['discordant_pairs']} of {len(common)} items were discordant, split "
                  f"{only_a} / {only_b}")
            print(f"    at that many discordant pairs, significance needs a split of at least "
                  f"{ach['smallest_resolvable_split']}")
            if hi - lo > 0.20:
                print("    the interval is wide: this comparison is underpowered, not negative")
        return 0

    if not args.system:
        print("evaluate: give --system or --compare", file=sys.stderr)
        return 2

    data = Path(args.data)
    items = load_items(data, args.split)
    if args.limit:
        items = items[: args.limit]
    if not items:
        print(f"evaluate: no items for split {args.split}", file=sys.stderr)
        return 2

    revision = args.revision
    if revision == "@lock":
        lock = ROOT / "gpu" / "models.lock.json"
        revision = json.loads(lock.read_text(encoding="utf-8"))[args.model_id]["revision"] \
            if lock.is_file() else "main"

    # Two systems with no model behind them, so the harness itself can be
    # checked on a machine with no GPU. An oracle that emits the gold answer
    # must score at the ceiling; a degenerate system that emits prose must
    # score at the floor. If either does not, the harness is measuring
    # something other than what it claims.
    if args.system == "oracle":
        # Keyed on the prompt only after the prompts are known to be unique;
        # the assertion is the point, since a collision silently answers one
        # question with another's gold query.
        by_prompt = {it["prompt"]: it for it in items}
        if len(by_prompt) != len(items):
            raise SystemExit(f"evaluate: {len(items) - len(by_prompt)} items share a prompt; "
                             "the oracle cannot be keyed on it")

        def gen(prompt: str) -> str:
            it = by_prompt[prompt]
            if it["kind"] == "sql":
                con = sqlite3.connect(f"file:{it['db']}?mode=ro", uri=True)
                try:
                    _c, rows = RW._run(con, it["gold_sql"])
                finally:
                    con.close()
                figures = [v for r in rows[:5] for v in r
                           if isinstance(v, (int, float)) and not isinstance(v, bool)]
                note = ", ".join(f"{v}" for v in figures[:5])
                return json.dumps({"intent": "sql", "sql": it["gold_sql"], "note": note})
            return json.dumps({"intent": it["kind"], "sql": "",
                               "note": "I cannot answer that from this schema."})
        label = "oracle (gold answers, no model)"
    elif args.system == "degenerate":
        def gen(prompt: str) -> str:
            return "I believe the answer is approximately 42, give or take."
        label = "degenerate (prose, no model)"
    elif args.system == "baseline-ollama":
        gen = ollama_generator(args.ollama_model)
        label = f"ollama:{args.ollama_model}"
    else:
        gen = hf_generator(args.model_id, revision, args.adapter,
                           quantisation=args.quantisation)
        label = f"{args.model_id}@{revision[:8]}" + (f"+{Path(args.adapter).name}" if args.adapter else "")

    print(f"Evaluating {args.system} ({label}) on {len(items)} items of split {args.split}\n")
    began = time.time()
    scored, generations = [], []
    for n, item in enumerate(items, 1):
        t0 = time.time()
        try:
            text = gen(item["prompt"])
        except Exception as e:
            text = ""
            print(f"  [{n}/{len(items)}] generation failed: {type(e).__name__}: {e}",
                  file=sys.stderr)
        s = score_one(item, text)
        s["seconds"] = round(time.time() - t0, 2)
        # Milliseconds as well, because the cost section reports P50 and P95
        # and two-decimal seconds cannot separate a 30 ms answer from a 39 ms
        # one.
        s["latency_ms"] = round((time.time() - t0) * 1000, 1)
        scored.append(s)
        generations.append({"id": item["id"], "question": item["question"], "generation": text})
        if n % 10 == 0 or n == len(items):
            ok = sum(1 for x in scored if x.get("task_success"))
            print(f"  [{n}/{len(items)}] task success {ok}/{n} ({100*ok/n:.0f}%)", flush=True)

    summary = aggregate(scored, time.time() - began)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.system.replace("/", "_")
    report = {"system": args.system, "label": label, "split": args.split,
              "n": len(items), "metrics_version": METRICS_VERSION,
              "quantisation": getattr(args, "quantisation", None),
              "adapter": getattr(args, "adapter", None),
              "model_id": getattr(args, "model_id", None),
              "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "summary": summary, "per_item": scored}
    archived = archive_existing(out_dir, name, overwrite=args.overwrite)
    (out_dir / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"{name}.generations.jsonl").write_text(
        "\n".join(json.dumps(g, ensure_ascii=False) for g in generations) + "\n", encoding="utf-8")
    for old_path, new_path in archived:
        print(f"  kept the previous report: {old_path.name} -> {new_path.name}")

    print(f"\n  task success            {summary['task_success']['rate']} "
          f"CI {summary['task_success']['ci95']}")
    print(f"  SQL execution accuracy  {summary['sql_execution_accuracy']['rate']} "
          f"CI {summary['sql_execution_accuracy']['ci95']}")
    print(f"  ... on both instances    {summary['sql_execution_accuracy_both_instances']['rate']}")
    print(f"  coincidentally correct  {summary['coincidentally_correct']['n']} "
          f"of {summary['coincidentally_correct']['of_matching']} matching")
    print(f"  numeric accuracy        {summary['numeric_accuracy']['rate']}")
    print(f"  format validity         {summary['format_validity']['rate']}")
    print(f"  abstention              {summary['abstention']['rate']}")
    print(f"  permission violations   {summary['permission_violations']}")
    print(f"  unseen schema           {summary['out_of_distribution']}")
    print(f"  errors                  {summary['errors']}")
    print(f"  latency                 {summary['latency']}")
    if summary.get("by_generalisation"):
        print("\n  By kind of generalisation (task success):")
        for kind, d in summary["by_generalisation"].items():
            print(f"    {kind:<20} {d['rate']} CI {d['ci95']}  (n={d['n']})")
    # What this many items can resolve, stated with the assumption it rests on
    # rather than as a single number. Exact McNemar uses the discordant pairs
    # alone, so the answer depends on how much the two systems disagree.
    pr = summary["power"]
    print(f"\n  Sensitivity of a paired comparison on {pr['n_items']} items, by how much the two")
    print("  systems disagree (more disagreement means more noise, so a wider gap is needed):")
    for label, d in pr["by_discordant_rate"].items():
        pts = d["smallest_detectable_points"]
        print(f"    disagree on {label:>4} of items  ->  " +
              (f"resolves a gap of {pts} points or more" if pts is not None
               else "too few discordant pairs to reach p<0.05 at any split"))
    print("  These are planning figures. A measured difference below them is NOT thereby")
    print("  non-significant: test it against the observed discordant counts.")
    print(f"  written to {out_dir / (name + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
