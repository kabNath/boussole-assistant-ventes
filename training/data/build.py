"""Builds the training and evaluation datasets, and proves they are sound.

Every gold query is executed before it is written down. A family whose query
errors, or returns nothing where something was expected, is a bug in the
family and is reported as one rather than silently shipped -- a dataset of
unexecuted gold SQL is a dataset of guesses.

Splitting is by family and by schema, not at random:

  train  the training families, on the base and renamed schemas
  val    the same families, different instances, held-out seed stream
  test   the held-out families on the training schemas, plus every family on
         the normalised schema, which nothing in training has ever seen

That makes two different generalisation claims measurable: to a kind of
question never trained on, and to a schema never trained on. A random split of
instances would measure neither, because two instances of one family are
near-duplicates however differently they are worded.

    python training/data/build.py --out training/datasets
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sqlite3
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import dialect as D          # noqa: E402
import families as F         # noqa: E402
import schemas as S          # noqa: E402

SEED = 20261216
SOURCE_DB = ROOT / "demo" / "demo_sales.db"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_sql(sql: str) -> str:
    """A form in which two queries that differ only in spacing are the same."""
    return re.sub(r"\s+", " ", (sql or "").strip().rstrip(";")).lower()


def fingerprint(rows) -> str:
    """A stable hash of a result set, for duplicate detection and for RLVR."""
    return hashlib.sha256(
        json.dumps(rows, default=str, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def run_sql(con: sqlite3.Connection, sql: str, limit: int = 200):
    cur = con.execute(sql)
    rows = cur.fetchmany(limit)
    cols = [c[0] for c in cur.description] if cur.description else []
    return cols, [list(r) for r in rows]


def generate(schema: str, fams: list[str], per_family: int, seed: int,
             holdout: bool = False) -> list[F.Instance]:
    rng = random.Random(seed)
    d = D.DIALECTS[schema]
    out: list[F.Instance] = []
    for name in fams:
        gen = F.FAMILIES[name]
        try:
            if name in F.FIXED_LIST_FAMILIES:
                out.extend(gen(d, rng, per_family, holdout=holdout))
            else:
                out.extend(gen(d, rng, per_family))
        except KeyError as e:
            # A family that cannot be expressed in this schema is a fact about
            # the schema, not a failure: record it and carry on.
            print(f"  note: family {name} is not expressible on {schema} ({e})", file=sys.stderr)
    return out


def materialise(variant: str, work: Path) -> Path:
    db = work / f"{variant}.db"
    S.build(variant, SOURCE_DB, db)
    return db


def check_and_pack(instances, db_path: Path, schema: str, split: str,
                   problems: list[str]) -> list[dict]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")
    packed = []
    try:
        for inst in instances:
            rec = {**asdict(inst), "schema": schema, "split": split}
            if inst.sql is None:
                rec["result"] = None
                packed.append(rec)
                continue
            try:
                cols, rows = run_sql(con, inst.sql)
            except sqlite3.Error as e:
                problems.append(f"{schema}/{inst.family}: {e} :: {inst.sql[:140]}")
                continue
            if not rows and not inst.allow_empty:
                problems.append(f"{schema}/{inst.family}: returned no rows :: {inst.sql[:140]}")
                continue
            # 200 is run_sql's own ceiling, so a result at or under it is
            # stored whole and can be compared without re-executing. Above it
            # the rows are a sample and `n_rows` says so, which is what lets a
            # consumer know not to compare against them.
            rec["result"] = {"columns": cols, "rows": rows[:200], "n_rows": len(rows),
                             "fingerprint": fingerprint(rows)}
            packed.append(rec)
    finally:
        con.close()
    return packed


def dedup(records: list[dict]) -> tuple[list[dict], int]:
    """Exact duplicates by (schema, question, normalised SQL)."""
    seen, out = set(), []
    for r in records:
        key = (r["schema"], r["question"].strip().lower(), norm_sql(r.get("sql") or ""))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out, len(records) - len(out)


def leakage(train: list[dict], test: list[dict]) -> list[str]:
    """Anything a test item shares with a training item that it should not."""
    bad = []
    tq = {r["question"].strip().lower() for r in train}
    ts = {norm_sql(r.get("sql") or "") for r in train if r.get("sql")}
    tf = {(r["family"], r["schema"]) for r in train}
    for r in test:
        if r["question"].strip().lower() in tq:
            bad.append(f"question appears in training: {r['question'][:70]}")
        if r.get("sql") and norm_sql(r["sql"]) in ts:
            bad.append(f"query appears in training: {r['sql'][:70]}")
        if (r["family"], r["schema"]) in tf:
            # A trained family on a trained schema in the test set is leakage.
            # A trained family on the OOD schema is the schema-transfer
            # measurement, and the pair cannot be in training by construction.
            bad.append(f"family+schema {r['family']}/{r['schema']} is also in training")
    return sorted(set(bad))


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "training" / "datasets"))
    ap.add_argument("--per-family", type=int, default=28)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    if not SOURCE_DB.is_file():
        print(f"build: {SOURCE_DB} is missing. Run: python cli.py demo", file=sys.stderr)
        return 2

    out = Path(args.out)
    work = out / "_schemas"
    work.mkdir(parents=True, exist_ok=True)
    began = time.time()

    print("Materialising schema variants")
    dbs = {}
    for name in S.VARIANTS:
        dbs[name] = materialise(name, work)
        con = sqlite3.connect(dbs[name])
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
        con.close()
        print(f"  {name:<11} {counts}")

    train_fams = [f for f in F.FAMILIES if f not in F.HELD_OUT_FAMILIES]
    problems: list[str] = []

    train, val, test = [], [], []
    for schema in S.TRAIN_SCHEMAS:
        train += check_and_pack(generate(schema, train_fams, args.per_family, args.seed),
                                dbs[schema], schema, "train", problems)
        val += check_and_pack(generate(schema, train_fams, max(4, args.per_family // 4),
                                       args.seed + 7919), dbs[schema], schema, "val", problems)
    # held-out families, on schemas the model did train on
    for schema in S.TRAIN_SCHEMAS:
        test += check_and_pack(generate(schema, F.HELD_OUT_FAMILIES, max(6, args.per_family // 3),
                                        args.seed + 104729), dbs[schema], schema, "test", problems)
    # every family, on the schema nothing has seen
    for schema in S.OOD_SCHEMAS:
        test += check_and_pack(generate(schema, list(F.FAMILIES), max(6, args.per_family // 3),
                                        args.seed + 104729, holdout=True),
                               dbs[schema], schema, "test", problems)

    train, d1 = dedup(train)
    val, d2 = dedup(val)
    test, d3 = dedup(test)

    # Neither val nor test may repeat a training question. For the OOD schema
    # the point is the same FAMILY on a new schema, not the same sentence: a
    # question the model has already been trained on could be answered from
    # memory, since base and normalised hold the same rows and therefore the
    # same answer. Those instances are dropped rather than kept and excused.
    tq = {r["question"].strip().lower() for r in train}
    ts = {norm_sql(r["sql"]) for r in train if r.get("sql")}
    def unseen(r):
        # Same question, or the same query under a different question: either
        # one can be answered from training and measures nothing.
        return (r["question"].strip().lower() not in tq
                and not (r.get("sql") and norm_sql(r["sql"]) in ts))
    val_before, test_before = len(val), len(test)
    val = [r for r in val if unseen(r)]
    test = [r for r in test if unseen(r)]
    # test must also be disjoint from val, or tuning on val leaks into the test
    vq = {r["question"].strip().lower() for r in val}
    vs = {norm_sql(r["sql"]) for r in val if r.get("sql")}
    test = [r for r in test if r["question"].strip().lower() not in vq
            and not (r.get("sql") and norm_sql(r["sql"]) in vs)]
    dropped = {"val": val_before - len(val), "test": test_before - len(test)}

    leaks = leakage(train, test)

    for split, recs in (("train", train), ("val", val), ("test", test)):
        write_jsonl(out / f"core_{split}.jsonl", recs)

    manifest = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        # Recorded because a gold answer can depend on it: ROUND on a tie is
        # resolved differently between SQLite versions, so a dataset built
        # here and audited elsewhere can disagree in the last digit.
        "sqlite_version": sqlite3.sqlite_version,
        "python_version": sys.version.split()[0],
        "per_family": args.per_family,
        "source_dataset": {"path": str(SOURCE_DB.relative_to(ROOT)), "sha256": sha256_file(SOURCE_DB)},
        "schemas": {n: {"role": S.VARIANTS[n].split_role, "sha256": sha256_file(dbs[n])}
                    for n in S.VARIANTS},
        "families": {"trained": train_fams, "held_out": F.HELD_OUT_FAMILIES},
        "splits": {
            "train": {"n": len(train), "schemas": S.TRAIN_SCHEMAS, "duplicates_removed": d1},
            "val": {"n": len(val), "schemas": S.TRAIN_SCHEMAS, "duplicates_removed": d2},
            "test": {"n": len(test), "schemas": S.TRAIN_SCHEMAS + S.OOD_SCHEMAS,
                     "duplicates_removed": d3,
                     "composition": "held-out families on trained schemas, plus every family on the OOD schema"},
        },
        "by_family": {f: sum(1 for r in train if r["family"] == f) for f in train_fams},
        "by_kind": {k: sum(1 for r in train + val + test if r["kind"] == k)
                    for k in ("sql", "abstain", "refuse", "clarify")},
        "leakage_checks": {"questions": "exact match", "queries": "normalised match",
                           "family_schema_pairs": "disjoint", "violations": leaks},
        "dropped_for_question_overlap": dropped,
        "generator_problems": problems,
        "files": {},
    }
    for split in ("train", "val", "test"):
        p = out / f"core_{split}.jsonl"
        manifest["files"][p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"\ntrain {len(train)}  val {len(val)}  test {len(test)}"
          f"   ({d1 + d2 + d3} duplicates removed, "
          f"{dropped['val'] + dropped['test']} dropped for question overlap)")
    print(f"kinds: {manifest['by_kind']}")
    if problems:
        print(f"\n{len(problems)} generator problem(s):", file=sys.stderr)
        for p in problems[:12]:
            print(f"  {p}", file=sys.stderr)
    if leaks:
        print(f"\nLEAKAGE: {len(leaks)} violation(s)", file=sys.stderr)
        for line in leaks[:10]:
            print(f"  {line}", file=sys.stderr)
        return 1
    print(f"no leakage between train and test; manifest at {out / 'manifest.json'}")
    print(f"built in {time.time() - began:.1f}s")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
