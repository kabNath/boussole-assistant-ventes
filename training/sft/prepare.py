"""Writes the supervised examples, and reports what they contain.

    python training/sft/prepare.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training" / "data"))

import format as FMT       # noqa: E402
import schemas as S        # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "training" / "datasets"))
    ap.add_argument("--out", default=str(ROOT / "training" / "datasets" / "sft"))
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)

    ddls = {name: S.describe(name) for name in S.VARIANTS}
    totals = {}
    for split in ("train", "val", "test"):
        src = data / f"core_{split}.jsonl"
        if not src.is_file():
            print(f"prepare: {src} is missing. Run training/data/build.py", file=sys.stderr)
            return 2
        recs = FMT.load_jsonl(src)
        examples = FMT.build_split(recs, ddls)
        FMT.write_jsonl(out / f"{split}.jsonl", examples)
        kinds = Counter(e.meta["kind"] for e in examples)
        plens = [len(e.prompt) for e in examples]
        clens = [len(e.completion) for e in examples]
        totals[split] = {"n": len(examples), "kinds": dict(kinds),
                         "prompt_chars": {"min": min(plens), "median": sorted(plens)[len(plens)//2],
                                          "max": max(plens)},
                         "completion_chars": {"min": min(clens),
                                              "median": sorted(clens)[len(clens)//2],
                                              "max": max(clens)}}
        print(f"  {split:<5} {len(examples):>4} examples  "
              f"prompt~{totals[split]['prompt_chars']['median']}c  "
              f"completion~{totals[split]['completion_chars']['median']}c  {dict(kinds)}")

    # Every completion must be the JSON the system prompt demands, or the
    # model is being trained to produce something the application cannot parse.
    bad = 0
    for split in ("train", "val", "test"):
        for line in (out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            try:
                c = json.loads(obj["completion"])
                assert set(c) == {"intent", "sql", "note"}
                assert c["intent"] in ("sql", "abstain", "refuse", "clarify")
                assert (c["sql"] != "") == (c["intent"] == "sql")
            except Exception:
                bad += 1
    print(f"  completions that are not the required JSON: {bad}")
    (out / "summary.json").write_text(json.dumps({"splits": totals, "malformed": bad,
                                                  "system_prompt": FMT.SYSTEM}, indent=2) + "\n",
                                      encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
