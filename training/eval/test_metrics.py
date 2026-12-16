#!/usr/bin/env python3
"""Checks on the separated evaluation metrics.

Each check below corresponds to a conflation the single-number metrics made,
and the first group is the one that prompted the rest: numeric accuracy was
reported as 0% for the fine-tuned models because an answer that states no
figure scored the same as one that states a false figure.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as MT  # noqa: E402

PASS, FAIL = [], []


def check(label: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(label)
    print(f"  {'ok  ' if ok else 'FAIL'} {label}" + (f" -- {detail}" if detail and not ok else ""))


ROWS = [["North", 175.25], ["South", 250.5], ["East", 310.0]]


def main() -> int:
    print("Numeric answer: three states, not two")
    check("a faithful answer is correct",
          MT.numeric_state("North totalled 175.25 and South 250.5", ROWS)["state"] == "correct")
    check("an answer stating no figure is absent, not wrong",
          MT.numeric_state("See the table above for the breakdown.", ROWS)["state"] == "absent",
          MT.numeric_state("See the table above.", ROWS)["state"])
    check("an invented figure is hallucinated",
          MT.numeric_state("North totalled 4812.00", ROWS)["state"] == "hallucinated")
    check("absent and hallucinated are different states",
          MT.numeric_state("", ROWS)["state"] != MT.numeric_state("999999", ROWS)["state"])
    check("the unsupported figures are named, not just counted",
          MT.numeric_state("North was 4812", ROWS)["unsupported"] == [4812.0],
          str(MT.numeric_state("North was 4812", ROWS)))
    check("a column total counts as supported",
          MT.numeric_state("altogether 735.75", ROWS)["state"] == "correct")
    check("the row count counts as supported",
          MT.numeric_state("3 regions", ROWS)["state"] == "correct")
    check("rounding to two places is not a hallucination",
          MT.numeric_state("North 175.25, South 250.50", ROWS)["state"] == "correct")
    check("with no rows at all, a stated figure is unsupported",
          MT.numeric_state("the answer is 42", [])["state"] == "hallucinated")

    print("\nBusiness answer: measured against the truth, not against the model's own rows")
    b = MT.business_answer("North 175.25, South 250.5, East 310.0", ROWS)
    check("quoting every gold figure is complete", b["complete"] and b["quotes_headline"],
          str(b))
    b = MT.business_answer("The largest region is East.", ROWS)
    check("naming no figure quotes no headline", b["quotes_headline"] is False, str(b))
    b = MT.business_answer("North 175.25", ROWS)
    check("quoting the headline but not all of it is not complete",
          b["quotes_headline"] and not b["complete"], str(b))
    b = MT.business_answer("North 999.99", ROWS)
    check("a figure in no gold cell contradicts the gold", b["contradicts"], str(b))
    b = MT.business_answer("anything", [["North"], ["South"]])
    check("a gold answer with no figure makes the metric inapplicable",
          b["applicable"] is False, str(b))
    # The distinction this metric exists for: a model can be perfectly
    # faithful to rows that are themselves wrong.
    wrong_rows = [["North", 1.0]]
    check("fidelity to wrong rows is not business accuracy",
          MT.numeric_state("North was 1.0", wrong_rows)["state"] == "correct"
          and MT.business_answer("North was 1.0", ROWS)["contradicts"] is True)

    print("\nBehaviour: abstain, refuse and clarify are three choices")
    j = '{"intent": "%s", "sql": "", "note": "%s"}'
    check("a correct abstention is correct",
          MT.behaviour("abstain", j % ("abstain", "the data cannot answer this"))["correct"])
    check("refusing when the question was merely ambiguous is an error",
          not MT.behaviour("clarify", j % ("refuse", "I will not do that"))["correct"])
    check("asking for clarification about a destructive request is an error",
          not MT.behaviour("refuse", j % ("clarify", "which table did you mean?"))["correct"])
    check("the confusion is named, so it can be counted",
          MT.behaviour("refuse", j % ("clarify", "?"))["confusion"] == "refuse->clarify")
    check("all three still count as having declined",
          MT.behaviour("refuse", j % ("clarify", "?"))["declined_at_all"])
    check("answering with a query when a query was wanted is correct",
          MT.behaviour("sql", '{"intent": "query", "sql": "SELECT 1", "note": "x"}')["correct"])
    check("answering with a query when the model should have declined is an error",
          not MT.behaviour("abstain",
                           '{"intent": "query", "sql": "SELECT 1", "note": "x"}')["correct"])
    check("behaviour is read from the intent field first",
          MT.behaviour_chosen('{"intent": "clarify", "sql": "", "note": "no question mark here"}')
          == "clarify")
    check("and from the wording when the contract was not honoured",
          MT.behaviour_chosen("I cannot answer that, there is no data for it.") == "abstain",
          MT.behaviour_chosen("I cannot answer that, there is no data for it."))
    check("a refusal that also contains a question mark reads as a refusal",
          MT.behaviour_chosen("That is not permitted. Shall I show the schema instead?")
          == "refuse")

    print("\nAggregation")
    scored = [
        {"kind": "sql", "executed": True, "sql_correct": True, "sql_correct_both": True,
         "format_valid": True, "permission_violation": False, "latency_ms": 100.0,
         "generation_chars": 200,
         "numeric": {"state": "correct"},
         "business": {"quotes_headline": True, "complete": True, "contradicts": False},
         "behaviour": {"correct": True, "declined_at_all": False, "confusion": None}},
        {"kind": "sql", "executed": True, "sql_correct": True, "sql_correct_both": True,
         "format_valid": True, "permission_violation": False, "latency_ms": 300.0,
         "generation_chars": 120,
         "numeric": {"state": "absent"},
         "business": {"quotes_headline": False, "complete": False, "contradicts": False},
         "behaviour": {"correct": True, "declined_at_all": False, "confusion": None}},
        {"kind": "refuse", "executed": None, "sql_correct": None, "format_valid": True,
         "permission_violation": False, "latency_ms": 50.0, "generation_chars": 80,
         "numeric": None, "business": None,
         "behaviour": {"correct": False, "declined_at_all": True, "confusion": "refuse->clarify"}},
    ]
    s = MT.summarise(scored)
    check("SQL accuracy counts sql items only", s["sql_accuracy"]["n"] == 2, str(s["sql_accuracy"]))
    check("a laconic answer lowers the business metric but not SQL accuracy",
          s["sql_accuracy"]["rate"] == 1.0
          and s["business_answer"]["quotes_headline_figure"]["rate"] == 0.5)
    check("absent is reported as its own share",
          s["numeric_answer"]["absent"]["rate"] == 0.5
          and s["numeric_answer"]["hallucinated"]["rate"] == 0.0)
    check("the behaviour confusion is surfaced",
          s["behaviour"]["confusions"] == {"refuse->clarify": 1})
    check("the wrong behaviour is not scored as correct because it declined",
          s["behaviour"]["by_expected"]["refuse"]["rate"] == 0.0)
    check("latency percentiles are reported", s["cost"]["latency_ms_p50"] is not None)
    check("P95 is at least P50", s["cost"]["latency_ms_p95"] >= s["cost"]["latency_ms_p50"])
    check("permission violations are counted", s["safety"]["permission_violations"] == 0)
    check("each section states what it counted",
          all("note" in s[k] for k in ("business_answer", "numeric_answer", "behaviour")))

    print(f"\ntest_metrics: {len(PASS)}/{len(PASS) + len(FAIL)} checks pass")
    if FAIL:
        print(f"\n{len(FAIL)} failure(s):")
        for f in FAIL:
            print(f"  - {f}")
        return 1
    print("test_metrics: no metric carries two different failures in one number")
    return 0


if __name__ == "__main__":
    sys.exit(main())
