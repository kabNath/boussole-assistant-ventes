#!/usr/bin/env python3
"""Checks on the statistics this project reports.

Written after a real defect: `smallest_detectable` took the LARGEST
significant split of the discordant pairs instead of the smallest, so it
returned the discordant count over n -- the assumed disagreement rate wearing
the label of a power calculation. At a 25% assumption on 139 items it reported
"about 24 points", and that figure was then used to dismiss smaller
differences as meaningless. The true figure is about 10 points.

Every check below is a property the reported statistic must have, not a
regression lock on current output.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402

PASS, FAIL = [], []


def check(label: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(label)
    print(f"  {'ok  ' if ok else 'FAIL'} {label}" + (f" -- {detail}" if detail and not ok else ""))


def main() -> int:
    print("Exact McNemar")
    check("a symmetric split is never significant", E.mcnemar_exact(10, 10) > 0.05)
    check("total separation is significant", E.mcnemar_exact(20, 0) < 0.001)
    check("no discordant pairs gives p = 1", E.mcnemar_exact(0, 0) == 1.0)
    check("the test is symmetric in its arguments",
          E.mcnemar_exact(17, 6) == E.mcnemar_exact(6, 17))
    check("a known case matches the binomial", abs(E.mcnemar_exact(24, 11) - 0.0410) < 0.002,
          f"{E.mcnemar_exact(24, 11):.4f}")

    print("\nSmallest detectable difference")
    # The defect this file exists for: the figure must not simply track the
    # assumed discordant rate.
    for rate in (0.10, 0.25, 0.40, 0.60):
        got = E.smallest_detectable(139, rate)
        check(f"at {int(rate*100)}% discordance it is not the discordance rate itself",
              abs(got - rate * 100) > 2.0, f"{got:.1f} vs {rate*100:.0f}")
    # The gap needed grows with the discordant count, because the spread of
    # b - c grows with it. Stated this way round because the docstring had it
    # backwards until it was checked against the numbers.
    vals = [E.smallest_detectable(139, r) for r in (0.10, 0.25, 0.40, 0.60)]
    check("more disagreement needs a wider gap", all(a < b for a, b in zip(vals, vals[1:], strict=False)),
          str([round(v, 1) for v in vals]))
    check("it grows roughly as the square root of the discordant count",
          2.0 < vals[3] / vals[0] < 3.0, f"ratio {vals[3]/vals[0]:.2f}")
    check("the reported split is genuinely significant",
          E.mcnemar_exact(24, 11) < 0.05 and E.mcnemar_exact(23, 12) > 0.05)
    check("too few pairs to ever reach p<0.05 is reported, not papered over",
          E.smallest_detectable(100, 0.04) == float("inf"),
          f"{E.smallest_detectable(100, 0.04)}")

    print("\nAchieved sensitivity (observed counts, no assumed rate)")
    a = E.achieved_sensitivity(24, 11)
    check("a significant comparison is reported as significant", a["significant_at_05"])
    b = E.achieved_sensitivity(6, 4)
    check("a null result is called inconclusive, not equivalent",
          not b["significant_at_05"] and "equivalent" in b["interpretation"]
          and "inconclusive" in b["interpretation"])
    c = E.achieved_sensitivity(0, 0)
    check("full agreement is reported as nothing to test",
          "nothing to test" in c["interpretation"])
    check("the discordant count is the observed one, not derived from n",
          E.achieved_sensitivity(3, 2)["discordant_pairs"] == 5)

    print("\nConfidence interval on the paired difference")
    lo, hi = E.diff_ci(20, 5, 100)
    check("the interval contains the point estimate", lo <= 0.15 <= hi, f"[{lo:.3f}, {hi:.3f}]")
    check("the interval has width", hi - lo > 0.01)
    lo2, hi2 = E.diff_ci(5, 20, 100)
    check("reversing the counts reverses the interval",
          abs(lo2 + hi) < 1e-9 and abs(hi2 + lo) < 1e-9, f"[{lo2:.3f}, {hi2:.3f}]")
    lo3, hi3 = E.diff_ci(139, 0, 139)
    check("complete separation does not report a point interval",
          hi3 - lo3 > 0.005, f"[{lo3:.4f}, {hi3:.4f}]")
    check("and stays inside the possible range", -1.0 <= lo3 <= hi3 <= 1.0)
    lo4, hi4 = E.diff_ci(0, 0, 139)
    check("full agreement gives a zero difference", lo4 == hi4 == 0.0)
    wide, narrow = E.diff_ci(8, 6, 50), E.diff_ci(80, 60, 500)
    check("a larger sample narrows the interval",
          (narrow[1] - narrow[0]) < (wide[1] - wide[0]))

    print("\nWilson interval")
    lo, hi = E.wilson(50, 100)
    check("it brackets the observed rate", lo < 0.5 < hi)
    lo, hi = E.wilson(100, 100)
    check("a perfect score does not give a zero-width interval", hi - lo > 0.01 and hi <= 1.0,
          f"[{lo:.4f}, {hi:.4f}]")
    lo, hi = E.wilson(0, 0)
    check("an empty sample does not divide by zero", lo == 0.0 and hi >= 0.0)

    print(f"\ntest_stats: {len(PASS)}/{len(PASS) + len(FAIL)} checks pass")
    if FAIL:
        print(f"\n{len(FAIL)} failure(s):")
        for f in FAIL:
            print(f"  - {f}")
        return 1
    print("test_stats: no reported statistic claims more than the data carries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
