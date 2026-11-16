"""Does a result hold on a second, independently written question set?

Two different questions are asked of every headline number, and they
have different answers:

  consistent   the second set's number is within sampling error of the
               golden set's. Tested with an interval for the difference
               between two INDEPENDENT samples; "consistent" means the
               interval includes zero.
  decision     the recommendation still follows from the second set
               alone, by a rule written before the run.

A small second set makes "consistent" easy to pass, because wide
intervals include zero. `smallest_detectable_count` says how far a
number has to move before this comparison would notice, and that is
reported next to every verdict.
"""
from __future__ import annotations

from math import comb

import numpy as np

from src.evaluation.decision import wilson_interval


def newcombe_difference(x1: int, n1: int, x2: int, n2: int,
                        z: float = 1.96) -> tuple[float, float, float]:
    """p1 - p2 for two independent proportions, with Newcombe's interval.

    Built from each sample's Wilson interval, so it behaves at 0% and
    100%, where the textbook formula returns a zero-width interval and
    would call 25 of 25 against 24 of 25 a significant difference.
    """
    if n1 <= 0 or n2 <= 0:
        raise ValueError("both samples need at least one observation")
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson_interval(x1, n1, z)
    l2, u2 = wilson_interval(x2, n2, z)
    d = p1 - p2
    low = d - ((p1 - l1) ** 2 + (u2 - p2) ** 2) ** 0.5
    high = d + ((u1 - p1) ** 2 + (p2 - l2) ** 2) ** 0.5
    return round(d, 6), round(max(-1.0, low), 6), round(min(1.0, high), 6)


def independent_mean_difference(a: list[float], b: list[float], n_boot: int = 2000,
                                alpha: float = 0.05,
                                seed: int = 42) -> tuple[float, float, float]:
    """mean(a) - mean(b) for two independent samples, bootstrap interval.

    Each sample is resampled on its own: the two sets hold different
    questions, so there is no pairing to keep.
    """
    if not a or not b:
        raise ValueError("nothing to compare")
    a_, b_ = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boot = (a_[rng.integers(0, len(a_), size=(n_boot, len(a_)))].mean(axis=1)
            - b_[rng.integers(0, len(b_), size=(n_boot, len(b_)))].mean(axis=1))
    return (round(float(a_.mean() - b_.mean()), 6),
            round(float(np.percentile(boot, 100 * alpha / 2)), 6),
            round(float(np.percentile(boot, 100 * (1 - alpha / 2))), 6))


def difference_of_estimates(d_new: float, lo_new: float, hi_new: float,
                            d_ref: float, lo_ref: float, hi_ref: float,
                            z: float = 1.96) -> tuple[float, float, float]:
    """d_new - d_ref when each estimate comes with its own 95% interval.

    Used where the golden set's per-question values are not on record,
    only its estimate and interval. Each standard error is read back
    from its interval's width, and the two are independent.
    """
    se = (((hi_new - lo_new) / (2 * z)) ** 2 + ((hi_ref - lo_ref) / (2 * z)) ** 2) ** 0.5
    d = d_new - d_ref
    return round(d, 6), round(d - z * se, 6), round(d + z * se, 6)


def includes_zero(low: float, high: float) -> bool:
    return low <= 0.0 <= high


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p-value for paired yes/no outcomes.

    Only the pairs where the two arms disagree carry information. Under
    no difference each disagreement is a coin flip.
    """
    n = only_first + only_second
    if n == 0:
        return 1.0
    k = min(only_first, only_second)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def smallest_detectable_count(x_ref: int, n_ref: int, n_new: int) -> int | None:
    """The highest count in the new set, below the reference rate, that
    this comparison would flag as inconsistent. None if no count would.

    This is the comparison's blind spot stated as a number: any result
    between this count and the reference rate passes as "consistent".
    """
    for x in range(int(n_new * x_ref / n_ref), -1, -1):
        _, low, high = newcombe_difference(x, n_new, x_ref, n_ref)
        if not includes_zero(low, high):
            return x
    return None


def recommendation_holds(cited_refused: int, naive_refused: int, n_unanswerable: int,
                         only_cited_refused: int, only_naive_refused: int,
                         cited_unsupported: int, cited_answered: int,
                         refusal_floor: float, unsupported_ceiling: float) -> dict:
    """The decision rule, applied to the second set alone.

    "Pilot `cited`, never ship `naive`" holds if all three are true:

      1. `cited` declines at least `refusal_floor` of the unanswerable
         questions
      2. `cited` declines more of them than `naive`, exact McNemar
         p < 0.05
      3. no more than `unsupported_ceiling` of `cited`'s answers to
         answerable questions carry an unsupported claim
    """
    rate = cited_refused / n_unanswerable if n_unanswerable else 0.0
    p = mcnemar_exact(only_cited_refused, only_naive_refused)
    unsupported = cited_unsupported / cited_answered if cited_answered else 1.0
    checks = {
        "cited_refuses_enough": rate >= refusal_floor,
        "cited_safer_than_naive": cited_refused > naive_refused and p < 0.05,
        "cited_rarely_unsupported": unsupported <= unsupported_ceiling,
    }
    return {"checks": checks, "holds": all(checks.values()),
            "cited_refusal_rate": round(rate, 6), "mcnemar_p": round(p, 6),
            "cited_unsupported_rate": round(unsupported, 6)}
