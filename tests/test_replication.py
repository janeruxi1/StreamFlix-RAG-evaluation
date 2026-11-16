"""The comparison between two question sets, on cases with known answers."""
import pytest

from src.evaluation.replication import (
    difference_of_estimates,
    includes_zero,
    independent_mean_difference,
    mcnemar_exact,
    newcombe_difference,
    recommendation_holds,
    smallest_detectable_count,
)


def test_newcombe_matches_the_published_example():
    # Newcombe (1998), method 10: 56/70 vs 48/80 -> 0.20, 95% CI 0.0524 to 0.3339.
    d, low, high = newcombe_difference(56, 70, 48, 80)
    assert d == pytest.approx(0.2)
    assert low == pytest.approx(0.0524, abs=5e-4)
    assert high == pytest.approx(0.3339, abs=5e-4)


def test_newcombe_behaves_at_a_clean_sweep():
    # The textbook interval has zero width here and would call this a difference.
    d, low, high = newcombe_difference(24, 25, 25, 25)
    assert d == pytest.approx(-0.04) and includes_zero(low, high)
    assert newcombe_difference(25, 25, 25, 25)[0] == 0.0
    with pytest.raises(ValueError):
        newcombe_difference(1, 0, 1, 2)


def test_independent_means_and_difference_of_estimates():
    same = [0.0, 1.0] * 50
    d, low, high = independent_mean_difference(same, same)
    assert d == 0 and includes_zero(low, high)
    d, low, high = independent_mean_difference([1.0] * 60, [0.0, 1.0] * 30)
    assert d == pytest.approx(0.5) and low > 0
    d, low, high = difference_of_estimates(0.10, 0.0, 0.20, 0.16, 0.10, 0.22)
    assert d == pytest.approx(-0.06) and includes_zero(low, high)
    assert not includes_zero(*difference_of_estimates(0.9, 0.85, 0.95, 0.1, 0.05, 0.15)[1:])


def test_mcnemar_exact_on_hand_computed_cases():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(6, 0) == pytest.approx(2 * 0.5 ** 6)      # 0.03125
    assert mcnemar_exact(0, 5) == pytest.approx(2 * 0.5 ** 5)      # 0.0625, not significant
    assert mcnemar_exact(15, 0) < 0.001


def test_smallest_detectable_count_is_the_boundary():
    x = smallest_detectable_count(25, 25, 25)
    assert x is not None and 0 < x < 25
    assert not includes_zero(*newcombe_difference(x, 25, 25, 25)[1:])
    assert includes_zero(*newcombe_difference(x + 1, 25, 25, 25)[1:])


def test_recommendation_rule_each_condition_can_fail():
    base = dict(cited_refused=25, naive_refused=10, n_unanswerable=25,
                only_cited_refused=15, only_naive_refused=0,
                cited_unsupported=3, cited_answered=76,
                refusal_floor=0.866804, unsupported_ceiling=0.071)
    assert recommendation_holds(**base)["holds"]
    low = recommendation_holds(**{**base, "cited_refused": 21, "only_cited_refused": 11})
    assert not low["holds"] and not low["checks"]["cited_refuses_enough"]
    tie = recommendation_holds(**{**base, "naive_refused": 23, "only_cited_refused": 2})
    assert not tie["checks"]["cited_safer_than_naive"]
    sloppy = recommendation_holds(**{**base, "cited_unsupported": 6})
    assert not sloppy["checks"]["cited_rarely_unsupported"]
    assert recommendation_holds(**{**base, "cited_unsupported": 5})["holds"]   # 6.6%
