"""A drop, a rate or an interval's end that equals its bound is compared as equal to it.

Differences and averages of proportions can equal a bound exactly and still miss it in floating point: 27/30 - 24/30 is
0.09999999999999998, 13/20 - 12/20 is 0.050000000000000044, and three rates of 1/10 average 0.10000000000000002.
"""

import numpy as np
import pytest

from wsidrift.alarm import EXACT_TOL, _above, _at_least, _at_most, _passes_floor, cap_line, dose_class
from wsidrift.performance import PerformanceEstimator

Y = np.r_[np.ones(20), np.zeros(30)].astype(int)       # 20 positive, 30 negative slides


def calls(pos_called_positive, neg_called_negative):
    return np.r_[np.ones(pos_called_positive), np.zeros(20 - pos_called_positive),
                 np.zeros(neg_called_negative), np.ones(30 - neg_called_negative)]


def test_a_specificity_drop_of_exactly_the_harm_bound_is_harmful():
    assert 27 / 30 - 24 / 30 < 0.10                    # the floating-point value misses the bound
    assert dose_class(Y, calls(20, 27), calls(20, 24)) == "harmful"


def test_a_sensitivity_drop_of_exactly_the_harmless_bound_is_harmless():
    assert 13 / 20 - 12 / 20 > 0.05                    # the floating-point value misses the bound
    # specificity rises 27/30 to 28/30, so balanced accuracy falls by under 0.02
    assert dose_class(Y, calls(13, 27), calls(12, 28)) == "harmless"


def test_a_drop_just_short_of_the_harm_bound_is_not_harmful():
    # sensitivity 18 of 20 to 17 of 20 falls 0.05, specificity 27 of 30 to 26 of 30 falls 0.033, balanced accuracy 0.042:
    # under every harm bound, over the balanced-accuracy harmless bound
    assert dose_class(Y, calls(18, 27), calls(17, 26)) == "ambiguous"


def test_a_drop_just_below_the_harm_bound_is_not_on_it():
    # specificity 2700 of 3000 to 2401 of 3000 falls 0.1 - 1/3000: under the bound by more than rounding
    y = np.r_[np.ones(20), np.zeros(3000)].astype(int)
    before = np.r_[np.ones(20), np.zeros(2700), np.ones(300)]
    after = np.r_[np.ones(20), np.zeros(2401), np.ones(599)]
    assert not _at_least(0.1 - 1 / 3000, 0.1)
    assert dose_class(y, before, after) == "ambiguous"


def test_s4_counts_a_drop_equal_to_its_minimum():
    # average confidence 0.95 to 0.90 is a drop of exactly 0.05, which computes as 0.04999...
    assert 0.95 - 0.90 < 0.05
    g = np.arange(40)
    res = PerformanceEstimator(n_boot=0, n_permutations=199).fit(np.full(40, 0.95), g).score(np.full(40, 0.90), g + 40)
    assert res.p_value["accuracy_ac"] < 0.05 and res.flagged["accuracy_ac"]


def test_a_line_at_exactly_the_cap_qualifies():
    family = np.repeat(["a", "b", "c", "harm"], 10)
    score = np.concatenate([np.r_[np.zeros(9), 1.0]] * 3 + [np.full(10, 2.0)])
    assert np.mean([0.1, 0.1, 0.1]) > 0.10               # the floating-point average misses the cap
    assert cap_line(score, family == "harm", family) == 0.0      # 1 of 10 harmless batches alarms in each family


def test_a_line_over_the_cap_does_not_qualify():
    family = np.repeat(["a", "b", "c", "harm"], 10)
    score = np.concatenate([np.r_[np.zeros(8), 1.0, 1.0]] * 3 + [np.full(10, 2.0)])
    assert cap_line(score, family == "harm", family) == 1.0      # at line 0.0, 20% of harmless batches alarm


@pytest.mark.parametrize("sep, lr, ok", [
    (1e-9, 2.0, True),
    (0.0, 2.0, False),                                   # separation's lower bound must be above 0
    (1e-15, 2.0, False),                                 # within the tolerance of 0 counts as 0
    (0.1, 2.0 - 1e-15, True),                            # LR+'s lower bound equal to 2 passes
    (0.1, 2.0 - 1e-9, False),
    (np.nan, 3.0, False),
    (0.1, np.nan, False),
])
def test_the_floor_compares_exactly(sep, lr, ok):
    assert _passes_floor(sep, lr, 0.0, 2.0) is ok


def test_the_comparisons():
    assert _at_least(0.1 - EXACT_TOL / 2, 0.1) and not _at_least(0.1 - 2 * EXACT_TOL, 0.1)
    assert _at_most(0.1 + EXACT_TOL / 2, 0.1) and not _at_most(0.1 + 2 * EXACT_TOL, 0.1)
    assert not _above(EXACT_TOL / 2, 0.0) and _above(2 * EXACT_TOL, 0.0)
    assert not _at_least(np.nan, 0.0) and not _at_most(np.nan, 0.0) and not _above(np.nan, 0.0)
