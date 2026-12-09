"""Exact comparison with a bound.

A drop, a rate or an interval's end is a difference, an average or a quantile of proportions, so it can equal its
bound exactly and still land on the wrong side in floating point: a specificity of 27 of 30 against 24 of 30 falls by
exactly 0.10, computed as 0.09999999999999998, and three families each alarming on 1 of 10 batches average
0.10000000000000002. A value within EXACT_TOL of a bound counts as equal to it. 1e-12 is far above the rounding error
of these values (about 1e-16) and far below the smallest gap between a bound and a value that is not equal to it at
any realistic sample size. NaN is never at least, at most or above a bound.
"""

from __future__ import annotations

EXACT_TOL = 1e-12                       # a value this close to a bound counts as equal to it


def _at_least(x, bound) -> bool:
    """x >= bound, a value equal to the bound included."""
    return x >= bound - EXACT_TOL


def _at_most(x, bound) -> bool:
    """x <= bound, a value equal to the bound included."""
    return x <= bound + EXACT_TOL


def _above(x, bound) -> bool:
    """x > bound strictly: a value equal to the bound, within EXACT_TOL, is not above it."""
    return x > bound + EXACT_TOL
