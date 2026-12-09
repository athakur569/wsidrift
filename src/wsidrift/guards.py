"""Refuse input a monitor cannot read.

A NaN that reaches a permutation test makes the observed statistic NaN. Every comparison with NaN is false, so no
permuted value counts as exceeding it and the p-value comes out as the smallest possible: a failed slide reads as the
strongest drift signal there is (seen in the CAMELYON17 rehearsal). A failed slide is not evidence about the batch,
so the monitors stop and name it. They do not drop it, because a run of failed slides may be what needs attention.
"""

from __future__ import annotations

import numpy as np


def _rows(bad: np.ndarray, ids) -> str:
    where = np.flatnonzero(bad)
    names = [str(ids[i]) if ids is not None else f"row {i}" for i in where[:5]]
    more = f" and {len(where) - 5} more" if len(where) > 5 else ""
    return f"{len(where)} of {len(bad)} ({', '.join(names)}{more})"


def finite(x, name: str, ids=None) -> np.ndarray:
    """``x`` as a float array, or ValueError naming the rows that hold NaN or infinite values."""
    a = np.asarray(x, float)
    if a.size == 0:
        raise ValueError(f"{name}: empty")
    bad = ~np.isfinite(a).reshape(len(a), -1).all(1)
    if bad.any():
        raise ValueError(f"{name}: NaN or infinite values in {_rows(bad, ids)}. A failed slide is not evidence of "
                         "drift: find out why it failed, then rerun without it.")
    return a


def finite_value(v: float, name: str) -> float:
    """One number from a stream, or ValueError."""
    v = float(v)
    if not np.isfinite(v):
        raise ValueError(f"{name}: NaN or infinite. A failed unit is not evidence of drift.")
    return v


def probabilities(p, name: str, ids=None) -> np.ndarray:
    """``p`` as a float array, or ValueError if a value is not a probability."""
    a = finite(p, name, ids)
    bad = ((a < 0) | (a > 1)).reshape(len(a), -1).any(1)
    if bad.any():
        raise ValueError(f"{name}: values outside 0 to 1 in {_rows(bad, ids)}. "
                         "These look like logits or percentages, not probabilities.")
    return a


def _number(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


_UNSET = object()


def settings(alpha=_UNSET, threshold=_UNSET, n_permutations=_UNSET) -> None:
    """ValueError unless each setting given is usable: a false-alarm rate ``alpha`` strictly between 0 and 1, a finite
    ``threshold`` from 0 to 1 and a positive whole number of permutations. A NaN alpha makes every "p < alpha" false,
    so the check would report no signal whatever the data; an alpha of 1 or more, or a threshold outside 0 to 1, has
    no meaning."""
    if alpha is not _UNSET and not (_number(alpha) and 0 < alpha < 1):
        raise ValueError(f"alpha must be a false-alarm rate strictly between 0 and 1, such as 0.05; got {alpha}")
    if threshold is not _UNSET and not (_number(threshold) and 0 <= threshold <= 1):
        raise ValueError(f"threshold must be the model's operating threshold, a probability from 0 to 1; got "
                         f"{threshold}")
    whole = isinstance(n_permutations, (int, np.integer)) and not isinstance(n_permutations, (bool, np.bool_))
    if n_permutations is not _UNSET and not (whole and n_permutations >= 1):
        raise ValueError(f"permutations must be a positive whole number, such as 1999; got {n_permutations}")


def binary(x, name: str, ids=None) -> np.ndarray:
    """``x`` as a float array of 0s and 1s (a model's calls, or labels), or ValueError. A 0.7 is not a call: rounding
    it, or casting it to an integer, would make one up."""
    a = finite(x, name, ids)
    bad = ~np.isin(a, (0.0, 1.0)).reshape(len(a), -1).all(1)
    if bad.any():
        raise ValueError(f"{name}: values other than 0 and 1 in {_rows(bad, ids)}. Pass 0/1 calls or labels, not "
                         "probabilities.")
    return a
