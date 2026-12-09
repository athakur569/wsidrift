"""Cluster-aware resampling shared by the output (S3) and performance (S4) monitors.

The unit that is permuted or resampled is the cluster id the caller passes (e.g. the patient), never the slide:
permute the unit the batches were assembled from, within any strata they were balanced on. When batches are
assembled from groups confined to one site, permuting slides lets the two sides' site mix vary more than it really
can, and the test over-alarms (P1e in the CAMELYON17 rehearsal, whose 'patients' are artificial groups).
Every statistic passed to ``cluster_permutation_test`` is recomputed from scratch on each permuted split, so nothing
in it depends on which batch was called the reference: the condition under which a permutation test is exact (a
lesson of the CAMELYON17 rehearsal).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from ._exact import _at_least
from .guards import finite


def _members(groups: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]


def smallest_p(n_permutations: int, n_ref: int, n_dep: int, symmetric: bool = False) -> float:
    """The p-value a cluster permutation test expects to give for the most extreme batch possible: the observed split
    beats every other split, yet the random permutations still reproduce it, or a split as extreme, at the rate
    ``f`` = (number of such splits) / C(n_ref + n_dep, n_ref), the number of distinct ways to split the clusters.

    That number is 1, or 2 when the statistic is ``symmetric`` (it takes the same value, or the same size, when the
    two batches swap: an energy distance, or any two-sided test here) and ``n_ref == n_dep``, since the split's mirror
    is then a split too. The expected p-value is (1 + n_permutations * f) / (1 + n_permutations): never below
    1 / (n_permutations + 1) or ``f``. Because p is a Monte Carlo estimate, a test whose expected p-value at the most
    extreme batch is not below its level flags, if at all, only by the luck of the draws."""
    f = (2 if symmetric and n_ref == n_dep else 1) / math.comb(n_ref + n_dep, n_ref)
    return (1 + n_permutations * f) / (1 + n_permutations)


def require_reachable(level: float, n_permutations: int, n_ref: int, n_dep: int, what: str,
                      symmetric: bool = False) -> None:
    """ValueError when a test flagging at p < ``level`` could never flag: the p-value it expects to give for the most
    extreme batch possible is not below the level (``smallest_p``). It would report "no signal" whatever the data, or
    flag only by the luck of its random permutations."""
    lowest = smallest_p(n_permutations, n_ref, n_dep, symmetric)
    if _at_least(lowest, level):
        raise ValueError(f"{what} could never flag: with {n_ref} and {n_dep} clusters and {n_permutations} "
                         f"permutations the p-value it expects for the most extreme batch possible is {lowest:.4g}, "
                         f"not below its level {level:.4g}. Use more permutations or larger batches (more clusters), "
                         "or a higher level.")


def cluster_permutation_test(stat: Callable[[np.ndarray, np.ndarray], float], ref: np.ndarray, dep: np.ndarray,
                             ref_groups: np.ndarray, dep_groups: np.ndarray, n_permutations: int = 999,
                             seed: int = 0, two_sided: bool = False,
                             alpha: float | None = None, symmetric: bool = False) -> tuple[float, float]:
    """Exact cluster permutation test of ``stat(ref, dep)``.

    Whole clusters are reassigned between the two batches, keeping the reference's number of clusters. Returns the
    observed statistic and the p-value (1 + #permuted ≥ observed) / (1 + n_permutations); with ``two_sided`` the
    comparison uses absolute values. ``alpha`` is the level the caller flags at (p < alpha): the test refuses
    (ValueError) when the p-value it expects for the most extreme batch possible is not below it, since it could then
    never flag (``smallest_p``). ``symmetric`` says the statistic takes the same value when the two batches swap (an
    energy distance); two-sided tests count as symmetric, since every two-sided statistic here changes only its sign
    when the batches swap.
    """
    ref, dep = finite(ref, "reference"), finite(dep, "batch")
    if len(ref) != len(np.asarray(ref_groups)) or len(dep) != len(np.asarray(dep_groups)):
        raise ValueError(f"one cluster id per slide: {len(ref)} reference values for {len(np.asarray(ref_groups))} "
                         f"ids, {len(dep)} batch values for {len(np.asarray(dep_groups))} ids")
    pooled = np.concatenate([ref, dep])
    groups = np.concatenate([np.char.add("r|", np.asarray(ref_groups).astype(str)),
                             np.char.add("d|", np.asarray(dep_groups).astype(str))])
    members = _members(groups)
    n_ref = len(np.unique(np.asarray(ref_groups).astype(str)))
    if n_ref < 2 or len(members) - n_ref < 2:
        raise ValueError("need at least 2 clusters in each batch")
    if alpha is not None:
        require_reachable(alpha, n_permutations, n_ref, len(members) - n_ref, "this test", symmetric or two_sided)
    obs = float(stat(ref, dep))
    if not np.isfinite(obs):
        raise ValueError("the statistic is NaN or infinite, so no p-value exists")
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_permutations):
        order = rng.permutation(len(members))
        a = np.concatenate([members[k] for k in order[:n_ref]])
        b = np.concatenate([members[k] for k in order[n_ref:]])
        s = float(stat(pooled[a], pooled[b]))
        if not np.isfinite(s):
            raise ValueError("the statistic is NaN or infinite on a permuted split, so no p-value exists")
        exceed += (abs(s) >= abs(obs)) if two_sided else (s >= obs)
    return obs, (1 + exceed) / (1 + n_permutations)


def cluster_bootstrap(values_fn: Callable[[np.ndarray], float], x: np.ndarray, groups: np.ndarray,
                      n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of ``values_fn(x[resampled rows])``, resampling whole clusters with replacement."""
    x = np.asarray(x)
    if len(x) != len(np.asarray(groups)):
        raise ValueError(f"one cluster id per slide: {len(x)} values for {len(np.asarray(groups))} ids")
    members = _members(groups)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        out[b] = values_fn(x[np.concatenate([members[k] for k in pick])])
    return out
