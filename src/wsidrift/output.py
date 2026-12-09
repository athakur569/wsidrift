"""S3 (output monitor): has the deployed model's output distribution moved away from its validated baseline?

Label-free by construction: it reads the model's probabilities for slides (or cases) and a cluster id per slide
(e.g. the patient), nothing else. Two exact cluster-permutation tests against a baseline batch:

* the energy distance between the two batches' logits (any change in the score distribution);
* the change in the fraction of slides the model calls positive at its operating threshold.

It detects that the input-output relationship has changed; it cannot by itself tell a degraded model from a changed
case mix (fewer positive cases also lowers the positive rate). That attribution is left to the laboratory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clusters import cluster_permutation_test
from .guards import probabilities


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def energy_distance_1d(a: np.ndarray, b: np.ndarray) -> float:
    """Energy distance between two 1-D samples: 2E|A−B| − E|A−A'| − E|B−B'| (V-statistic, ≥ 0)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))

    def mean_abs_within(x):
        n = len(x)
        return 2.0 * np.sum((2 * np.arange(n) - n + 1) * x) / (n * n)

    def mean_abs_between(x, y):
        allv = np.concatenate([x, y])
        lab = np.concatenate([np.zeros(len(x)), np.ones(len(y))])
        order = np.argsort(allv, kind="stable")
        v, lab = allv[order], lab[order]
        # sum over pairs (x_i, y_j) of |x_i - y_j| via running sums
        cx = np.cumsum(lab == 0); cy = np.cumsum(lab == 1)
        sx = np.cumsum(np.where(lab == 0, v, 0.0)); sy = np.cumsum(np.where(lab == 1, v, 0.0))
        tot = 0.0
        tot += np.sum(np.where(lab == 1, v * cx - sx, 0.0))      # y after x's
        tot += np.sum(np.where(lab == 0, v * cy - sy, 0.0))      # x after y's
        return tot / (len(x) * len(y))

    return float(2 * mean_abs_between(a, b) - mean_abs_within(a) - mean_abs_within(b))


@dataclass
class OutputResult:
    energy: float
    p_energy: float
    positive_rate_baseline: float
    positive_rate_batch: float
    p_positive_rate: float
    flagged: bool


class OutputMonitor:
    """S3. ``fit`` on the baseline batch's probabilities; ``score`` a deployment batch. α is split over the two tests,
    so each flags at p < α/2; ``score`` refuses (ValueError) a setting in which they could never flag."""

    def __init__(self, threshold: float = 0.5, alpha: float = 0.05, n_permutations: int = 999, seed: int = 0):
        self.threshold, self.alpha, self.n_permutations, self.seed = threshold, alpha, n_permutations, seed

    def fit(self, baseline_probs: np.ndarray, baseline_groups: np.ndarray) -> "OutputMonitor":
        self._p0 = probabilities(baseline_probs, "baseline")
        self._g0 = np.asarray(baseline_groups)
        if len(self._p0) != len(self._g0):
            raise ValueError("one cluster id per baseline slide")
        return self

    def score(self, batch_probs: np.ndarray, batch_groups: np.ndarray) -> OutputResult:
        p1, g1 = probabilities(batch_probs, "batch"), np.asarray(batch_groups)
        e, pe = cluster_permutation_test(lambda a, b: energy_distance_1d(_logit(a), _logit(b)), self._p0, p1,
                                         self._g0, g1, self.n_permutations, self.seed, alpha=self.alpha / 2,
                                         symmetric=True)
        t = self.threshold
        d, pr = cluster_permutation_test(lambda a, b: np.mean(b >= t) - np.mean(a >= t), self._p0, p1, self._g0, g1,
                                         self.n_permutations, self.seed + 1, two_sided=True, alpha=self.alpha / 2)
        flagged = pe < self.alpha / 2 or pr < self.alpha / 2
        return OutputResult(e, pe, float(np.mean(self._p0 >= t)), float(np.mean(p1 >= t)), pr, bool(flagged))
