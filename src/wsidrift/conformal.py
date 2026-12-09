"""S6 (conformal monitoring, 0.3.0): distribution-free guarantees instead of empirical distances or point estimates.

Two label-free monitors for a binary slide classifier with probabilities p:

* ``ConformalSetMonitor``: the model developer calibrates a split-conformal quantile ``qhat`` once, on their own
  labelled calibration data (``conformal_quantile`` takes the nonconformity scores 1 − p(true class), already computed
  by the developer). At deployment, each slide's 1 − α prediction set is {y : 1 − p(y) ≤ qhat}; for a binary model it
  holds one class, both, or none. The monitor compares the fraction of non-singleton sets in a batch with the
  baseline's (exact cluster permutation). More ambiguous or empty sets mean the model is less certain than when it
  was validated.
* ``ConformalMartingale`` (for a stream): each new unit (a patient, whose slides are correlated) gets a conformal
  p-value against the baseline units' scores; under no change the p-values are (approximately, with a fixed baseline)
  uniform; a simple-mixture power martingale grows when they are not, and an alarm at 1/α is anytime-valid by Ville's
  inequality (exactly so only for an online reference; with a fixed baseline the guarantee is asymptotic; the testbed
  measures the realised false-alarm rate).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clusters import cluster_permutation_test
from .guards import finite, finite_value, probabilities


def conformal_quantile(nonconformity: np.ndarray, alpha: float = 0.10) -> float:
    """Split-conformal quantile of the developer's calibration scores (1 − p(true class)) for 1 − α coverage: the
    ⌈(n + 1)(1 − α)⌉-th smallest score. Refuses (ValueError) a calibration set too small for that rank to exist
    (n < (1 − α)/α, e.g. under 9 scores at α = 0.10); the quantile is then infinite, every prediction set would hold
    both classes, and the monitor could never flag."""
    s = np.sort(finite(nonconformity, "nonconformity scores"))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        raise ValueError(f"{n} calibration scores are too few for {1 - alpha:.0%} coverage: the quantile is the "
                         f"{k}-th smallest score. Use at least {int(np.ceil((1 - alpha) / alpha))} scores.")
    return float(s[k - 1])


def set_sizes(probs: np.ndarray, qhat: float) -> np.ndarray:
    """Size (0, 1 or 2) of each binary prediction set {y : 1 − p(y) ≤ qhat}."""
    p = np.asarray(probs, float)
    return (1 - p <= qhat).astype(int) + (p <= qhat).astype(int)


@dataclass
class ConformalSetResult:
    nonsingleton_baseline: float
    nonsingleton_batch: float
    p_value: float
    flagged: bool


class ConformalSetMonitor:
    """S6a. ``qhat`` comes from the model developer's calibration; ``fit`` on baseline probabilities; ``score`` a batch."""

    def __init__(self, qhat: float, alpha: float = 0.05, n_permutations: int = 999, seed: int = 0):
        self.qhat, self.alpha, self.n_permutations, self.seed = qhat, alpha, n_permutations, seed

    def fit(self, baseline_probs: np.ndarray, baseline_groups: np.ndarray) -> "ConformalSetMonitor":
        self._p0, self._g0 = probabilities(baseline_probs, "baseline"), np.asarray(baseline_groups)
        return self

    def score(self, batch_probs: np.ndarray, batch_groups: np.ndarray) -> ConformalSetResult:
        q = self.qhat
        stat = lambda a, b: np.mean(set_sizes(b, q) != 1) - np.mean(set_sizes(a, q) != 1)
        p1 = probabilities(batch_probs, "batch")
        obs, pv = cluster_permutation_test(stat, self._p0, p1, self._g0, np.asarray(batch_groups),
                                           self.n_permutations, self.seed, two_sided=True, alpha=self.alpha)
        return ConformalSetResult(float(np.mean(set_sizes(self._p0, q) != 1)), float(np.mean(set_sizes(p1, q) != 1)),
                                  pv, bool(pv < self.alpha))


def conformal_pvalue(reference_scores: np.ndarray, score: float, u: float) -> float:
    """Smoothed conformal p-value of ``score`` (larger = stranger) against ``reference_scores``; u ~ U(0, 1)."""
    r = np.asarray(reference_scores, float)
    score = finite_value(score, "score")
    return float((np.sum(r > score) + u * (np.sum(r == score) + 1)) / (len(r) + 1))


class ConformalMartingale:
    """S6b. Simple-mixture power martingale over conformal p-values of stream units against a fixed baseline.

    ``fit`` takes one strangeness score per baseline unit (e.g. per patient: the drop of mean confidence below the
    baseline median, or any label-free score); ``update`` takes the next unit's score and returns the martingale value;
    ``alarmed`` once it reaches 1/α.
    """

    EPSILONS = np.linspace(0.05, 0.95, 19)

    def __init__(self, alpha: float = 0.01, seed: int = 0):
        self.alpha, self.rng = alpha, np.random.default_rng(seed)

    def fit(self, baseline_scores: np.ndarray) -> "ConformalMartingale":
        self._ref = finite(baseline_scores, "baseline scores")
        self._logm = np.zeros(len(self.EPSILONS))
        self.log_value, self.value, self.alarmed, self.n = 0.0, 1.0, False, 0
        return self

    def update(self, score: float) -> float:
        p = max(conformal_pvalue(self._ref, score, self.rng.random()), 1e-12)
        e = self.EPSILONS
        self._logm += np.log(e) + (e - 1) * np.log(p)
        top = float(self._logm.max())                            # log of the mixture, computed without overflow
        self.log_value = top + float(np.log(np.mean(np.exp(self._logm - top))))
        self.value = float(np.exp(min(self.log_value, 700.0)))
        self.n += 1
        self.alarmed = self.alarmed or self.log_value >= np.log(1 / self.alpha)
        return self.value


class OnlineConformalMartingale(ConformalMartingale):
    """S6b, exchangeability-valid version: each new unit's conformal p-value is computed against the baseline units AND
    every earlier stream unit, and the unit then joins the reference. Under exchangeability of the whole sequence the
    p-values are independent and uniform, so the martingale's 1/α alarm is valid at any stopping time (Vovk); the
    fixed-reference ``ConformalMartingale`` is only asymptotically so."""

    def update(self, score: float) -> float:
        value = super().update(score)
        self._ref = np.append(self._ref, score)
        return value
