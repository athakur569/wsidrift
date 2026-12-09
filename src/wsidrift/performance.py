"""S4 (label-free performance estimation): has the deployed model probably got worse on this batch?

Reads the model's calibrated probabilities (the model developer calibrates them, e.g. by temperature scaling, as part
of shipping the model) for a validated baseline batch and a deployment batch, plus a cluster id per slide. Never
reads labels. Estimates, for each batch:

* **AC**, average confidence: expected accuracy if the probabilities are calibrated, the mean probability of the
  predicted class at the operating threshold t (p if p ≥ t, else 1 − p; equal to max(p, 1 − p) when t = 0.5);
* **soft sensitivity / specificity** at the operating threshold t: Σ p·1[p ≥ t] / Σ p and Σ (1−p)·1[p < t] / Σ (1−p),
  the calibrated probabilities standing in for the unknown labels;
* **ATC**, average thresholded confidence (Garg et al., ICLR 2022) without labels: the confidence threshold at which
  the baseline's fraction above it equals the baseline's AC; the batch estimate is its fraction above that threshold.

An estimated drop (baseline minus batch) is flagged when an exact cluster-permutation test of the drop rejects at α
(one-sided) and the point estimate reaches a pre-set minimum (``min_drop``; a drop equal to it reaches it, compared
exactly: 0.95 to 0.90 is a drop of 0.05, though it computes as 0.04999...). Each estimator is its own method with its
own alarm; a cluster-bootstrap interval of each drop is reported alongside, not used for the alarm (percentile
intervals are too narrow with few clusters). All of these rest on the probabilities staying calibrated under the
shift, exactly what fails silently under some shifts; the testbed measures when.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._exact import _at_least
from .clusters import cluster_bootstrap, cluster_permutation_test
from .guards import probabilities


def predicted_class_probability(p: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    p = np.asarray(p, float)
    return np.where(p >= threshold, p, 1 - p)


def average_confidence(p: np.ndarray, threshold: float = 0.5) -> float:
    return float(np.mean(predicted_class_probability(p, threshold)))


def soft_sensitivity(p: np.ndarray, threshold: float = 0.5) -> float:
    p = np.asarray(p, float)
    return float(np.sum(p * (p >= threshold)) / max(np.sum(p), 1e-12))


def soft_specificity(p: np.ndarray, threshold: float = 0.5) -> float:
    p = np.asarray(p, float)
    return float(np.sum((1 - p) * (p < threshold)) / max(np.sum(1 - p), 1e-12))


def atc_threshold(p_baseline: np.ndarray, threshold: float = 0.5) -> float:
    """Confidence threshold whose baseline exceedance fraction equals the baseline AC."""
    c = predicted_class_probability(p_baseline, threshold)
    return float(np.quantile(c, 1 - average_confidence(p_baseline, threshold)))


ESTIMATORS = ("accuracy_ac", "accuracy_atc", "sensitivity_soft", "specificity_soft")


@dataclass
class PerformanceResult:
    baseline: dict
    batch: dict
    drop: dict
    drop_low: dict
    p_value: dict = field(default_factory=dict)
    flagged: dict = field(default_factory=dict)

    @property
    def any_flag(self) -> bool:
        return any(self.flagged.values())


class PerformanceEstimator:
    """S4. ``fit`` on the baseline batch; ``score`` a deployment batch (estimates, drops, intervals, flags)."""

    def __init__(self, threshold: float = 0.5, min_drop: dict | None = None, alpha: float = 0.05,
                 n_boot: int = 2000, n_permutations: int = 999, seed: int = 0):
        self.threshold, self.alpha, self.n_boot, self.seed = threshold, alpha, n_boot, seed
        self.n_permutations = n_permutations
        self.min_drop = {"accuracy_ac": 0.05, "accuracy_atc": 0.05, "sensitivity_soft": 0.10,
                         "specificity_soft": 0.05, **(min_drop or {})}

    def _estimates(self, p: np.ndarray) -> dict:
        c = predicted_class_probability(p, self.threshold)
        return {"accuracy_ac": average_confidence(p, self.threshold), "accuracy_atc": float(np.mean(c > self._atc)),
                "sensitivity_soft": soft_sensitivity(p, self.threshold),
                "specificity_soft": soft_specificity(p, self.threshold)}

    def fit(self, baseline_probs: np.ndarray, baseline_groups: np.ndarray) -> "PerformanceEstimator":
        self._p0, self._g0 = probabilities(baseline_probs, "baseline"), np.asarray(baseline_groups)
        self._atc = atc_threshold(self._p0, self.threshold)
        self._est0 = self._estimates(self._p0)
        return self

    def estimate(self, batch_probs: np.ndarray) -> dict:
        return self._estimates(probabilities(batch_probs, "batch"))

    def score(self, batch_probs: np.ndarray, batch_groups: np.ndarray) -> PerformanceResult:
        p1, g1 = probabilities(batch_probs, "batch"), np.asarray(batch_groups)
        est1 = self._estimates(p1)
        drop = {k: self._est0[k] - est1[k] for k in ESTIMATORS}
        low, pval, flags = {}, {}, {}
        for i, k in enumerate(ESTIMATORS):
            if self.n_boot > 0:
                b0 = cluster_bootstrap(lambda x, k=k: self._estimates(x)[k], self._p0, self._g0, self.n_boot,
                                       self.seed + 2 * i)
                b1 = cluster_bootstrap(lambda x, k=k: self._estimates(x)[k], p1, g1, self.n_boot,
                                       self.seed + 2 * i + 1)
                low[k] = float(np.quantile(b0 - b1, self.alpha))
            else:                                   # no interval requested (e.g. many resampled batches)
                low[k] = float("nan")
            if k == "accuracy_atc":   # the ATC threshold is refitted on each permuted reference, so the test stays exact
                t = self.threshold
                stat = lambda a, b: float(np.mean(predicted_class_probability(a, t) > atc_threshold(a, t))
                                          - np.mean(predicted_class_probability(b, t) > atc_threshold(a, t)))
            else:
                stat = lambda a, b, k=k: self._estimates_plain(a)[k] - self._estimates_plain(b)[k]
            _, pval[k] = cluster_permutation_test(stat, self._p0, p1, self._g0, g1, self.n_permutations,
                                                  self.seed + 100 + i, alpha=self.alpha)
            flags[k] = bool(pval[k] < self.alpha and _at_least(drop[k], self.min_drop[k]))
        return PerformanceResult(self._est0, est1, drop, low, pval, flags)

    def _estimates_plain(self, p: np.ndarray) -> dict:
        """Estimators that do not depend on the baseline (for permutation statistics)."""
        return {"accuracy_ac": average_confidence(p, self.threshold), "sensitivity_soft": soft_sensitivity(p, self.threshold),
                "specificity_soft": soft_specificity(p, self.threshold)}
