"""Prescribe layer: label-free adjustments that may restore a deployed model's accuracy after drift.

None of these reads labels; whether they help is graded with labels by the study, never by the laboratory.

* ``quantile_matched_threshold``: move the operating threshold so the batch's positive rate equals the baseline's.
  Right when the scores shifted but the case mix did not; wrong when the case mix changed (fewer positive cases): then
  it manufactures positives. That failure is part of what the testbed measures.
* ``em_prevalence`` / ``prevalence_adjusted_threshold``: re-estimate the batch's prevalence from calibrated
  probabilities by expectation-maximisation (Saerens, Latinne & Decaestecker, Neural Computation 2002), and the
  threshold at which the prior-corrected probability equals the operating threshold. Assumes label shift (P(x|y)
  fixed), not covariate shift.
* ``restandardise``: align feature means and SDs of a batch to the baseline's (feature-level adaptation; needs access
  to the model's input features, so it belongs to a separate, model-access class).
"""

from __future__ import annotations

import numpy as np

from .guards import finite, probabilities


def quantile_matched_threshold(baseline_probs: np.ndarray, batch_probs: np.ndarray, threshold: float = 0.5) -> float:
    rate = float(np.mean(probabilities(baseline_probs, "baseline") >= threshold))
    b = probabilities(batch_probs, "batch")
    if rate <= 0:
        return float(np.nextafter(b.max(), np.inf))
    if rate >= 1:
        return float(b.min())
    return float(np.quantile(b, 1 - rate, method="higher"))


def _prevalence(v: float, name: str) -> float:
    """A prevalence strictly between 0 and 1, or ValueError (a value above 1 is likely a percentage)."""
    v = float(v)
    if not (0 < v < 1):
        hint = f"; {v:g} looks like a percentage: pass {v / 100:g}" if 1 < v < 100 else ""
        raise ValueError(f"{name} must lie strictly between 0 and 1, got {v:g}{hint}")
    return v


def em_prevalence(batch_probs: np.ndarray, train_prevalence: float, n_iter: int = 200, tol: float = 1e-8) -> float:
    """EM estimate of a batch's positive prevalence from posteriors calibrated at ``train_prevalence``
    (strictly between 0 and 1)."""
    train_prevalence = _prevalence(train_prevalence, "the baseline prevalence")
    p = np.clip(probabilities(batch_probs, "batch"), 1e-9, 1 - 1e-9)
    pi0, pi = train_prevalence, float(np.mean(p))
    for _ in range(n_iter):
        w1, w0 = pi / pi0 * p, (1 - pi) / (1 - pi0) * (1 - p)
        new = float(np.mean(w1 / (w1 + w0)))
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    return pi


def prevalence_adjusted_threshold(train_prevalence: float, batch_prevalence: float, threshold: float = 0.5) -> float:
    """Threshold on the original probability at which the prior-corrected probability equals ``threshold``. Both
    prevalences lie strictly between 0 and 1."""
    train_prevalence = _prevalence(train_prevalence, "the baseline prevalence")
    batch_prevalence = _prevalence(batch_prevalence, "the batch prevalence")
    a = batch_prevalence / train_prevalence
    b = (1 - batch_prevalence) / (1 - train_prevalence)
    return float(threshold * b / (a * (1 - threshold) + threshold * b))


def restandardise(batch_features: np.ndarray, baseline_mean: np.ndarray, baseline_std: np.ndarray,
                  eps: float = 1e-6) -> np.ndarray:
    x = finite(batch_features, "batch features")
    mu, sd = x.mean(0), x.std(0) + eps
    return (x - mu) / sd * (np.asarray(baseline_std) + eps) + np.asarray(baseline_mean)
