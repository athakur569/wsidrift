"""S7 (per-slide review flags): is this particular slide unlike the validated baseline?

The unit is the single unlabelled slide (the object a pathologist can act on: "review this one"). Each slide gets a
conformal p-value (the share of baseline slides at least as strange) and is flagged when p < α. Under no change the
flag rate is at most α by construction, provided the strangeness score treats baseline and new slides the same way:
it must be a fixed function, not one fitted on the baseline itself (in-sample baseline scores are smaller, which would
inflate every flag, the same trap as a projection fitted on one batch). Two scores are provided:

* ``low_confidence``: 1 − probability of the predicted class at the operating threshold;
* ``EmbeddingDistance``: Mahalanobis distance of a slide's feature vector from a fixed external distribution (e.g. the
  model's training slides), in that distribution's principal components.
"""

from __future__ import annotations

import numpy as np

from ._exact import _at_least
from .guards import finite, probabilities


def low_confidence(probs: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    p = probabilities(probs, "probabilities")
    return 1 - np.where(p >= threshold, p, 1 - p)


class EmbeddingDistance:
    """Mahalanobis distance in the top principal components of a fixed external set (Ledoit-Wolf-style shrinkage)."""

    def __init__(self, n_components: int = 50, shrinkage: float = 0.1):
        self.n_components, self.shrinkage = n_components, shrinkage

    def fit(self, external: np.ndarray) -> "EmbeddingDistance":
        x = finite(external, "external features")
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-8
        z = (x - self.mu) / self.sd
        k = min(self.n_components, z.shape[0] - 1, z.shape[1])
        self.v = np.linalg.svd(z, full_matrices=False)[2][:k].T
        y = z @ self.v
        cov = np.cov(y, rowvar=False)
        cov = (1 - self.shrinkage) * cov + self.shrinkage * np.trace(cov) / k * np.eye(k)
        self.prec, self.center = np.linalg.inv(cov), y.mean(0)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        y = (finite(x, "slide features") - self.mu) / self.sd @ self.v - self.center
        return np.sqrt(np.einsum("ij,jk,ik->i", y, self.prec, y))


def conformal_pvalues(baseline_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Conservative conformal p-value of each score (larger = stranger) against the baseline scores."""
    b = np.sort(finite(baseline_scores, "baseline scores"))
    s = finite(scores, "scores")
    n_ge = len(b) - np.searchsorted(b, s, side="left")
    return (1 + n_ge) / (1 + len(b))


class SlideFlagger:
    """S7. ``fit`` on baseline slides' strangeness scores; ``flag`` returns per-slide p-values and flags (p < α)."""

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def fit(self, baseline_scores: np.ndarray) -> "SlideFlagger":
        """Refuses (ValueError) a baseline too small for any slide to be flagged: the smallest p-value is
        1 / (n + 1), and a slide is flagged only below α."""
        b = finite(baseline_scores, "baseline scores")
        if _at_least(1 / (len(b) + 1), self.alpha):
            raise ValueError(f"S7 could never flag a slide: with {len(b)} baseline slides the smallest p-value is "
                             f"1/{len(b) + 1} = {1 / (len(b) + 1):.4g}, not below α = {self.alpha:.4g}. It needs at "
                             f"least {int(np.floor(1 / self.alpha))} baseline slides.")
        self._b = b
        return self

    def flag(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = conformal_pvalues(self._b, scores)
        return p, p < self.alpha
