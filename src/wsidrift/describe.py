"""Describe layer: what kind of change is this? Label-free.

A batch's drift profile is the standardised mean shift of each image statistic against the baseline. Its kind is the
nearest template, where templates are profiles a laboratory can make itself by applying known damage (blur, compression,
stain drift, and so on) to its own baseline slides, with no labels and no data from the batch.

It names the nearest kind of damage among those simulated; it does not establish the cause. A change unlike any template
still gets a nearest one, which is why the similarity is reported and a floor is applied.

The floor does not make a name trustworthy. In the CAMELYON17 rehearsal, on batches with no change, similarity reached
0.94 (median 0.66), above that of every real hospital, so 17 of 25 no-change batches would be named at the default floor.
The magnitude separated most hospitals from no change, so read it first: it can suggest that the images moved, not what
moved them. A name is a suggestion for what to inspect, unvalidated on real slides.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .guards import finite


def drift_profile(baseline: np.ndarray, batch: np.ndarray) -> np.ndarray:
    """Per-statistic mean shift of ``batch`` in units of the baseline's standard deviation."""
    b, x = finite(baseline, "baseline"), finite(batch, "batch")
    return (x.mean(0) - b.mean(0)) / (b.std(0) + 1e-9)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


@dataclass
class Description:
    kind: str | None
    similarity: float
    magnitude: float
    top_statistics: list[tuple[str, float]]
    similarities: dict[str, float]


def describe(profile: np.ndarray, templates: dict[str, np.ndarray], names: list[str] | None = None, top: int = 3,
             min_similarity: float = 0.5) -> Description:
    """Nearest template by cosine similarity. ``kind`` is None when no template reaches ``min_similarity``."""
    p = np.asarray(profile, float)
    names = names if names is not None else [f"statistic_{i}" for i in range(len(p))]
    if len(names) != len(p):
        raise ValueError("one name per statistic")
    sims = {k: _cosine(p, np.asarray(v, float)) for k, v in templates.items()}
    best = max(sims, key=sims.get) if sims else None
    order = np.argsort(-np.abs(p))[:top]
    kind = best if best is not None and sims[best] >= min_similarity else None
    return Description(kind, sims.get(best, float("nan")) if best is not None else float("nan"),
                       float(np.linalg.norm(p)), [(names[i], float(p[i])) for i in order], sims)
