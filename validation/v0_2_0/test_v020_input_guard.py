"""0.2.0: a failed slide stops a monitor and never reads as drift.

In the 0.1 line one NaN gave Tier 1 its smallest possible p-value. The same mechanism reached the CAMELYON17 rehearsal's
hospital 2 in Stage A. Simulated data only.
"""

import numpy as np
import pytest

from wsidrift.monitor.divergence import Tier1Monitor
from wsidrift.monitor.embedding import Tier2Monitor
from wsidrift.output import OutputMonitor
from wsidrift.performance import PerformanceEstimator
from wsidrift.slide_flags import EmbeddingDistance, SlideFlagger, low_confidence

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(60, 8)), rng.normal(size=(40, 8))
G, H = np.arange(60) // 2, np.arange(40) // 2
P, Q = rng.beta(.5, 2, 60), rng.beta(.5, 2, 40)


def spoiled(a, value=np.nan):
    b = a.copy()
    b[(0, 0) if b.ndim == 2 else 0] = value
    return b


FEATURES = {
    "s1 reference": lambda: Tier1Monitor(n_permutations=9).fit(spoiled(X), G),
    "s1 batch": lambda: Tier1Monitor(n_permutations=9).fit(X, G).score(spoiled(Y), H),
    "tier 2 reference": lambda: Tier2Monitor().fit(spoiled(X), groups=G),
    "tier 2 batch": lambda: Tier2Monitor().fit(X, groups=G).score(spoiled(Y), groups=H),
    "s7 embedding distance": lambda: EmbeddingDistance(4).fit(X).score(spoiled(Y)),
    "s7 flagger": lambda: SlideFlagger().fit(P).flag(spoiled(Q)),
}
PROBS = {
    "s3 baseline": lambda v: OutputMonitor(n_permutations=9).fit(spoiled(P, v), G),
    "s3 batch": lambda v: OutputMonitor(n_permutations=9).fit(P, G).score(spoiled(Q, v), H),
    "s4 baseline": lambda v: PerformanceEstimator(n_boot=0, n_permutations=9).fit(spoiled(P, v), G),
    "s4 batch": lambda v: PerformanceEstimator(n_boot=0, n_permutations=9).fit(P, G).score(spoiled(Q, v), H),
    "s7 low confidence": lambda v: low_confidence(spoiled(Q, v)),
}


@pytest.mark.parametrize("call", FEATURES.values(), ids=FEATURES.keys())
def test_a_nan_is_refused_on_features_and_scores(call):
    with pytest.raises(ValueError, match="NaN or infinite"):
        call()


@pytest.mark.parametrize("call", PROBS.values(), ids=PROBS.keys())
def test_a_nan_probability_is_refused(call):
    with pytest.raises(ValueError, match="NaN or infinite"):
        call(np.nan)


@pytest.mark.parametrize("call", PROBS.values(), ids=PROBS.keys())
def test_a_logit_is_not_a_probability(call):
    with pytest.raises(ValueError, match="outside 0 to 1"):
        call(2.3)
