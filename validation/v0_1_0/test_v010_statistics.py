"""0.1 line: statistical claims, on simulated features. No slides needed, so this proves nothing about pathology data.

Claims: Tier 1 and Tier 2 hold their false-alarm rate on independent samples and detect a clear shift. The documented
limits are tested as limits: on correlated tiles the tile-level test false-alarms, and PyPI 0.1.1 has no way around it.
"""

import importlib.metadata as md
import importlib.util
import inspect

import numpy as np
import pytest

from wsidrift.monitor.divergence import Tier1Monitor
from wsidrift.monitor.embedding import Tier2Monitor

VERSION = md.version("wsidrift")
IS_010 = VERSION == "0.1.0"
ALPHA, R = 0.05, 120
MARGIN = 3 * np.sqrt(ALPHA * (1 - ALPHA) / R)        # three Monte Carlo standard errors
HAS_GROUPS = "groups" in inspect.signature(Tier1Monitor.fit).parameters
HAS_GUARD = importlib.util.find_spec("wsidrift.guards") is not None   # main, since the fix; never the PyPI 0.1 releases
no_guard = pytest.mark.skipif(HAS_GUARD, reason="main refuses non-finite input, see test_main_refuses_a_nan")
calibrated = pytest.mark.skipif(IS_010, reason="0.1.0 has fixed thresholds, see test_literal_010_false_alarms")


def clustered(rng, n_slides, per_slide, dim, effect=2.0):
    """Tiles with slide effects and no shift: tiles of one slide resemble each other, as real tiles do."""
    centres = rng.normal(0, effect, (n_slides, dim))
    x = np.repeat(centres, per_slide, axis=0) + rng.standard_normal((n_slides * per_slide, dim))
    return x, np.repeat(np.arange(n_slides), per_slide)


@pytest.mark.skipif(not IS_010, reason="records a defect of the literal 0.1.0 release")
def test_literal_010_false_alarms_on_nearly_every_null():
    """PyPI 0.1.0's default Tier 1 thresholds are fixed guesses: it flags samples from the same distribution."""
    rng = np.random.default_rng(0)
    flags = [Tier1Monitor().fit(rng.standard_normal((200, 8))).score(rng.standard_normal((100, 8))).flagged
             for _ in range(30)]
    assert np.mean(flags) >= 0.9


@calibrated
def test_tier1_holds_alpha_on_independent_samples():
    rng = np.random.default_rng(1)
    flags = []
    for i in range(R):
        t = Tier1Monitor(alpha=ALPHA, n_permutations=99, seed=i).fit(rng.standard_normal((100, 6)))
        flags.append(t.score(rng.standard_normal((50, 6))).flagged)
    assert np.mean(flags) <= ALPHA + MARGIN


@calibrated
def test_tier1_detects_a_clear_shift():
    rng = np.random.default_rng(2)
    flags = []
    for i in range(30):
        t = Tier1Monitor(alpha=ALPHA, n_permutations=99, seed=i).fit(rng.standard_normal((100, 6)))
        flags.append(t.score(rng.standard_normal((50, 6)) + 0.7).flagged)
    assert np.mean(flags) >= 0.9


@calibrated
def test_known_limit_tile_level_test_false_alarms_on_correlated_tiles():
    """The limitation in the README: ignoring clusters, Tier 1 alarms far above alpha with no shift at all."""
    rng = np.random.default_rng(3)
    flags = []
    for i in range(40):
        ref, _ = clustered(rng, 12, 10, 6)
        dep, _ = clustered(rng, 6, 10, 6)
        flags.append(Tier1Monitor(alpha=ALPHA, n_permutations=99, seed=i).fit(ref).score(dep).flagged)
    assert np.mean(flags) >= 0.5


@pytest.mark.skipif(not HAS_GROUPS, reason="`groups` is on main, not in PyPI 0.1.1")
def test_cluster_level_test_holds_alpha_on_correlated_tiles():
    rng = np.random.default_rng(4)
    flags = []
    for i in range(R):
        ref, g0 = clustered(rng, 12, 10, 6)
        dep, g1 = clustered(rng, 6, 10, 6)
        t = Tier1Monitor(alpha=ALPHA, n_permutations=99, seed=i).fit(ref, groups=g0)
        flags.append(t.score(dep, groups=g1).flagged)
    assert np.mean(flags) <= ALPHA + MARGIN


@calibrated
def test_tier2_holds_alpha_on_independent_samples():
    rng = np.random.default_rng(5)
    flags = []
    for i in range(R):
        t = Tier2Monitor(alpha=ALPHA, n_bootstrap=400, seed=i).fit(rng.standard_normal((300, 8)))
        flags.append(t.score(rng.standard_normal((80, 8))).flagged)
    assert np.mean(flags) <= ALPHA + MARGIN


@calibrated
def test_tier2_detects_a_clear_shift():
    rng = np.random.default_rng(6)
    flags = []
    for i in range(30):
        t = Tier2Monitor(alpha=ALPHA, n_bootstrap=400, seed=i).fit(rng.standard_normal((300, 8)))
        flags.append(t.score(rng.standard_normal((80, 8)) + 1.0).flagged)
    assert np.mean(flags) >= 0.9


@calibrated
def test_same_seed_same_answer():
    rng = np.random.default_rng(7)
    ref, dep = rng.standard_normal((80, 5)), rng.standard_normal((40, 5)) + 0.2
    a = Tier1Monitor(alpha=ALPHA, n_permutations=49, seed=3).fit(ref).score(dep)
    b = Tier1Monitor(alpha=ALPHA, n_permutations=49, seed=3).fit(ref).score(dep)
    assert (a.p_mmd, a.p_wass, a.flagged) == (b.p_mmd, b.p_wass, b.flagged)


@no_guard
def test_known_limit_one_nan_feature_decides_the_result():
    """A NaN gives a NaN statistic, and every comparison with it is false. Fixed thresholds (0.1.0) can then never alarm;
    a permutation test (0.1.1) always does, at its smallest p-value. main and 0.2.0 refuse the input."""
    rng = np.random.default_rng(5)
    ref, dep = rng.standard_normal((60, 6)), rng.standard_normal((40, 6))
    dep[0, 0] = np.nan
    result = (Tier1Monitor() if IS_010 else Tier1Monitor(alpha=ALPHA, n_permutations=99)).fit(ref).score(dep)
    assert np.isnan(result.mmd_squared)
    assert bool(result.flagged) is (not IS_010)


@calibrated
@no_guard
def test_known_limit_one_nan_embedding_silences_tier2():
    """The opposite failure: a NaN mean distance never exceeds its threshold, so the AND rule stays silent."""
    rng = np.random.default_rng(6)
    ref, dep = rng.standard_normal((60, 6)), rng.standard_normal((40, 6)) + 5.0
    assert Tier2Monitor(alpha=ALPHA, seed=0).fit(ref).score(dep).flagged
    dep[0, 0] = np.nan
    result = Tier2Monitor(alpha=ALPHA, seed=0).fit(ref).score(dep)
    assert np.isnan(result.mahalanobis_mean)
    assert not result.flagged


@pytest.mark.skipif(not HAS_GUARD, reason="the PyPI 0.1 releases do not check, see the known limits above")
def test_main_refuses_a_nan():
    rng = np.random.default_rng(7)
    ref, dep = rng.standard_normal((60, 6)), rng.standard_normal((40, 6))
    dep[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        Tier1Monitor(alpha=ALPHA, n_permutations=99).fit(ref).score(dep)
    with pytest.raises(ValueError, match="NaN or infinite"):
        Tier2Monitor(alpha=ALPHA, seed=0).fit(ref).score(dep)
