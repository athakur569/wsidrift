"""0.3.0: S6, conformal monitors. The promise here is a guarantee, so the tests check the guarantee itself.

A small baseline matters: a laboratory has a few dozen validated cases, not thousands. The fixed-reference martingale is
only asymptotically valid; the online one is valid at every sample size under exchangeability.
"""

import numpy as np
import pytest

from wsidrift.conformal import (ConformalMartingale, ConformalSetMonitor, OnlineConformalMartingale, conformal_pvalue,
                                conformal_quantile, set_sizes)

ALPHA = 0.05


def false_alarm_rate(cls, rng, n_base=16, horizon=400, r=300, alpha=ALPHA):
    alarms = 0
    for i in range(r):
        x = rng.normal(size=n_base + horizon)
        m = cls(alpha=alpha, seed=i).fit(x[:n_base])
        for s in x[n_base:]:
            m.update(s)
            if m.alarmed:
                alarms += 1
                break
    return alarms / r


def test_set_sizes_for_known_probabilities():
    assert set_sizes(np.array([0.99, 0.01, 0.5]), 0.6).tolist() == [1, 1, 2]
    assert set_sizes(np.array([0.5]), 0.3).tolist() == [0]


def test_prediction_sets_cover_the_truth_at_the_promised_rate():
    rng = np.random.default_rng(0)
    p = 1 / (1 + np.exp(-rng.normal(0, 2, 6000)))
    y = rng.random(len(p)) < p
    score = np.where(y, 1 - p, p)                   # 1 - probability of the true class
    q = conformal_quantile(score[:1000], alpha=0.10)
    covered = np.where(y[1000:], 1 - p[1000:] <= q, p[1000:] <= q)
    assert covered.mean() >= 0.90 - 0.02


def test_quantile_with_too_few_calibration_points_is_refused():
    """Below (1 - alpha)/alpha points the honest answer is an infinite quantile, so coverage cannot be had at that size:
    the function refuses rather than return the largest score. Nobody calibrates on nine slides."""
    with pytest.raises(ValueError, match="at least 19 scores"):
        conformal_quantile(np.arange(9) / 10, alpha=0.05)
    assert conformal_quantile(np.arange(19) / 20, alpha=0.05) == 0.9


def test_conformal_pvalue_is_uniform_under_exchangeability_even_with_ties():
    rng = np.random.default_rng(1)
    ps = []
    for _ in range(4000):
        x = rng.integers(0, 4, 21).astype(float)    # heavy ties, as with-replacement streams produce
        ps.append(conformal_pvalue(x[:20], x[20], rng.random()))
    ps = np.array(ps)
    assert ps.mean() == pytest.approx(0.5, abs=0.02)
    assert (ps < 0.05).mean() == pytest.approx(0.05, abs=0.015)


def test_set_monitor_holds_alpha_and_sees_a_less_certain_model():
    rng = np.random.default_rng(2)

    def batch(scale=1.0):
        z = np.repeat(rng.normal(0, 2, 20), 5) + rng.normal(0, 1, 100)
        return 1 / (1 + np.exp(-z * scale)), np.repeat(np.arange(20), 5)

    null, shifted = [], []
    for i in range(100):
        p0, g0 = batch()
        p1, g1 = batch()
        null.append(ConformalSetMonitor(0.3, n_permutations=199, seed=i).fit(p0, g0).score(p1, g1).flagged)
    for i in range(30):
        p0, g0 = batch()
        p1, g1 = batch(scale=0.15)
        shifted.append(ConformalSetMonitor(0.3, n_permutations=199, seed=i).fit(p0, g0).score(p1, g1).flagged)
    assert np.mean(null) <= ALPHA + 3 * np.sqrt(ALPHA * (1 - ALPHA) / 100)
    assert np.mean(shifted) >= 0.8


def test_martingale_starts_at_one_and_its_alarm_is_sticky():
    m = OnlineConformalMartingale(alpha=0.5, seed=0).fit(np.arange(10.0))
    assert m.value == 1.0 and not m.alarmed
    for s in [100.0] * 30:
        m.update(s)
    assert m.alarmed
    m.update(-100.0)
    assert m.alarmed


def test_online_martingale_keeps_its_promise_on_a_small_baseline():
    """Valid at any stopping time (Ville), so the rate over the whole horizon stays at or below alpha."""
    rate = false_alarm_rate(OnlineConformalMartingale, np.random.default_rng(3))
    assert rate <= ALPHA + 3 * np.sqrt(ALPHA * (1 - ALPHA) / 300)


def test_known_limit_fixed_reference_martingale_false_alarms_on_a_small_baseline():
    """Why P6b exists. Real-data analogue: 27-32% within 100 days (v0.2 Stage A)."""
    rng = np.random.default_rng(4)
    assert false_alarm_rate(ConformalMartingale, rng, r=150) >= 2 * ALPHA


def test_online_martingale_detects_a_change_after_onset():
    rng = np.random.default_rng(5)
    delays = []
    for i in range(100):
        m = OnlineConformalMartingale(alpha=ALPHA, seed=i).fit(rng.normal(size=16))
        for s in rng.normal(size=80):               # quiet period
            m.update(s)
        if m.alarmed:
            continue
        for t, s in enumerate(rng.normal(2.5, 1, 160)):
            m.update(s)
            if m.alarmed:
                delays.append(t + 1)
                break
    assert len(delays) >= 70
    assert np.median(delays) <= 80
