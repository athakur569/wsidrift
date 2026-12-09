"""0.3.0: S5, the CUSUM. It accumulates small daily evidence, and its threshold has to carry the baseline's uncertainty."""

import numpy as np
import pytest

from wsidrift.sequential import CusumMonitor

ALPHA = 0.05


def false_alarm_rate(calibrator, rng, n_base=16, horizon=400, r=200):
    alarms = 0
    for i in range(r):
        base = rng.normal(size=n_base)
        m = CusumMonitor(k=0.5).fit(base)
        getattr(m, calibrator)(horizon=horizon, alpha=ALPHA, n_sim=300, seed=i)
        for x in rng.normal(size=horizon):
            m.update(x)
            if m.alarmed:
                alarms += 1
                break
    return alarms / r


def test_needs_a_threshold_before_it_can_update():
    m = CusumMonitor().fit(np.arange(10.0))
    with pytest.raises(RuntimeError):
        m.update(1.0)


def test_one_sided_only_a_fall_accumulates():
    m = CusumMonitor(k=0.5, h=5.0).fit(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    for _ in range(50):
        m.update(10.0)
    assert m.s == 0.0 and not m.alarmed
    for _ in range(50):
        m.update(-10.0)
    assert m.alarmed


def test_reset_clears_the_state():
    m = CusumMonitor(k=0.5, h=1.0).fit(np.arange(10.0))
    for _ in range(10):
        m.update(-100.0)
    assert m.alarmed
    m.reset()
    assert not m.alarmed and m.s == 0.0 and m.n == 0


def test_large_baseline_keeps_the_budget():
    assert false_alarm_rate("calibrate", np.random.default_rng(0), n_base=2000) <= ALPHA + 3 * np.sqrt(ALPHA * 0.95 / 200)


def test_known_limit_small_baseline_with_plain_calibration_overspends_the_budget():
    """Treating a 16-unit baseline's mean and SD as known. Real-data analogue: 27-32% within 100 days (v0.2 Stage A)."""
    assert false_alarm_rate("calibrate", np.random.default_rng(1)) >= 3 * ALPHA


def test_bootstrap_calibration_keeps_the_budget_far_better_on_a_small_baseline():
    """P6a: carry the baseline's own uncertainty into the threshold."""
    plain = false_alarm_rate("calibrate", np.random.default_rng(2))
    boot = false_alarm_rate("calibrate_bootstrap", np.random.default_rng(2))
    assert boot < plain
    assert boot <= 3 * ALPHA


def test_bootstrap_threshold_is_higher_and_still_detects():
    rng = np.random.default_rng(3)
    delays = []
    for i in range(60):
        base = rng.normal(size=16)
        m = CusumMonitor(k=0.5).fit(base)
        h_plain = m.calibrate(horizon=400, alpha=ALPHA, n_sim=300, seed=i)
        h_boot = m.calibrate_bootstrap(horizon=400, alpha=ALPHA, n_sim=300, seed=i)
        assert h_boot >= h_plain
        for t, x in enumerate(rng.normal(-2.0, 1, 400)):
            m.update(x)
            if m.alarmed:
                delays.append(t + 1)
                break
    assert len(delays) >= 54
    assert np.median(delays) <= 120
