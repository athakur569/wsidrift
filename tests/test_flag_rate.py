"""S5b: anytime-valid test that the flagged-slide rate has risen."""

import numpy as np
import pytest

from wsidrift.sequential import FlagRateMonitor


def _first_alarm(flags, **kw):
    m = FlagRateMonitor(**kw)
    for t, x in enumerate(flags):
        m.update(x)
        if m.alarmed:
            return t
    return None


def test_value_is_the_product_of_bets():
    m = FlagRateMonitor(rate0=0.1, lam=0.5)
    for x in (1, 0, 0, 1):
        m.update(x)
    assert m.value == pytest.approx(1.45 * 0.95 * 0.95 * 1.45)


def test_never_alarms_more_often_than_alpha_at_the_null_boundary():
    rng = np.random.default_rng(0)
    alarms = sum(_first_alarm(rng.random(2000) < 0.10) is not None for _ in range(400))
    assert alarms / 400 <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 400)


def test_quiet_when_the_flag_rate_is_as_validated():
    rng = np.random.default_rng(1)
    assert sum(_first_alarm(rng.random(2000) < 0.05) is not None for _ in range(200)) == 0


def test_detects_a_rising_flag_rate_within_days():
    rng = np.random.default_rng(2)
    delays = [_first_alarm(rng.random(2000) < 0.30) for _ in range(100)]
    assert all(d is not None for d in delays)
    assert np.median(delays) < 100


def test_rejects_a_bet_that_could_go_negative():
    with pytest.raises(ValueError):
        FlagRateMonitor(rate0=0.2, lam=6.0)


def test_refuses_a_flag_that_is_not_zero_or_one():
    m = FlagRateMonitor()
    with pytest.raises(ValueError):
        m.update(float("nan"))
    with pytest.raises(ValueError):
        m.update(0.4)
