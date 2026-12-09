"""0.3.0: Prescribe. Fixes that need no labels to apply, each tested on the situation it assumes and on the one that
breaks it. Whether a fix helps is measured here with simulated outcomes; a laboratory would never see them."""

import importlib
import inspect

import numpy as np
import pytest

from wsidrift.prescribe import (em_prevalence, prevalence_adjusted_threshold, quantile_matched_threshold, restandardise)

LABEL_LIKE = {"label", "labels", "y", "y_true", "target", "targets", "stage", "truth", "ground_truth"}


def posterior(z, pi0, mu=1.5):
    """Calibrated posterior for two unit-variance Gaussians at +-mu with prior pi0."""
    odds = np.exp(2 * mu * z) * pi0 / (1 - pi0)
    return odds / (1 + odds)


def draw(rng, n, pi, mu=1.5):
    y = rng.random(n) < pi
    return np.where(y, rng.normal(mu, 1, n), rng.normal(-mu, 1, n)), y


def test_no_public_function_takes_a_label():
    for name in ["wsidrift.prescribe", "wsidrift.conformal", "wsidrift.sequential"]:
        mod = importlib.import_module(name)
        for attr, obj in inspect.getmembers(mod):
            if attr.startswith("_") or getattr(obj, "__module__", None) != name:
                continue
            fns = [obj] if inspect.isfunction(obj) else [m for _, m in inspect.getmembers(obj, inspect.isfunction)]
            for fn in fns:
                bad = set(inspect.signature(fn).parameters) & LABEL_LIKE
                assert not bad, f"{name}.{attr}.{fn.__name__} takes {bad}"


def test_quantile_matched_threshold_restores_sensitivity_after_a_score_shift():
    """The hospital 4 pattern: ranking intact, scores slid down, the fixed cut-off misses tumour."""
    rng = np.random.default_rng(0)
    z0, _ = draw(rng, 20000, 0.3)
    z1, y1 = draw(rng, 20000, 0.3)
    p0, p1 = posterior(z0, 0.3), posterior(z1 - 1.5, 0.3)      # same ranking, scores shifted
    t = quantile_matched_threshold(p0, p1, 0.5)
    sens_before, sens_after = (p1 >= 0.5)[y1].mean(), (p1 >= t)[y1].mean()
    sens_reference = (p0 >= 0.5)[z0 > 0].mean()
    assert sens_after > sens_before + 0.2
    assert sens_after == pytest.approx(sens_reference, abs=0.08)


def test_known_limit_quantile_matching_manufactures_positives_when_the_case_mix_changed():
    rng = np.random.default_rng(1)
    z0, _ = draw(rng, 20000, 0.3)
    z1, y1 = draw(rng, 20000, 0.1)                              # fewer tumours, nothing wrong with the model
    p0, p1 = posterior(z0, 0.3), posterior(z1, 0.3)
    t = quantile_matched_threshold(p0, p1, 0.5)
    assert (p1 >= t)[~y1].mean() > (p1 >= 0.5)[~y1].mean() + 0.1


def test_em_recovers_prevalence_under_pure_label_shift():
    rng = np.random.default_rng(2)
    for pi1 in (0.1, 0.3, 0.6):
        z, _ = draw(rng, 20000, pi1)
        assert em_prevalence(posterior(z, 0.3), 0.3) == pytest.approx(pi1, abs=0.02)


def test_known_limit_em_is_misled_by_a_score_shift():
    """EM assumes label shift. A pure image shift that moves scores is misread as a change in prevalence."""
    rng = np.random.default_rng(3)
    z, _ = draw(rng, 20000, 0.3)
    assert abs(em_prevalence(posterior(z - 1.5, 0.3), 0.3) - 0.3) >= 0.1


@pytest.mark.parametrize("tau", [0.3, 0.5, 0.7])
def test_prevalence_adjusted_threshold_is_the_exact_inverse(tau):
    assert prevalence_adjusted_threshold(0.3, 0.3, tau) == pytest.approx(tau)
    t = prevalence_adjusted_threshold(0.3, 0.1, tau)
    a, b = 0.1 / 0.3, 0.9 / 0.7
    assert a * t / (a * t + b * (1 - t)) == pytest.approx(tau)


def test_restandardise_aligns_mean_and_spread():
    rng = np.random.default_rng(4)
    base = rng.normal(2, 3, (500, 4))
    x = restandardise(rng.normal(-1, 0.5, (400, 4)), base.mean(0), base.std(0))
    assert x.mean(0) == pytest.approx(base.mean(0), abs=1e-6)
    assert x.std(0) == pytest.approx(base.std(0), rel=1e-3)
