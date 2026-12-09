"""0.2.0: S3 (the model's outputs) and S4 (accuracy estimated without labels), on simulated slide probabilities.

Each slide gets a probability p and, for grading inside this test only, an outcome y ~ Bernoulli(p), so p is calibrated
by construction. A monitor never sees y. The tests named known_limit state what these methods cannot do; if one starts
failing, the documentation has to change.
"""

import numpy as np
import pytest

from wsidrift.output import OutputMonitor, energy_distance_1d
from wsidrift.performance import (ESTIMATORS, PerformanceEstimator, atc_threshold, average_confidence,
                                  predicted_class_probability, soft_sensitivity, soft_specificity)

ALPHA, R = 0.05, 100
MARGIN = 3 * np.sqrt(ALPHA * (1 - ALPHA) / R)


def batch(rng, n_cases=20, per=5, scale=1.0, shift=0.0):
    """Case effects plus slide noise on the logit scale. scale < 1 makes the model less sure; shift moves all scores."""
    z = np.repeat(rng.normal(0, 1.5, n_cases), per) + rng.normal(0, 1.5, n_cases * per)
    p_true = 1 / (1 + np.exp(-z))
    y = rng.random(len(z)) < p_true
    p_model = 1 / (1 + np.exp(-(z * scale + shift)))
    return p_model, np.repeat(np.arange(n_cases), per), y


def accuracy(p, y, t=0.5):
    return float(np.mean((p >= t) == y))


def test_energy_distance_matches_brute_force():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=37), rng.normal(0.5, 2, size=23)
    brute = (2 * np.mean(np.abs(a[:, None] - b[None])) - np.mean(np.abs(a[:, None] - a[None]))
             - np.mean(np.abs(b[:, None] - b[None])))
    assert energy_distance_1d(a, b) == pytest.approx(brute, rel=1e-10)
    assert energy_distance_1d(a, a) == pytest.approx(0, abs=1e-12)


def test_s3_holds_alpha_when_nothing_changed():
    rng = np.random.default_rng(1)
    flags = []
    for i in range(R):
        p0, g0, _ = batch(rng)
        p1, g1, _ = batch(rng)
        flags.append(OutputMonitor(n_permutations=199, seed=i).fit(p0, g0).score(p1, g1).flagged)
    assert np.mean(flags) <= ALPHA + MARGIN


def test_s3_detects_a_moved_score_distribution():
    rng = np.random.default_rng(2)
    flags = []
    for i in range(40):
        p0, g0, _ = batch(rng)
        p1, g1, _ = batch(rng, scale=0.25, shift=-1.0)
        flags.append(OutputMonitor(n_permutations=199, seed=i).fit(p0, g0).score(p1, g1).flagged)
    assert np.mean(flags) >= 0.8


def test_s3_reports_the_positive_rates_it_compares():
    rng = np.random.default_rng(3)
    p0, g0, _ = batch(rng)
    p1, g1, _ = batch(rng)
    r = OutputMonitor(n_permutations=49).fit(p0, g0).score(p1, g1)
    assert r.positive_rate_baseline == pytest.approx(np.mean(p0 >= 0.5))
    assert r.positive_rate_batch == pytest.approx(np.mean(p1 >= 0.5))


def test_known_limit_s3_alarms_on_a_changed_case_mix():
    """Fewer tumour cases, with nothing wrong with the model or the images: S3 cannot tell the two apart."""
    rng = np.random.default_rng(4)

    def cases(n_tumour, n_normal, per=5):
        centre = np.r_[rng.normal(3, 1, n_tumour), rng.normal(-3, 1, n_normal)]
        z = np.repeat(centre, per) + rng.normal(0, 1, (n_tumour + n_normal) * per)
        return 1 / (1 + np.exp(-z)), np.repeat(np.arange(n_tumour + n_normal), per)

    flags = []
    for i in range(40):
        p0, g0 = cases(10, 20)
        p1, g1 = cases(1, 29)
        flags.append(OutputMonitor(n_permutations=199, seed=i).fit(p0, g0).score(p1, g1).flagged)
    assert np.mean(flags) >= 0.5


@pytest.mark.parametrize("t", [0.5, 0.3, 0.7])
def test_s4_average_confidence_is_accuracy_when_calibrated(t):
    rng = np.random.default_rng(5)
    p, _, y = batch(rng, n_cases=2000)
    assert average_confidence(p, t) == pytest.approx(accuracy(p, y, t), abs=0.02)


def test_predicted_class_probability_uses_the_operating_threshold():
    p = np.array([0.2, 0.4, 0.6])
    assert predicted_class_probability(p, 0.3).tolist() == pytest.approx([0.8, 0.4, 0.6])


def test_s4_soft_sensitivity_and_specificity_match_truth_when_calibrated():
    rng = np.random.default_rng(6)
    p, _, y = batch(rng, n_cases=2000)
    call = p >= 0.5
    assert soft_sensitivity(p) == pytest.approx(call[y].mean(), abs=0.02)
    assert soft_specificity(p) == pytest.approx((~call[~y]).mean(), abs=0.02)


def test_s4_atc_on_the_baseline_recovers_average_confidence():
    rng = np.random.default_rng(7)
    p, g, _ = batch(rng, n_cases=400)
    est = PerformanceEstimator(n_boot=0, n_permutations=39).fit(p, g)
    assert est.estimate(p)["accuracy_atc"] == pytest.approx(average_confidence(p), abs=0.01)
    assert 0.5 <= atc_threshold(p) <= 1.0


@pytest.mark.parametrize("name", ESTIMATORS)
def test_s4_holds_alpha_when_nothing_changed(name):
    rng = np.random.default_rng(8)
    flags = []
    for i in range(R):
        p0, g0, _ = batch(rng)
        p1, g1, _ = batch(rng)
        est = PerformanceEstimator(n_boot=0, n_permutations=199, seed=i, min_drop={k: 0.0 for k in ESTIMATORS})
        flags.append(est.fit(p0, g0).score(p1, g1).flagged[name])
    assert np.mean(flags) <= ALPHA + MARGIN


def test_s4_detects_a_less_sure_model_and_estimates_the_drop():
    rng = np.random.default_rng(9)
    flags, estimated, true = [], [], []
    for i in range(40):
        p0, g0, y0 = batch(rng)
        p1, g1, y1 = batch(rng, scale=0.2)
        r = PerformanceEstimator(n_boot=0, n_permutations=199, seed=i).fit(p0, g0).score(p1, g1)
        flags.append(r.flagged["accuracy_ac"])
        estimated.append(r.drop["accuracy_ac"])
        true.append(accuracy(p0, y0) - accuracy(p1, y1))
    assert np.mean(flags) >= 0.8
    assert np.mean(estimated) > 0


def test_s4_min_drop_stops_a_trivial_but_significant_change_from_alarming():
    rng = np.random.default_rng(10)
    p0, g0, _ = batch(rng, n_cases=400)
    p1, g1, _ = batch(rng, n_cases=400, scale=0.9)
    r = PerformanceEstimator(n_boot=0, n_permutations=199).fit(p0, g0).score(p1, g1)
    assert r.drop["accuracy_ac"] < 0.05
    assert not r.flagged["accuracy_ac"]


def test_s4_intervals_are_optional():
    rng = np.random.default_rng(11)
    p0, g0, _ = batch(rng)
    p1, g1, _ = batch(rng)
    assert np.isnan(PerformanceEstimator(n_boot=0, n_permutations=39).fit(p0, g0).score(p1, g1).drop_low["accuracy_ac"])
    assert np.isfinite(PerformanceEstimator(n_boot=50, n_permutations=39).fit(p0, g0).score(p1, g1).drop_low["accuracy_ac"])


def test_known_limit_s4_is_blind_to_confident_errors():
    """The silent failure. A shift turns a fifth of the model's calls into confident mistakes: scores look the same,
    true accuracy falls, and every estimate built on the model's own confidence stays put."""
    rng = np.random.default_rng(12)
    p, g, y = batch(rng, n_cases=400)
    wrong = rng.random(len(y)) < 0.2
    y_after = np.where(wrong, ~y, y)
    true_drop = accuracy(p, y) - accuracy(p, y_after)
    assert true_drop >= 0.1
    r = PerformanceEstimator(n_boot=0, n_permutations=39).fit(p, g).score(p, g)
    assert abs(r.drop["accuracy_ac"]) < 1e-9


def test_known_limit_soft_sensitivity_under_reports_a_harder_case_mix():
    """The hospital 1 question. More small metastases and nothing else: true sensitivity falls, but the probabilities
    were calibrated by the developer on the reference mix, so hard positives that score like negatives are counted as
    negatives and soft sensitivity follows only part of the drop. In the CAMELYON17 rehearsal (unpublished) it
    followed about a fifth of it (0.03 against a true 0.12) and never alarmed. It is silent on the cause too."""
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(13)

    def slides(n_easy, n_hard, n_neg):
        z = np.concatenate([rng.normal(3.0, 1, n_easy), rng.normal(-1.0, 1.2, n_hard), rng.normal(-3.0, 1, n_neg)])
        return z[:, None], np.r_[np.ones(n_easy + n_hard, bool), np.zeros(n_neg, bool)]

    z_cal, y_cal = slides(700, 300, 2000)                     # the developer calibrates on the reference mix
    calibrate = LogisticRegression(C=1e6).fit(z_cal, y_cal)
    z0, y0 = slides(700, 300, 2000)
    z1, y1 = slides(300, 700, 2000)                           # harder mix; each stage's images unchanged
    p0, p1 = calibrate.predict_proba(z0)[:, 1], calibrate.predict_proba(z1)[:, 1]
    assert soft_sensitivity(p0) == pytest.approx((p0 >= 0.5)[y0].mean(), abs=0.03)     # calibrated at the reference
    true_drop = (p0 >= 0.5)[y0].mean() - (p1 >= 0.5)[y1].mean()
    estimated_drop = soft_sensitivity(p0) - soft_sensitivity(p1)
    assert true_drop >= 0.15
    assert 0 < estimated_drop <= 0.6 * true_drop
