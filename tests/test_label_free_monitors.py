"""Tests for the label-free output (S3) and performance (S4) monitors."""

import inspect
import itertools

import numpy as np
import pytest

from wsidrift import clusters, output, performance
from wsidrift.output import OutputMonitor, energy_distance_1d
from wsidrift.performance import PerformanceEstimator, average_confidence, soft_sensitivity

LABEL_LIKE = {"label", "labels", "y", "y_true", "target", "targets", "stage", "truth", "ground_truth"}


def test_no_monitor_function_takes_a_label():
    """The monitor is label-free by construction: no public callable accepts anything label-like."""
    for mod in (clusters, output, performance):
        for name, obj in inspect.getmembers(mod):
            if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
                continue
            callables = [obj] if inspect.isfunction(obj) else [m for _, m in inspect.getmembers(obj, inspect.isfunction)]
            for fn in callables:
                params = set(inspect.signature(fn).parameters)
                assert not params & LABEL_LIKE, f"{mod.__name__}.{name}.{fn.__name__} takes {params & LABEL_LIKE}"


def test_energy_distance_matches_brute_force():
    r = np.random.default_rng(0)
    a, b = r.normal(size=37), r.normal(0.5, 2, size=23)
    brute = (2 * np.mean(np.abs(a[:, None] - b[None])) - np.mean(np.abs(a[:, None] - a[None]))
             - np.mean(np.abs(b[:, None] - b[None])))
    assert energy_distance_1d(a, b) == pytest.approx(brute, rel=1e-10)
    assert energy_distance_1d(a, a) == pytest.approx(0, abs=1e-12)


def _batch(rng, n_patients, shift=0.0, per=5):
    """Calibrated slide probabilities with patient effects; ``shift`` pulls scores toward 0.5 (a degraded model)."""
    z = np.repeat(rng.normal(0, 1.5, n_patients), per) + rng.normal(0, 1.5, n_patients * per)
    z = z * (1 - shift)
    p = 1 / (1 + np.exp(-z))
    y = rng.random(len(p)) < p                     # labels drawn from the probabilities: calibrated by design
    return p, np.repeat(np.arange(n_patients), per), y


def test_output_monitor_holds_alpha_and_detects_a_shift():
    rng = np.random.default_rng(1)
    flags = 0
    for i in range(40):
        p0, g0, _ = _batch(rng, 20)
        p1, g1, _ = _batch(rng, 20)
        flags += OutputMonitor(n_permutations=199, seed=i).fit(p0, g0).score(p1, g1 + 100).flagged
    assert flags <= 6                                # nominal 5% of 40 = 2; generous simulation margin
    p0, g0, _ = _batch(rng, 20)
    p1, g1, _ = _batch(rng, 20, shift=0.8)
    assert OutputMonitor(n_permutations=199).fit(p0, g0).score(p1, g1 + 100).flagged


def test_performance_estimates_track_true_accuracy_when_calibrated():
    rng = np.random.default_rng(2)
    est_drops, true_drops = [], []
    for shift in (0.0, 0.3, 0.6, 0.85):
        p0, g0, y0 = _batch(rng, 400)
        p1, g1, y1 = _batch(rng, 400, shift=shift)
        acc = lambda p, y: np.mean((p >= 0.5) == y)
        est_drops.append(average_confidence(p0) - average_confidence(p1))
        true_drops.append(acc(p0, y0) - acc(p1, y1))
    assert np.allclose(est_drops, true_drops, atol=0.03)
    assert np.all(np.diff(est_drops) > 0)


def test_soft_sensitivity_is_the_calibrated_sensitivity():
    rng = np.random.default_rng(3)
    p, _, y = _batch(rng, 2000)
    assert soft_sensitivity(p) == pytest.approx(np.mean(p[y] >= 0.5), abs=0.02)


def test_performance_estimator_null_and_shift():
    rng = np.random.default_rng(4)
    null_flags = {k: 0 for k in performance.ESTIMATORS}
    for i in range(40):
        p0, g0, _ = _batch(rng, 20)
        p1, g1, _ = _batch(rng, 20)
        r = PerformanceEstimator(n_boot=200, n_permutations=199, seed=i).fit(p0, g0).score(p1, g1 + 100)
        for k in null_flags:
            null_flags[k] += r.flagged[k]
    assert all(v <= 6 for v in null_flags.values()), null_flags      # each estimator: nominal 5% of 40 = 2
    p0, g0, _ = _batch(rng, 20)
    p1, g1, _ = _batch(rng, 20, shift=0.85)
    r = PerformanceEstimator(n_boot=300, n_permutations=199).fit(p0, g0).score(p1, g1 + 100)
    assert r.flagged["accuracy_ac"] and r.drop["accuracy_ac"] > 0.1


def test_cluster_permutation_keeps_clusters_together():
    seen = []

    def stat(a, b):
        seen.append(sorted(set(np.round(a, 3))))
        return float(np.mean(b) - np.mean(a))

    ref, dep = np.array([0.1, 0.1, 0.2, 0.2]), np.array([0.3, 0.3, 0.4, 0.4])
    clusters.cluster_permutation_test(stat, ref, dep, np.array([0, 0, 1, 1]), np.array([2, 2, 3, 3]),
                                      n_permutations=20)
    for vals in seen:                                   # every permuted reference holds two whole clusters
        assert len(vals) == 2
    assert all(len(set(c)) == 2 for c in itertools.islice(seen, 5))


def test_performance_estimator_without_intervals():
    rng = np.random.default_rng(5)
    p0, g0, _ = _batch(rng, 10)
    p1, g1, _ = _batch(rng, 10, shift=0.85)
    r = PerformanceEstimator(n_boot=0, n_permutations=99).fit(p0, g0).score(p1, g1 + 100)
    assert np.isnan(r.drop_low["accuracy_ac"]) and r.drop["accuracy_ac"] > 0


# ------------------------------------------------------------------ 0.3.0: conformal (S6) and sequential (S5)
from wsidrift import conformal, sequential  # noqa: E402
from wsidrift.conformal import ConformalMartingale, ConformalSetMonitor, conformal_quantile, set_sizes  # noqa: E402
from wsidrift.sequential import CusumMonitor  # noqa: E402


def test_conformal_and_sequential_take_no_labels():
    for mod in (conformal, sequential):
        for name, obj in inspect.getmembers(mod):
            if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
                continue
            fns = [obj] if inspect.isfunction(obj) else [m for _, m in inspect.getmembers(obj, inspect.isfunction)]
            for fn in fns:
                assert not set(inspect.signature(fn).parameters) & LABEL_LIKE, f"{name}.{fn.__name__}"


def test_conformal_sets_cover_at_the_calibrated_rate():
    rng = np.random.default_rng(6)
    p, _, y = _batch(rng, 400)
    cal, test = slice(0, 1000), slice(1000, 2000)
    score_true = np.where(y, 1 - p, p)                       # 1 − p(true class), computed by the model developer
    q = conformal_quantile(score_true[cal], alpha=0.10)
    pt, yt = p[test], y[test]
    covered = np.where(yt, 1 - pt <= q, pt <= q)
    assert covered.mean() >= 0.86                            # nominal 0.90, finite-sample slack
    assert set(np.unique(set_sizes(pt, q))) <= {0, 1, 2}


def test_conformal_set_monitor_null_and_shift():
    rng = np.random.default_rng(7)
    p_cal, _, y_cal = _batch(rng, 200)
    q = conformal_quantile(np.where(y_cal, 1 - p_cal, p_cal), 0.10)
    flags = 0
    for i in range(30):
        p0, g0, _ = _batch(rng, 20)
        p1, g1, _ = _batch(rng, 20)
        flags += ConformalSetMonitor(q, n_permutations=199, seed=i).fit(p0, g0).score(p1, g1 + 100).flagged
    assert flags <= 5
    p0, g0, _ = _batch(rng, 20)
    p1, g1, _ = _batch(rng, 20, shift=0.85)
    assert ConformalSetMonitor(q, n_permutations=199).fit(p0, g0).score(p1, g1 + 100).flagged


def test_martingale_stays_low_under_null_and_grows_under_change():
    rng = np.random.default_rng(8)
    ref = rng.normal(size=400)
    alarms = 0
    for i in range(40):
        m = ConformalMartingale(alpha=0.05, seed=i).fit(ref)
        for x in rng.normal(size=100):
            m.update(x)
        alarms += m.alarmed
    assert alarms <= 6                                       # Ville: ≤ 5% (asymptotically, fixed reference)
    m = ConformalMartingale(alpha=0.05).fit(ref)
    for x in rng.normal(1.5, 1, size=60):
        m.update(x)
    assert m.alarmed


def test_cusum_calibration_and_detection():
    rng = np.random.default_rng(9)
    base = rng.normal(0.9, 0.05, size=300)
    c = CusumMonitor(k=0.5).fit(base)
    c.calibrate(horizon=100, alpha=0.05, n_sim=500)
    false = 0
    for _ in range(100):
        c.reset()
        for x in rng.choice(base, 100):
            c.update(x)
        false += c.alarmed
    assert false <= 12
    c.reset()
    delay = None
    for t, x in enumerate(rng.normal(0.8, 0.05, size=50)):
        c.update(x)
        if c.alarmed:
            delay = t
            break
    assert delay is not None and delay < 15


# ------------------------------------------------------------------ prescribe
from wsidrift import prescribe  # noqa: E402
from wsidrift.prescribe import (em_prevalence, prevalence_adjusted_threshold,  # noqa: E402
                                quantile_matched_threshold, restandardise)


def test_prescribe_takes_no_labels():
    for name, fn in inspect.getmembers(prescribe, inspect.isfunction):
        if fn.__module__ == prescribe.__name__:
            assert not set(inspect.signature(fn).parameters) & LABEL_LIKE, name


def test_quantile_matching_restores_the_positive_rate():
    rng = np.random.default_rng(10)
    base = rng.beta(2, 5, 1000)
    batch = np.clip(base - 0.15, 0, 1)                       # scores pushed down, same cases
    t = quantile_matched_threshold(base, batch)
    assert abs(np.mean(batch >= t) - np.mean(base >= 0.5)) < 0.01 and t < 0.5


def test_em_recovers_a_label_shift():
    rng = np.random.default_rng(11)
    def sample(pi, n):
        y = rng.random(n) < pi
        z = np.where(y, rng.normal(1.5, 1, n), rng.normal(-1.5, 1, n))
        lik1, lik0 = np.exp(-(z - 1.5) ** 2 / 2), np.exp(-(z + 1.5) ** 2 / 2)
        return 0.3 * lik1 / (0.3 * lik1 + 0.7 * lik0)        # posteriors calibrated at training prevalence 0.3
    assert em_prevalence(sample(0.3, 4000), 0.3) == pytest.approx(0.3, abs=0.03)
    assert em_prevalence(sample(0.6, 4000), 0.3) == pytest.approx(0.6, abs=0.04)
    assert prevalence_adjusted_threshold(0.3, 0.3) == pytest.approx(0.5)
    assert prevalence_adjusted_threshold(0.3, 0.6) < 0.5


def test_restandardise_matches_moments():
    rng = np.random.default_rng(12)
    x = rng.normal(3, 2, (500, 4))
    y = restandardise(x, np.zeros(4), np.ones(4))
    assert np.allclose(y.mean(0), 0, atol=1e-9) and np.allclose(y.std(0), 1, atol=1e-5)


# ------------------------------------------------------------------ operating threshold ≠ 0.5 (amendment A1)
from wsidrift import slide_flags  # noqa: E402
from wsidrift.performance import predicted_class_probability  # noqa: E402
from wsidrift.slide_flags import EmbeddingDistance, SlideFlagger, conformal_pvalues, low_confidence  # noqa: E402


def test_ac_is_expected_accuracy_at_any_threshold():
    rng = np.random.default_rng(13)
    p, _, y = _batch(rng, 2000)
    for t in (0.3, 0.5, 0.7):
        acc = np.mean((p >= t) == y)
        assert average_confidence(p, t) == pytest.approx(acc, abs=0.02)
    assert np.allclose(predicted_class_probability(p, 0.5), np.maximum(p, 1 - p))


def test_prevalence_adjusted_threshold_general():
    assert prevalence_adjusted_threshold(0.3, 0.3, 0.2) == pytest.approx(0.2)
    t = prevalence_adjusted_threshold(0.3, 0.6, 0.2)
    a, b = 0.6 / 0.3, 0.4 / 0.7                          # prior-corrected posterior at t equals 0.2
    assert a * t / (a * t + b * (1 - t)) == pytest.approx(0.2)


def test_slide_flags_take_no_labels_and_hold_alpha():
    for name, obj in inspect.getmembers(slide_flags):
        if name.startswith("_") or getattr(obj, "__module__", None) != slide_flags.__name__:
            continue
        fns = [obj] if inspect.isfunction(obj) else [m for _, m in inspect.getmembers(obj, inspect.isfunction)]
        for fn in fns:
            assert not set(inspect.signature(fn).parameters) & LABEL_LIKE, f"{name}.{fn.__name__}"
    rng = np.random.default_rng(14)
    ext = rng.normal(size=(300, 20))
    emb = EmbeddingDistance(n_components=10).fit(ext)
    rates = []                                                # validity is marginal: average over baseline draws
    for _ in range(30):
        base, new = rng.normal(size=(200, 20)), rng.normal(size=(500, 20))
        rates.append(SlideFlagger(0.05).fit(emb.score(base)).flag(emb.score(new))[1].mean())
    assert np.mean(rates) <= 0.06                             # nominal ≤ 0.05; conditional rates scatter (SD ≈ 0.015)
    base = rng.normal(size=(200, 20))
    shifted = rng.normal(0.8, 1, size=(500, 20))
    assert SlideFlagger(0.05).fit(emb.score(base)).flag(emb.score(shifted))[1].mean() > 0.3
    lc = []
    for _ in range(30):
        pb, _, _ = _batch(rng, 40)
        pn, _, _ = _batch(rng, 100)
        lc.append(SlideFlagger(0.05).fit(low_confidence(pb)).flag(low_confidence(pn))[1].mean())
    assert np.mean(lc) <= 0.06


def test_conformal_pvalues_are_conservative():
    b = np.arange(10.0)
    assert conformal_pvalues(b, np.array([100.0]))[0] == pytest.approx(1 / 11)
    assert conformal_pvalues(b, np.array([-1.0]))[0] == pytest.approx(1.0)



# ------------------------------------------------------------------ post hoc P6a / P6b (small baselines)
from wsidrift.conformal import OnlineConformalMartingale  # noqa: E402


def test_bootstrap_cusum_holds_alpha_with_a_small_baseline():
    rng = np.random.default_rng(15)
    pop = rng.normal(0.9, 0.05, 100000)
    plain, boot = 0, 0
    for i in range(60):
        base = rng.choice(pop, 16)
        c1 = CusumMonitor(k=0.5).fit(base); c1.calibrate(horizon=100, alpha=0.05, n_sim=300, seed=i)
        c2 = CusumMonitor(k=0.5).fit(base); c2.calibrate_bootstrap(horizon=100, alpha=0.05, n_sim=300, seed=i)
        stream = rng.choice(pop, 100)
        for c in (c1, c2):
            c.reset()
            for x in stream:
                c.update(x)
        plain += c1.alarmed
        boot += c2.alarmed
    assert boot <= plain                    # propagating the reference's uncertainty can only raise the threshold
    assert boot / 60 <= 0.12                # near the nominal 5% (simulation slack); plain is typically far above


def test_online_martingale_is_valid_with_a_small_baseline():
    rng = np.random.default_rng(16)
    alarms = 0
    for i in range(60):
        m = OnlineConformalMartingale(alpha=0.05, seed=i).fit(rng.normal(size=16))
        for x in rng.normal(size=100):
            m.update(x)
        alarms += m.alarmed
    assert alarms / 60 <= 0.10
    m = OnlineConformalMartingale(alpha=0.05).fit(rng.normal(size=16))
    for x in rng.normal(2.0, 1, size=60):
        m.update(x)
    assert m.alarmed
