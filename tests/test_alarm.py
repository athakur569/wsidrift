"""Tests for the laboratory-set alarm line and qualification (wsidrift.alarm; 0.3.0, experimental)."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from wsidrift.alarm import (AlarmLine, LockMismatch, batch_mmd2, calibrate_alarm_line, cap_line, combination_score,
                            dose_class, fit_combination, lock_of, qualify)
from wsidrift.monitor.divergence import Tier1Monitor

ENC = dict(encoder_id="test-encoder", encoder_weights_sha256="0" * 64)
B = dict(batch_size=20)                 # the test laboratory's 60 verification slides hold three batches of 20


def _fa(score, harmful, family, t):
    return np.mean([(score[~harmful & (family == f)] > t).mean() for f in np.unique(family[~harmful])])


# ---- graded core ----------------------------------------------------------------------------------------------------

def test_cap_line_is_the_lowest_line_meeting_the_cap():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = 300
        harmful = rng.random(n) < 0.5
        family = rng.choice(np.array(["a", "b", "c"]), n)
        score = rng.normal(0, 1, n) + 1.5 * harmful + (family == "c") * 0.7
        t = cap_line(score, harmful, family, 0.10)
        assert _fa(score, harmful, family, t) <= 0.10
        lower = np.unique(score)[np.unique(score) < t]
        if len(lower):
            assert _fa(score, harmful, family, lower.max()) > 0.10


def test_cap_line_weighs_families_equally_not_by_batch_count():
    score = np.concatenate([np.zeros(90), np.full(10, 5.0), np.full(20, 10.0)])
    harmful = np.concatenate([np.zeros(100, bool), np.ones(20, bool)])
    family = np.array(["big"] * 90 + ["small"] * 10 + ["big"] * 20)
    assert cap_line(score, harmful, family, 0.10) >= 5.0        # by batch counts 0 would pass at exactly 10%


def test_cap_line_refuses_bad_input():
    with pytest.raises(ValueError):
        cap_line([1.0, 2.0], [True, True], ["a", "a"])            # no harmless batch
    with pytest.raises(ValueError):
        cap_line([1.0, np.nan], [True, False], ["a", "a"])


def test_the_combination_is_the_fixed_logistic_fit():
    rng = np.random.default_rng(1)
    n = 200
    harmful = rng.random(n) < 0.4
    stats = {"S1": np.exp(rng.normal(0, 1, n) + harmful), "S3": rng.normal(0, 1, n) + 0.5 * harmful,
             "S4_sensitivity_soft": rng.normal(0, 1, n), "S4_specificity_soft": rng.normal(0, 1, n),
             "S9_shadow": rng.random(n)}
    family = rng.choice(np.array(["a", "b"]), n)
    m = fit_combination(stats, harmful)
    x = np.column_stack([np.log(stats["S1"]), stats["S3"], stats["S4_sensitivity_soft"],
                         stats["S4_specificity_soft"], stats["S9_shadow"]])
    z = (x - x.mean(0)) / (x.std(0) + 1e-12)
    ref = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(z, harmful)
    assert np.allclose(combination_score(m, stats), ref.decision_function(z))
    without_a = fit_combination(stats, harmful, family, exclude_family="a")
    zb = z[family != "a"]
    assert np.allclose(without_a.mean, x[family != "a"].mean(0))
    assert without_a.coef != m.coef and len(zb) < n


# ---- harm and the synthetic laboratory -------------------------------------------------------------------------------

def test_dose_classes_follow_the_studys_rule():
    y = np.array([1] * 20 + [0] * 20)
    ref = y.copy()
    worse = ref.copy()
    worse[:3] = 0                                   # sensitivity falls 0.15: harmful
    assert dose_class(y, ref, worse) == "harmful"
    one = ref.copy()
    one[0] = 0                                      # 0.05 sensitivity, 0.025 balanced accuracy: ambiguous
    assert dose_class(y, ref, one) == "ambiguous"
    assert dose_class(y, ref, ref.copy()) == "harmless"


def _lab(harmless=("stain_0", "stain_1", "clipped_0", "clipped_1"), seed=0):
    """A reference of 40 slides (20 patients) and a verification set of 60 slides (30 patients, 15 positive and 15
    negative, two slides each) with a ladder of three harmful doses (large shift, calls flipped) and the given harmless
    doses (small shift, calls unchanged)."""
    rng = np.random.default_rng(seed)
    ref = rng.normal(0, 1, (40, 8))
    ref_groups = np.repeat([f"r{i}" for i in range(20)], 2)
    monitor = Tier1Monitor(seed=0).fit(ref, ref_groups)
    groups = np.repeat([f"v{i}" for i in range(30)], 2)
    labels = np.repeat(np.arange(30) % 2 == 0, 2).astype(int)
    base = rng.normal(0, 1, (60, 8))
    ladder, calls = {"none": base}, {"none": labels.copy()}
    for d, shift, flip in (("blur_1", 2.0, 1), ("blur_2", 3.0, 1), ("jpeg_1", 1.5, 0)):
        ladder[d] = base + shift
        c = labels.copy()
        c[labels == flip] = 1 - flip                 # every slide of one class called wrong
        calls[d] = c
    for k, d in enumerate(harmless):
        ladder[d] = base + 0.05                          # every harmless dose: the same small shift
        calls[d] = labels.copy()
    return monitor, ladder, groups, labels, calls


def test_the_line_separates_a_clear_ladder_and_carries_its_lock(tmp_path):
    monitor, ladder, groups, labels, calls = _lab()
    line = calibrate_alarm_line(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True,
                                resamples=5, **B, **ENC)
    assert line.detection == 1.0 and line.false_alarm <= 0.10 and line.batch_slides == (20, 20)
    batch = ladder["blur_2"][:20]
    result = monitor.score(batch, groups[:20])
    assert line.flagged(result, monitor, **ENC)
    assert batch_mmd2(monitor, batch) == pytest.approx(result.mmd_squared)
    with pytest.raises(LockMismatch):
        line.flagged(result, monitor, encoder_id="another", encoder_weights_sha256="0" * 64)
    with pytest.raises(LockMismatch):
        line.flagged(result, monitor, encoder_id="test-encoder", encoder_weights_sha256="1" * 64)
    other = Tier1Monitor(seed=0).fit(monitor._reference + 0.01, monitor._ref_groups)
    with pytest.raises(LockMismatch):
        line.flagged(result, other, **ENC)
    line.save(tmp_path / "line.npz")
    back = AlarmLine.load(tmp_path / "line.npz")
    assert back == line and back.flagged(result, monitor, **ENC)
    line.save(tmp_path / "line")                       # no suffix: written and read at exactly that path
    assert (tmp_path / "line").exists() and AlarmLine.load(tmp_path / "line") == line


def test_a_line_refuses_a_batch_of_another_size():
    monitor, ladder, groups, labels, calls = _lab()
    line = calibrate_alarm_line(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True,
                                resamples=5, **B, **ENC)
    for n in (10, 40):
        result = monitor.score(ladder["stain_0"][:n], groups[:n])
        with pytest.raises(ValueError, match="batches of 20 to 20 slides"):
            line.flagged(result, monitor, **ENC)


def test_the_guards_refuse_unsafe_verification_sets():
    monitor, ladder, groups, labels, calls = _lab()
    with pytest.raises(ValueError, match="never_used_to_train"):
        calibrate_alarm_line(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=False,
                             **B, **ENC)
    shared = groups.copy()
    shared[:2] = "r0"                                 # a reference patient in the verification set
    with pytest.raises(ValueError, match="disjoint"):
        calibrate_alarm_line(monitor, ladder, shared, labels, calls, verification_never_used_to_train_model=True,
                             **B, **ENC)
    no_groups = Tier1Monitor(seed=0).fit(monitor._reference)
    with pytest.raises(ValueError, match="group ids"):
        calibrate_alarm_line(no_groups, ladder, groups, labels, calls, verification_never_used_to_train_model=True,
                             **B, **ENC)
    with pytest.raises(ValueError, match="fewer than 3 times the batch size"):
        calibrate_alarm_line(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True,
                             batch_size=50, **ENC)


def test_qualification_passes_a_clear_ladder_with_finite_lr_and_per_family_rates():
    monitor, ladder, groups, labels, calls = _lab()
    q = qualify(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True, draws=200, **B,
                **ENC)
    assert q.verdict == "qualified" and q.detection[0] == 1.0
    assert np.isfinite(q.positive_likelihood_ratio).all() and q.positive_likelihood_ratio[1] >= 2.0
    assert set(q.per_family_detection) == {"blur", "jpeg", "stain", "clipped"}
    assert all(q.per_family_false_alarm[f][0] <= 0.5 for f in ("stain", "clipped")) and "37%" in q.limitations
    assert q.line is not None and q.line.lock is not None


def test_lr_plus_is_finite_when_nothing_false_alarms():
    from wsidrift.alarm import _lr_plus
    assert _lr_plus(1.0, 0.0, 100, 100) == pytest.approx((100.5 / 101) / (0.5 / 101))
    assert np.isfinite(_lr_plus(0.3, 0.0, 10, 10))


def test_the_bootstraps_batch_statistic_is_the_monitors():
    from wsidrift.alarm import _kernel_parts, _mmd2_rows
    monitor, ladder, groups, labels, calls = _lab()
    cxx, parts = _kernel_parts(monitor, ladder)
    for d in ("none", "blur_1", "stain_0"):
        for idx in (np.arange(10, 40), np.array([0, 0, 1, 5, 5, 5, 9, 12])):    # a patient drawn twice counts twice
            assert _mmd2_rows(cxx, parts[d], idx) == pytest.approx(batch_mmd2(monitor, ladder[d][idx]), abs=1e-12)


def test_in_sample_rates_sit_labelled_beside_the_out_of_family_rates():
    monitor, ladder, groups, labels, calls = _lab()
    q = qualify(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True, resamples=5,
                draws=50, **B, **ENC)
    assert q.false_alarm_in_sample == q.line.false_alarm <= 0.10 and q.detection_in_sample == q.line.detection
    assert q.false_alarm[0] > q.false_alarm_in_sample          # the honest figure is the out-of-family one
    assert q.bootstrap["levels"].startswith("patients") and q.bootstrap["draws"] == 50


def _one_family_lab(n_patients, seed):
    """One harmful family (blur, three identical doses) and one harmless (stain, four identical doses) that overlap,
    so that the family and dose levels of the bootstrap add little and the patients drive the interval."""
    rng = np.random.default_rng(seed)
    monitor = Tier1Monitor(seed=0).fit(rng.normal(0, 1, (40, 8)), np.repeat([f"r{i}" for i in range(20)], 2))
    groups = np.repeat([f"v{i}" for i in range(n_patients)], 2)
    labels = np.repeat(np.arange(n_patients) % 2, 2)
    base = rng.normal(0, 1, (2 * n_patients, 8))
    missed = np.where(labels == 1, 0, labels)                  # every positive slide called negative
    ladder, calls = {"none": base}, {"none": labels.copy()}
    for d in ("blur_1", "blur_2", "blur_3"):
        ladder[d], calls[d] = base + 0.4, missed
    for d in ("stain_0", "stain_1", "stain_2", "stain_3"):
        ladder[d], calls[d] = base + 0.3, labels.copy()
    return monitor, ladder, groups, labels, calls


def test_the_bootstrap_resamples_patients_within_class():
    for n in (20, 100):                                        # 20 patients: the data rule's floor, 10 per class
        q = qualify(*_one_family_lab(n, 0), verification_never_used_to_train_model=True, batch_size=10, resamples=5,
                    draws=50, **ENC)
        assert q.bootstrap["patients"] == {"positive": n // 2, "negative": n // 2}
        assert q.bootstrap["levels"] == "patients within class; families; doses within family"


def test_qualification_refuses_without_enough_data_and_never_loosens():
    monitor, ladder, groups, labels, calls = _lab(harmless=("stain_0", "stain_1", "clipped_0"))
    q = qualify(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True, resamples=5,
                draws=50, **B, **ENC)
    assert q.verdict.startswith("refused: not enough data") and q.line is None
    monitor, ladder, groups, labels, calls = _lab()
    for loose in ({"min_lr_lower": 1.5}, {"min_separation_lower": -0.1}, {"max_false_alarm": 0.2},
                  {"min_harmless_doses": 3}, {"min_patients_per_class": 9}, {"max_unresolved": 0.3}):
        with pytest.raises(ValueError, match="never the reverse"):
            qualify(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True, **ENC,
                    **loose)
    strict = qualify(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True,
                     resamples=5, draws=100, min_lr_lower=1e9, **B, **ENC)
    assert strict.verdict == "refused: below the floor"


def test_building_a_lock_leaves_the_monitor_unchanged():
    rng = np.random.default_rng(3)
    x, y = rng.normal(0, 1, (60, 4)), rng.normal(0, 1, (60, 4))
    m = Tier1Monitor(seed=0).fit(x, np.arange(60))
    a = m.score(y, np.arange(60, 120))
    lock_of(m, **ENC)                                   # the lock is built on the monitor that scores
    b = m.score(y, np.arange(60, 120))
    assert (a.mmd_squared, a.p_mmd, a.flagged) == (b.mmd_squared, b.p_mmd, b.flagged)
    assert lock_of(m, **ENC).matches(lock_of(m, **ENC)) == []


# ---- refusals added in review --------------------------------------------------------------------------------------

def test_qualify_refuses_a_set_no_larger_than_its_batches():
    # 2 patients, 4 slides, batches of 50: every batch would be the whole set and every interval zero wide
    monitor, ladder, groups, labels, calls = _lab()
    keep = np.isin(groups, ["v0", "v1"])
    q = qualify(monitor, {d: f[keep] for d, f in ladder.items()}, groups[keep], labels[keep],
                {d: c[keep] for d, c in calls.items()}, verification_never_used_to_train_model=True, resamples=5,
                draws=50, **ENC)
    assert q.verdict.startswith("refused: not enough data") and "fewer than 3 times the batch size" in q.verdict
    assert q.line is None and np.isnan(q.separation).all()


def test_qualify_refuses_too_few_patients_of_a_class():
    monitor, ladder, groups, labels, calls = _lab()
    keep = ~((labels == 1) & ~np.isin(groups, [f"v{i}" for i in range(0, 18, 2)]))   # 9 positive patients kept
    q = qualify(monitor, {d: f[keep] for d, f in ladder.items()}, groups[keep], labels[keep],
                {d: c[keep] for d, c in calls.items()}, verification_never_used_to_train_model=True, batch_size=10,
                resamples=5, draws=50, **ENC)
    assert q.verdict.startswith("refused: not enough data") and "9 patients with a positive slide" in q.verdict


def test_the_floor_counts_patients_as_the_bootstrap_does():
    # a patient with a positive and a negative slide is positive to the bootstrap, so it is not counted as negative
    monitor, ladder, groups, labels, calls = _lab()
    mixed = groups.copy()
    negatives = [f"v{i}" for i in range(1, 30, 2)]               # the 15 negative patients
    for k, g in enumerate(negatives[:6]):                        # 6 of them merged into positive patients
        mixed[groups == g] = f"v{2 * k}"
    q = qualify(monitor, ladder, mixed, labels, calls, verification_never_used_to_train_model=True, resamples=5,
                draws=50, **B, **ENC)
    assert "9 patients with negative slides only, fewer than 10" in q.verdict
    assert q.verdict.startswith("refused: not enough data")


def test_a_line_that_records_no_batch_sizes_asks_to_requalify():
    monitor, ladder, groups, labels, calls = _lab()
    line = calibrate_alarm_line(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True,
                                resamples=5, **B, **ENC)
    old = AlarmLine(**{**line.__dict__, "batch_slides": ()})
    with pytest.raises(ValueError, match="requalify"):
        old.flagged(monitor.score(ladder["none"][:20], groups=groups[:20]), monitor, **ENC)


def test_draws_whose_families_hold_one_kind_are_unresolved_and_too_many_refuse():
    # two families, one harmful and one harmless: about half the family draws hold one kind only
    q = qualify(*_one_family_lab(40, 0), verification_never_used_to_train_model=True, batch_size=10, resamples=5,
                draws=200, **ENC)
    assert q.bootstrap["unresolved"] > 0.3 * 200
    assert q.verdict.startswith("refused:") and "unresolved" in q.verdict


def test_dose_class_refuses_calls_and_labels_that_are_not_0_or_1():
    y = np.array([1] * 10 + [0] * 10)
    for bad in (np.where(y == 1, 0.7, 0.0), np.r_[y[:-1], np.nan]):
        with pytest.raises(ValueError):
            dose_class(y, y, bad)
    with pytest.raises(ValueError, match="0 and 1"):
        dose_class(np.where(y == 1, 2, 0), y, y)


def test_balanced_accuracy_cannot_be_computed_with_one_class_absent():
    y = np.ones(20, int)
    after = y.copy()
    after[0] = 0                                    # sensitivity falls 0.05; specificity and balanced accuracy undefined
    assert dose_class(y, y, after) == "harmless"
