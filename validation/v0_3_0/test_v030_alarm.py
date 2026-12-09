"""0.3.0: alarm lines a laboratory sets, and local qualification (experimental). What the line promises, on simulated
ladders, and two limits stated in the README: the 10% cap is an average over kinds of damage, and a kind of damage
the line was not set on can false-alarm far above it."""

import inspect

import numpy as np
import pytest

from wsidrift.alarm import AlarmLine, LockMismatch, calibrate_alarm_line, cap_line, dose_class, qualify
from wsidrift.monitor.divergence import Tier1Monitor

ENC = dict(encoder_id="sim-encoder", encoder_weights_sha256="a" * 64)
LABEL_LIKE = {"label", "labels", "y", "y_true", "target", "targets", "truth", "ground_truth", "calls"}


def false_alarms(score, harmful, family, line):
    return {f: (score[~harmful & (family == f)] > line).mean() for f in np.unique(family[~harmful])}


def lab(harmless_shift, seed=0):
    """20 reference patients and 30 verification patients (15 positive, 15 negative), two slides each; three harmful
    doses (large shift, one class called wrong) and four harmless ones (calls unchanged) in two families, shifted by
    ``harmless_shift``."""
    rng = np.random.default_rng(seed)
    monitor = Tier1Monitor(seed=0).fit(rng.normal(0, 1, (40, 6)), np.repeat([f"r{i}" for i in range(20)], 2))
    groups = np.repeat([f"v{i}" for i in range(30)], 2)
    labels = np.repeat(np.arange(30) % 2 == 0, 2).astype(int)
    base = rng.normal(0, 1, (60, 6))
    ladder, calls = {"none": base}, {"none": labels.copy()}
    for dose, shift, wrong in (("blur_1", 2.0, 1), ("blur_2", 3.0, 1), ("jpeg_1", 2.5, 0)):
        ladder[dose] = base + shift
        calls[dose] = np.where(labels == wrong, 1 - wrong, labels)
    for dose, shift in zip(("stain_0", "stain_1", "clipped_0", "clipped_1"), harmless_shift):
        ladder[dose], calls[dose] = base + shift, labels.copy()
    return monitor, ladder, groups, labels, calls


def test_the_line_meets_the_cap_on_the_batches_that_set_it():
    rng = np.random.default_rng(7)
    for _ in range(100):
        harmful = rng.random(240) < 0.4
        family = rng.choice(np.array(["blur", "stain", "jpeg"]), 240)
        score = rng.gamma(2, 1, 240) + 2 * harmful
        line = cap_line(score, harmful, family)
        assert np.mean(list(false_alarms(score, harmful, family, line).values())) <= 0.10 + 1e-12


def test_known_limit_the_cap_is_an_average():
    # three harmless kinds: two never alarm, one alarms on 30% of its batches; the average is exactly 10%
    family = np.repeat(["quiet_a", "quiet_b", "loud", "harmful"], 10)
    score = np.concatenate([np.zeros(10), np.zeros(10), np.r_[np.zeros(7), np.ones(3)], np.full(10, 2.0)])
    harmful = family == "harmful"
    line = cap_line(score, harmful, family)
    assert line == 0.0
    assert false_alarms(score, harmful, family, line)["loud"] == pytest.approx(0.30)


def test_known_limit_an_unseen_kind_of_damage_can_false_alarm_far_above_the_cap():
    # the clipped doses shift the features as much as harmful damage does but leave the calls unchanged
    monitor, ladder, groups, labels, calls = lab(harmless_shift=(0.05, 0.05, 2.5, 2.5))
    q = qualify(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True, batch_size=20,
                resamples=5, draws=50, **ENC)
    assert q.per_family_false_alarm["clipped"][0] > 0.5 and q.per_family_false_alarm["stain"][0] <= 0.10


def test_a_clear_ladder_qualifies_and_the_line_is_then_used_without_labels():
    monitor, ladder, groups, labels, calls = lab(harmless_shift=(0.05, 0.05, 0.05, 0.05))
    q = qualify(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True, batch_size=20,
                resamples=5, draws=100, **ENC)
    assert q.verdict == "qualified" and q.detection[0] == 1.0
    assert not LABEL_LIKE & set(inspect.signature(AlarmLine.flagged).parameters)
    result = monitor.score(ladder["blur_2"][:20], groups[:20])
    assert q.line.flagged(result, monitor, **ENC)
    with pytest.raises(LockMismatch):
        q.line.flagged(result, monitor, encoder_id="another-encoder", encoder_weights_sha256="a" * 64)


def test_the_verification_slides_must_be_new_to_the_model():
    monitor, ladder, groups, labels, calls = lab(harmless_shift=(0.05, 0.05, 0.05, 0.05))
    with pytest.raises(ValueError, match="never_used_to_train"):
        calibrate_alarm_line(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=False,
                             batch_size=20, **ENC)


def test_a_drop_exactly_on_a_bound_is_on_the_bound():
    y = np.r_[np.ones(20), np.zeros(30)].astype(int)
    before = np.r_[np.ones(20), np.zeros(27), np.ones(3)]     # specificity 27 of 30
    after = np.r_[np.ones(20), np.zeros(24), np.ones(6)]      # 24 of 30: a drop of exactly 0.10
    assert dose_class(y, before, after) == "harmful"
