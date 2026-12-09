"""0.3.0: what the check and the alarm lines refuse, and the default monitor. A test that could never alarm must say so
rather than report "no signal"; a verification set too small for its batches must be refused rather than given
intervals of zero width; and when the laboratory chooses no monitor, the report must say which default ran."""

import numpy as np
import pytest

from wsidrift.alarm import calibrate_alarm_line, qualify
from wsidrift.cli import main
from wsidrift.monitor.divergence import Tier1Monitor
from wsidrift.report import check_batch, render_text

ENC = dict(encoder_id="sim-encoder", encoder_weights_sha256="b" * 64)


def lab(n_patients=30, seed=0):
    rng = np.random.default_rng(seed)
    monitor = Tier1Monitor(seed=0).fit(rng.normal(0, 1, (40, 6)), np.repeat([f"r{i}" for i in range(20)], 2))
    groups = np.repeat([f"v{i}" for i in range(n_patients)], 2)
    labels = np.repeat(np.arange(n_patients) % 2 == 0, 2).astype(int)     # each patient one class, two slides
    base = rng.normal(0, 1, (2 * n_patients, 6))
    ladder, calls = {"none": base}, {"none": labels.copy()}
    for dose, shift, wrong in (("blur_1", 2.0, 1), ("blur_2", 3.0, 1), ("jpeg_1", 2.5, 0)):
        ladder[dose], calls[dose] = base + shift, np.where(labels == wrong, 1 - wrong, labels)
    for dose in ("stain_0", "stain_1", "clipped_0", "clipped_1"):
        ladder[dose], calls[dose] = base + 0.05, labels.copy()
    return monitor, ladder, groups, labels, calls


def test_a_check_that_could_never_alarm_stops_instead_of_saying_no_signal(tmp_path):
    for name, start in (("baseline.csv", 0), ("batch.csv", 3)):
        rows = "".join(f"s{start}_{i},c{start + i // 2},0.999\n" for i in range(6))
        (tmp_path / name).write_text("slide_id,case_id,prob\n" + rows)
    with pytest.raises(SystemExit) as stop:
        main(["check", "--baseline", str(tmp_path / "baseline.csv"), "--batch", str(tmp_path / "batch.csv")])
    assert "could not raise an alarm" in str(stop.value.code)


def test_the_default_is_named_and_a_choice_replaces_it():
    rng = np.random.default_rng(4)
    p0, p1 = rng.random(100), rng.random(100)
    g = np.repeat(np.arange(50), 2)
    default = check_batch(p0, g, p1, g + 50, n_permutations=199)
    assert default.monitors == ["S3"] and "the default" in render_text(default)
    chosen = check_batch(p0, g, p1, g + 50, n_permutations=999, monitors=("S3", "S4"))
    assert chosen.default is None and "chosen by the laboratory" in render_text(chosen)


def test_four_cases_a_side_are_refused_rather_than_flagging_by_luck():
    # S3's tests do not change when the batches swap, so with as many cases on each side a split and its mirror both
    # reach the extreme: (1 + 1999 x 2/70) / 2000 = 0.029 is not below 0.025
    p0, p1, g = np.linspace(0.01, 0.2, 20), np.linspace(0.9, 0.999, 20), np.repeat(np.arange(4), 5)
    with pytest.raises(ValueError, match="could not raise an alarm"):
        check_batch(p0, g, p1, g + 4)


def test_a_verification_set_needs_three_times_the_batch_size():
    monitor, ladder, groups, labels, calls = lab(n_patients=29)              # 58 slides, batches of 20
    q = qualify(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True, batch_size=20,
                resamples=5, draws=50, **ENC)
    assert q.verdict.startswith("refused: not enough data") and "fewer than 3 times the batch size (60)" in q.verdict
    assert q.floor["min_slides"] == 60


def test_a_verification_set_no_larger_than_its_batches_is_refused():
    monitor, ladder, groups, labels, calls = lab(n_patients=2)
    q = qualify(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True, resamples=5,
                draws=50, **ENC)
    assert q.verdict.startswith("refused: not enough data") and q.line is None


def test_a_line_is_used_only_on_batches_of_the_size_that_set_it():
    monitor, ladder, groups, labels, calls = lab()
    line = calibrate_alarm_line(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True,
                                batch_size=20, resamples=5, **ENC)
    assert line.flagged(monitor.score(ladder["blur_2"][:20], groups[:20]), monitor, **ENC)
    with pytest.raises(ValueError, match="set on batches of"):
        line.flagged(monitor.score(ladder["blur_2"][:10], groups[:10]), monitor, **ENC)
