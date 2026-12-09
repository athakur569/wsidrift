"""Settings a check cannot use are refused in words: an alpha outside (0, 1), a threshold that is not a probability, and
a number of permutations that is not a positive whole number. A NaN alpha once made the check print "No signal." on a
batch whose positive rate went from 0% to 100%."""

import numpy as np
import pytest

from wsidrift.cli import main
from wsidrift.report import check_batch


def lab():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 2)
    return rng.uniform(0.0, 0.3, 60), g, rng.uniform(0.7, 1.0, 60), g + 30     # positive rate 0% -> 100%


@pytest.mark.parametrize("alpha", [float("nan"), 0, 0.0, 1, 1.5, float("inf"), -0.05, True, "0.05", None])
def test_an_alpha_outside_zero_to_one_is_refused(alpha):
    p0, g0, p1, g1 = lab()
    with pytest.raises(ValueError, match="alpha must be a false-alarm rate strictly between 0 and 1"):
        check_batch(p0, g0, p1, g1, alpha=alpha, n_permutations=999)


@pytest.mark.parametrize("threshold", [float("nan"), 2, -0.1, float("inf"), True, None])
def test_a_threshold_that_is_not_a_probability_is_refused(threshold):
    p0, g0, p1, g1 = lab()
    with pytest.raises(ValueError, match="threshold must be the model's operating threshold"):
        check_batch(p0, g0, p1, g1, threshold=threshold, n_permutations=999)


@pytest.mark.parametrize("n", [0, -5, 2.5, 999.0, True, None])
def test_permutations_that_are_not_a_positive_whole_number_are_refused(n):
    p0, g0, p1, g1 = lab()
    with pytest.raises(ValueError, match="permutations must be a positive whole number"):
        check_batch(p0, g0, p1, g1, n_permutations=n)


@pytest.mark.parametrize("threshold", [0, 0.0, 1, np.float64(0.5)])
def test_usable_settings_still_run(threshold):
    p0, g0, p1, g1 = lab()
    check_batch(p0, g0, p1, g1, threshold=threshold, alpha=np.float64(0.05), n_permutations=np.int64(999))


def _csvs(tmp_path):
    p0, g0, p1, g1 = lab()
    for name, p, g in (("baseline", p0, g0), ("batch", p1, g1)):
        (tmp_path / f"{name}.csv").write_text("slide_id,case_id,prob\n" + "".join(
            f"{name}{i},c{c},{v}\n" for i, (c, v) in enumerate(zip(g, p))))
    return ["check", "--baseline", str(tmp_path / "baseline.csv"), "--batch", str(tmp_path / "batch.csv")]


@pytest.mark.parametrize("option, value, message", [
    ("--alpha", "nan", "alpha must be"), ("--alpha", "1", "alpha must be"), ("--alpha", "inf", "alpha must be"),
    ("--threshold", "nan", "threshold must be"), ("--threshold", "2", "threshold must be"),
    ("--permutations", "-1", "permutations must be"), ("--permutations", "0", "permutations must be"),
])
def test_the_command_refuses_the_setting_instead_of_reporting_no_signal(tmp_path, capsys, option, value, message):
    with pytest.raises(SystemExit) as stop:
        main(_csvs(tmp_path) + [option, value])
    assert message in str(stop.value.code)
    assert "No signal" not in capsys.readouterr().out


def test_the_shift_that_a_nan_alpha_hid_is_an_alert(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        main(_csvs(tmp_path) + ["--permutations", "999"])
    assert stop.value.code == 0 and "No signal" not in capsys.readouterr().out


@pytest.mark.parametrize("option, value", [("--alpha", "nan"), ("--alpha", "1.5"), ("--permutations", "0")])
def test_score_refuses_the_setting_too(tmp_path, option, value):
    rng = np.random.default_rng(0)
    for name in ("ref", "dep"):
        np.save(tmp_path / f"{name}.npy", rng.standard_normal((40, 3)))
    with pytest.raises(SystemExit, match="must be"):
        main(["score", "--reference", str(tmp_path / "ref.npy"), "--deployment", str(tmp_path / "dep.npy"),
              option, value])
