"""A test that could never reach its level is refused, not reported as "no signal".

A permutation test's p-value for the most extreme batch possible is about (1 + permutations x f) / (permutations + 1),
where f is the share of the ways to split the clusters that reach that extreme: one split, or a split and its mirror
when the statistic does not change as the batches swap and the two sides hold as many clusters. A conformal p-value's
smallest is 1 / (baseline slides + 1). When that is not below the level the test flags at, it reports "no signal"
whatever the data, or flags only by the luck of its permutations.
"""

import subprocess
import sys

import numpy as np
import pytest

from wsidrift.clusters import cluster_permutation_test, smallest_p
from wsidrift.output import OutputMonitor
from wsidrift.report import check_batch, render_html, render_text
from wsidrift.shadow import ShadowDisagreement
from wsidrift.slide_flags import SlideFlagger


def diff(a, b):
    return float(np.mean(b) - np.mean(a))


def test_the_smallest_p_value():
    assert smallest_p(99, 40, 40) == pytest.approx(0.01)
    assert smallest_p(999, 2, 2) == pytest.approx((1 + 999 / 6) / 1000)     # C(4, 2) = 6 ways to split 4 clusters
    assert smallest_p(999, 2, 2, symmetric=True) == pytest.approx((1 + 999 * 2 / 6) / 1000)   # and the mirror
    assert smallest_p(999, 2, 3, symmetric=True) == pytest.approx((1 + 999 / 10) / 1000)   # unequal sides: no mirror
    assert smallest_p(999, 4, 4, symmetric=True) == pytest.approx((1 + 999 * 2 / 70) / 1000)   # 0.0295


def test_a_symmetric_test_counts_the_mirror_split():
    # 4 clusters a side, 999 permutations, level 0.025: one-sided, (1 + 999/70)/1000 = 0.015 can be reached; two-sided,
    # a split and its mirror both reach the extreme, (1 + 999 x 2/70)/1000 = 0.0295, which cannot
    x, g = np.r_[np.zeros(8), np.ones(8)], np.repeat(np.arange(8), 2)
    cluster_permutation_test(diff, x[:8], x[8:], g[:8], g[8:], n_permutations=999, alpha=0.025)
    with pytest.raises(ValueError, match="could never flag"):
        cluster_permutation_test(diff, x[:8], x[8:], g[:8], g[8:], n_permutations=999, alpha=0.025, two_sided=True)
    with pytest.raises(ValueError, match="could never flag"):
        cluster_permutation_test(lambda a, b: abs(diff(a, b)), x[:8], x[8:], g[:8], g[8:], n_permutations=999,
                                 alpha=0.025, symmetric=True)
    with pytest.raises(ValueError, match="could never flag"):                    # S3's energy test at 0.05 / 2
        OutputMonitor(alpha=0.05, n_permutations=999).fit(np.full(8, 0.1), g[:8]).score(np.full(8, 0.95), g[8:])


def test_four_cases_a_side_are_refused_not_left_to_the_luck_of_the_permutations():
    # the review's case: 4 cases a side, 20 slides each, baseline 0.01 to 0.2, batch 0.9 to 0.999. Before, S3's tests
    # passed the refusal (1/70 < 0.025) and flagged in about 20 of 100 seeds; the extreme's expected p is 0.029
    p0, p1, g = np.linspace(0.01, 0.2, 20), np.linspace(0.9, 0.999, 20), np.repeat(np.arange(4), 5)
    for seed in range(3):
        with pytest.raises(ValueError, match="could not raise an alarm"):
            check_batch(p0, g, p1, g + 4, seed=seed)
    with pytest.raises(ValueError, match="S3 could never flag"):                # 5 a side, S3 and S4: 2/252 > 0.005
        check_batch(np.linspace(0.01, 0.2, 25), np.repeat(np.arange(5), 5), np.linspace(0.9, 0.999, 25),
                    np.repeat(np.arange(5, 10), 5), monitors=("S3", "S4"))


def test_a_baseline_too_small_for_slide_flags_still_runs_the_alerting_monitors():
    # 15 baseline slides: S7's smallest p-value, 1/16, is not below 0.05, so no slide could be flagged; S3 can still
    # alarm, so the check runs and says slide flags are unavailable
    p0, g0 = np.linspace(0.05, 0.3, 15), np.arange(15)
    c = check_batch(p0, g0, np.linspace(0.8, 0.99, 15), np.arange(15, 30))
    assert c.verdict == "alert" and c.flagged_slides == [] and np.isnan(c.flag_rate)
    assert c.slide_flags_note.startswith("Slide flags are unavailable for this baseline")
    assert "Slide flags are unavailable" in render_text(c) and "Slide flags are unavailable" in render_html(c)


def test_the_permutation_test_refuses_too_few_permutations_for_its_level():
    rng = np.random.default_rng(0)
    a, b = rng.random(80), rng.random(80)
    g = np.arange(80)
    with pytest.raises(ValueError, match="could never flag"):
        cluster_permutation_test(diff, a, b, g, g + 80, n_permutations=99, alpha=0.01)
    cluster_permutation_test(diff, a, b, g, g + 80, n_permutations=199, alpha=0.01)
    cluster_permutation_test(diff, a, b, g, g + 80, n_permutations=99)      # no level given: no check


def test_the_permutation_test_refuses_too_few_clusters_for_its_level():
    x = np.r_[np.zeros(4), np.ones(4)]
    with pytest.raises(ValueError, match="2 and 2 clusters"):
        cluster_permutation_test(diff, x[:4], x[4:], [0, 0, 1, 1], [2, 2, 3, 3], n_permutations=999, alpha=0.05)


def test_s3_refuses_where_its_halved_level_cannot_be_reached():
    p0, p1 = np.full(80, 0.3), np.full(80, 0.9)
    g = np.arange(80)
    with pytest.raises(ValueError, match="could never flag"):          # 1/40 = 0.025 is not below 0.05/2
        OutputMonitor(alpha=0.05, n_permutations=39).fit(p0, g).score(p1, g + 80)
    assert OutputMonitor(alpha=0.05, n_permutations=199).fit(p0, g).score(p1, g + 80).flagged


def test_the_check_refuses_three_cases_a_side():
    p = np.full(6, 0.999)
    with pytest.raises(ValueError, match="could not raise an alarm"):
        check_batch(p, [0, 0, 1, 1, 2, 2], p, [3, 3, 4, 4, 5, 5])


def test_the_check_refuses_too_few_permutations_for_the_chosen_tests():
    rng = np.random.default_rng(1)
    p0, p1, g = rng.random(80), rng.random(80), np.repeat(np.arange(40), 2)
    with pytest.raises(ValueError, match="S3 could never flag"):       # S3 and S4: S3 at 0.005 against 1/100
        check_batch(p0, g, p1, g + 40, n_permutations=99, monitors=("S3", "S4"))
    assert check_batch(p0, g, p1, g + 40, n_permutations=99).monitors == ["S3"]    # the default S3 at 0.025 can


def test_the_command_exits_with_an_error_instead_of_no_signal(tmp_path):
    for name, start in (("base.csv", 0), ("batch.csv", 3)):
        rows = "".join(f"s{start + i},c{start + i // 2},0.999\n" for i in range(6))
        (tmp_path / name).write_text("slide_id,case_id,prob\n" + rows)
    r = subprocess.run([sys.executable, "-m", "wsidrift.cli", "check", "--baseline", str(tmp_path / "base.csv"),
                        "--batch", str(tmp_path / "batch.csv")], capture_output=True, text=True)
    assert r.returncode != 0 and "could not raise an alarm" in r.stderr and "No signal" not in r.stdout


def test_s7_refuses_a_baseline_too_small_to_flag_any_slide():
    for n in (10, 19):                                                  # 1/11 and 1/20 are not below 0.05
        with pytest.raises(ValueError, match="S7 could never flag"):
            SlideFlagger(0.05).fit(np.linspace(0, 1, n))
    SlideFlagger(0.05).fit(np.linspace(0, 1, 20))                       # 1/21 is


def test_s9_refuses_two_clusters_against_two():
    rng = np.random.default_rng(2)
    s9 = ShadowDisagreement(k=1).fit(rng.normal(0, 1, (4, 3)), [0, 1, 0, 1], [0, 0, 1, 1])
    with pytest.raises(ValueError, match="S9 .* could never flag"):
        s9.score(rng.normal(0, 1, (4, 3)), [0, 1, 0, 1], [2, 2, 3, 3])
