"""Inputs that used to pass silently and now stop with a message: a calibration set too small for its quantile, a
CUSUM baseline without spread, a prevalence given as a percentage, cluster ids that do not match their values, and a
damage ladder dose that does not exist."""

import numpy as np
import pytest

from wsidrift.clusters import cluster_bootstrap, cluster_permutation_test
from wsidrift.conformal import conformal_quantile
from wsidrift.ladder import dose
from wsidrift.prescribe import em_prevalence, prevalence_adjusted_threshold
from wsidrift.report import check_batch
from wsidrift.sequential import CusumMonitor


def test_the_conformal_quantile_refuses_a_calibration_set_too_small_for_its_coverage():
    with pytest.raises(ValueError, match="at least 9 scores"):
        conformal_quantile(np.linspace(0, 1, 8), alpha=0.10)            # rank 9 of 8 would be needed
    assert conformal_quantile(np.linspace(0, 1, 9), alpha=0.10) == 1.0   # rank 9 of 9 exists


def test_cusum_refuses_a_baseline_it_cannot_scale_by():
    with pytest.raises(ValueError, match="at least 2"):
        CusumMonitor().fit([0.8])
    with pytest.raises(ValueError, match="all equal"):
        CusumMonitor().fit([0.8, 0.8, 0.8])
    assert CusumMonitor().fit([0.7, 0.8, 0.9]).sd0 > 0


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 30.0])
def test_a_prevalence_outside_0_to_1_is_refused(bad):
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        em_prevalence(np.full(10, 0.5), bad)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        prevalence_adjusted_threshold(0.3, bad)


def test_a_prevalence_given_as_a_percentage_is_named_as_one():
    with pytest.raises(ValueError, match="looks like a percentage: pass 0.3"):
        em_prevalence(np.full(10, 0.5), 30)
    p, g = np.random.default_rng(0).random(60), np.repeat(np.arange(30), 2)
    with pytest.raises(ValueError, match="percentage"):
        check_batch(p, g, p, g + 30, baseline_prevalence=30)            # checked before anything runs


def test_cluster_ids_of_another_length_are_refused():
    x = np.arange(10.0)
    with pytest.raises(ValueError, match="one cluster id per slide"):
        cluster_permutation_test(lambda a, b: 0.0, x, x, np.arange(9), np.arange(10) + 10)
    with pytest.raises(ValueError, match="one cluster id per slide"):
        cluster_bootstrap(np.mean, x, np.arange(11))


@pytest.mark.parametrize("name", ["blur", "blur_-1", "blur_99", "blur_x", "fog_1"])
def test_a_dose_that_does_not_exist_is_refused(name):
    with pytest.raises(ValueError, match="unknown dose"):
        dose(name)
