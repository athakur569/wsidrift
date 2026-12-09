"""S9 shadow disagreement: the vote, the null, power under shift, and the cluster permutation."""

import numpy as np
import pytest

from wsidrift.shadow import ShadowDisagreement, disagreement_rates, neighbours


def _clustered(rng, n_clusters, per, shift=0.0, k=20):
    centres = rng.normal(0, 1, (n_clusters, k))
    x = np.repeat(centres, per, axis=0) + rng.normal(0, 1, (n_clusters * per, k))
    x[:, 1] += shift
    decisions = (x[:, 0] > 0).astype(float)            # the deployed model's rule, fixed
    return x, decisions, np.repeat(np.arange(n_clusters), per)


def test_neighbours_exclude_self_and_are_nearest():
    x = np.array([[0.0], [1.0], [3.0], [10.0]])
    assert neighbours(x, 2).tolist() == [[1, 2], [0, 2], [1, 0], [2, 1]]


def test_vote_follows_baseline_neighbours_and_isolated_batch_slides_disagree():
    # 1-D: baseline slides at 0..3 (decisions 0,0,1,1); batch slide at 3.2 near baseline (decision 0, its baseline
    # neighbours say 1 -> disagree); batch slides at 100, 101, 102 far away, decisions all 1 (flipped votes -> 0 ->
    # disagree).
    x = np.array([[0.0], [1.0], [2.0], [3.0], [3.2], [100.0], [101.0], [102.0]])
    d = np.array([0, 0, 1, 1, 0, 1, 1, 1], float)
    in_batch = np.array([0, 0, 0, 0, 1, 1, 1, 1], bool)
    assert disagreement_rates(neighbours(x, 2), d, in_batch)[0] == pytest.approx(1.0)


def test_holds_alpha_when_nothing_changed():
    rng = np.random.default_rng(2)
    flags = []
    for i in range(80):
        x0, d0, g0 = _clustered(rng, 15, 4)
        x1, d1, g1 = _clustered(rng, 15, 4)
        flags.append(ShadowDisagreement(n_permutations=99, seed=i).fit(x0, d0, g0).score(x1, d1, g1).flagged)
    assert np.mean(flags) <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 80)


def test_detects_a_batch_unlike_the_baseline():
    rng = np.random.default_rng(3)
    flags = []
    for i in range(30):
        x0, d0, g0 = _clustered(rng, 15, 4)
        x1, d1, g1 = _clustered(rng, 15, 4, shift=4.0)
        flags.append(ShadowDisagreement(n_permutations=99, seed=i).fit(x0, d0, g0).score(x1, d1, g1).flagged)
    assert np.mean(flags) >= 0.6


def test_needs_two_clusters_per_side():
    rng = np.random.default_rng(4)
    x, d, g = _clustered(rng, 6, 3)
    with pytest.raises(ValueError):
        ShadowDisagreement(n_permutations=9).fit(x[:3], d[:3], g[:3]).score(x[3:], d[3:], g[3:])


def test_refuses_a_failed_slide_and_non_binary_decisions():
    rng = np.random.default_rng(5)
    x0, d0, g0 = _clustered(rng, 6, 3)
    x1, d1, g1 = _clustered(rng, 6, 3)
    x1[2, 0] = np.nan
    with pytest.raises(ValueError):
        ShadowDisagreement(n_permutations=9).fit(x0, d0, g0).score(x1, d1, g1)
    with pytest.raises(ValueError):
        ShadowDisagreement(n_permutations=9).fit(x0, d0 * 0.7, g0)
