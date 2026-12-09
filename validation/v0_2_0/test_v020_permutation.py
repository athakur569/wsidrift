"""0.2.0: the resampling rules learned in the CAMELYON17 rehearsal, as executable statements.

Rule 1 (P1, P1e): permute the unit the batches were assembled from.
Rule 2: every quantity in a permutation statistic must be unchanged by permuting the batch labels.
"""

import numpy as np
import pytest

from wsidrift.clusters import cluster_bootstrap, cluster_permutation_test

ALPHA, R = 0.05, 300
MARGIN = 3 * np.sqrt(ALPHA * (1 - ALPHA) / R)


def diff(a, b):
    return float(np.mean(b) - np.mean(a))


def test_pvalue_is_never_zero_and_has_the_right_resolution():
    a, b = np.zeros(20), np.ones(20) * 10
    g = np.repeat(np.arange(4), 5)
    _, p = cluster_permutation_test(diff, a, b, g, g, n_permutations=99, seed=0)
    assert 1 / 100 <= p <= 1


def test_needs_at_least_two_clusters_per_batch():
    with pytest.raises(ValueError):
        cluster_permutation_test(diff, np.zeros(5), np.ones(5), np.zeros(5), np.arange(5), n_permutations=9)


def test_holds_alpha_with_unequal_cluster_sizes():
    rng = np.random.default_rng(0)
    alarms = 0
    for i in range(R):
        sizes0, sizes1 = rng.integers(2, 9, 10), rng.integers(2, 9, 8)
        g0, g1 = np.repeat(np.arange(10), sizes0), np.repeat(np.arange(8), sizes1)
        x0 = rng.normal(0, 1, 10)[g0] + rng.normal(0, 1, len(g0))
        x1 = rng.normal(0, 1, 8)[g1] + rng.normal(0, 1, len(g1))
        _, p = cluster_permutation_test(diff, x0, x1, g0, g1, n_permutations=199, seed=i, two_sided=True)
        alarms += p < ALPHA
    assert alarms / R <= ALPHA + MARGIN


def test_rule1_clusters_with_real_effects():
    """Correlated members: permuting members over-alarms; permuting the cluster holds alpha."""
    rng = np.random.default_rng(1)
    member, cluster = 0, 0
    for i in range(R):
        g0, g1 = np.repeat(np.arange(10), 5), np.repeat(np.arange(10), 5)
        x0 = rng.normal(0, 1, 10)[g0] + rng.normal(0, 0.5, 50)
        x1 = rng.normal(0, 1, 10)[g1] + rng.normal(0, 0.5, 50)
        _, p = cluster_permutation_test(diff, x0, x1, np.arange(50), np.arange(50), 199, i, True)
        member += p < ALPHA
        _, p = cluster_permutation_test(diff, x0, x1, g0, g1, 199, i, True)
        cluster += p < ALPHA
    assert cluster / R <= ALPHA + MARGIN
    assert member / R >= 3 * ALPHA


def _hospitals(rng, n=5, slides=60, effect=1.0):
    h = np.repeat(np.arange(n), slides)
    return h, rng.normal(0, effect, n)[h] + rng.normal(0, 1, n * slides)


def _split_by_groups(rng, group):
    ids = rng.permutation(np.unique(group))
    half = np.isin(group, ids[: len(ids) // 2])
    return half


def test_rule1_groups_confined_to_one_hospital_need_group_level_permutation():
    """P1e: random groups of five INSIDE a hospital. No person, no stage: the groups only carry the hospital in blocks.
    A split by group moves hospitals in blocks, so the halves' hospital mix varies more than slide permutation allows."""
    rng = np.random.default_rng(2)
    slide, group = 0, 0
    for i in range(R):
        h, x = _hospitals(rng)
        g = np.empty(len(h), dtype=int)
        for k in np.unique(h):
            idx = rng.permutation(np.flatnonzero(h == k))
            g[idx] = k * 1000 + np.arange(len(idx)) // 5
        half = _split_by_groups(rng, g)
        _, p = cluster_permutation_test(diff, x[half], x[~half], np.flatnonzero(half), np.flatnonzero(~half),
                                        199, i, True)
        slide += p < ALPHA
        _, p = cluster_permutation_test(diff, x[half], x[~half], g[half], g[~half], 199, i, True)
        group += p < ALPHA
    assert group / R <= ALPHA + MARGIN
    assert slide / R >= 2 * ALPHA


def test_rule1_groups_across_hospitals_do_not_need_it():
    """P1e's control: random groups that ignore hospital. Slide permutation is fine, because blocks carry nothing."""
    rng = np.random.default_rng(3)
    slide = 0
    for i in range(R):
        _, x = _hospitals(rng)
        g = rng.permutation(len(x)) // 5
        half = _split_by_groups(rng, g)
        _, p = cluster_permutation_test(diff, x[half], x[~half], np.flatnonzero(half), np.flatnonzero(~half),
                                        199, i, True)
        slide += p < ALPHA
    assert slide / R <= ALPHA + MARGIN


def _mean_distance(a, b):
    return float(np.linalg.norm(a.mean(0) - b.mean(0)))


def test_rule2_a_projection_fitted_on_one_batch_breaks_the_test():
    """Fit a projection on the reference alone and two samples from one distribution look different."""
    rng = np.random.default_rng(4)
    r, reference_fitted, pooled = 80, 0, 0
    for i in range(r):
        a, b = rng.standard_normal((30, 120)), rng.standard_normal((30, 120))
        va = np.linalg.svd(a - a.mean(0), full_matrices=False)[2][:10].T
        all_ = np.vstack([a, b])
        vp = np.linalg.svd(all_ - all_.mean(0), full_matrices=False)[2][:10].T

        def projected_dispersion(x, y, v):
            # the statistic the fault shows up in: how much variance each batch has in the fixed space
            return float(np.var(y @ v, axis=0).sum() - np.var(x @ v, axis=0).sum())

        ids0, ids1 = np.arange(30), np.arange(30, 60)
        _, p = cluster_permutation_test(lambda x, y: projected_dispersion(x, y, va), a, b, ids0, ids1, 99, i, True)
        reference_fitted += p < ALPHA
        _, p = cluster_permutation_test(lambda x, y: projected_dispersion(x, y, vp), a, b, ids0, ids1, 99, i, True)
        pooled += p < ALPHA
    assert reference_fitted / r >= 0.5
    assert pooled / r <= ALPHA + 3 * np.sqrt(ALPHA * (1 - ALPHA) / r)


def test_cluster_bootstrap_resamples_whole_clusters():
    x = np.array([0.0] * 5 + [10.0] * 5)
    g = np.repeat([0, 1], 5)
    values = cluster_bootstrap(np.mean, x, g, n_boot=200, seed=0)
    assert set(np.round(values, 6)) <= {0.0, 5.0, 10.0}
