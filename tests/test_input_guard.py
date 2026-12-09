"""A failed slide must stop a monitor, never read as drift.

Before the guard, one NaN gave Tier 1 and S3 the smallest possible p-value (seen in the CAMELYON17 rehearsal).
"""

import numpy as np
import pytest

from wsidrift.clusters import cluster_permutation_test
from wsidrift.conformal import ConformalMartingale, ConformalSetMonitor, OnlineConformalMartingale, conformal_quantile
from wsidrift.describe import drift_profile
from wsidrift.monitor.divergence import Tier1Monitor
from wsidrift.monitor.embedding import Tier2Monitor
from wsidrift.output import OutputMonitor
from wsidrift.performance import PerformanceEstimator
from wsidrift.prescribe import em_prevalence, quantile_matched_threshold, restandardise
from wsidrift.report import check_batch
from wsidrift.sequential import CusumMonitor
from wsidrift.slide_flags import EmbeddingDistance, SlideFlagger, conformal_pvalues, low_confidence

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(60, 8)), rng.normal(size=(40, 8))
G, H = np.arange(60) // 2, np.arange(40) // 2
P, Q = rng.beta(.5, 2, 60), rng.beta(.5, 2, 40)


def spoiled(a, value=np.nan):
    b = a.astype(float).copy()
    b[(0, 0) if b.ndim == 2 else 0] = value
    return b


FEATURES = {
    "tier1 reference": lambda v: Tier1Monitor(n_permutations=9).fit(spoiled(X, v), G),
    "tier1 deployment": lambda v: Tier1Monitor(n_permutations=9).fit(X, G).score(spoiled(Y, v), H),
    "tier1 no groups": lambda v: Tier1Monitor(n_permutations=9).fit(X).score(spoiled(Y, v)),
    "tier1 fixed thresholds": lambda v: Tier1Monitor(mmd_threshold=.1, wass_threshold=.1).fit(X).score(spoiled(Y, v)),
    "tier2 reference": lambda v: Tier2Monitor().fit(spoiled(X, v), groups=G),
    "tier2 deployment": lambda v: Tier2Monitor().fit(X, groups=G).score(spoiled(Y, v), groups=H),
    "tier2 reference logits": lambda v: Tier2Monitor().fit(X, spoiled(X[:, :2], v), groups=G),
    "tier2 deployment logits": lambda v: Tier2Monitor().fit(X, X[:, :2], groups=G).score(Y, spoiled(Y[:, :2], v), groups=H),
    "embedding distance fit": lambda v: EmbeddingDistance(4).fit(spoiled(X, v)),
    "embedding distance score": lambda v: EmbeddingDistance(4).fit(X).score(spoiled(Y, v)),
    "restandardise": lambda v: restandardise(spoiled(Y, v), X.mean(0), X.std(0)),
    "profile baseline": lambda v: drift_profile(spoiled(X, v), Y),
    "profile batch": lambda v: drift_profile(X, spoiled(Y, v)),
    "s6 quantile": lambda v: conformal_quantile(spoiled(P, v)),
    "martingale baseline": lambda v: ConformalMartingale().fit(spoiled(P, v)),
    "martingale update": lambda v: ConformalMartingale().fit(P).update(v),
    "online martingale update": lambda v: OnlineConformalMartingale().fit(P).update(v),
    "cusum baseline": lambda v: CusumMonitor(h=4).fit(spoiled(P, v)),
    "cusum update": lambda v: CusumMonitor(h=4).fit(P).update(v),
    "flagger baseline": lambda v: SlideFlagger().fit(spoiled(P, v)),
    "flagger scores": lambda v: SlideFlagger().fit(P).flag(spoiled(Q, v)),
    "conformal p-values": lambda v: conformal_pvalues(P, spoiled(Q, v)),
    "permutation test": lambda v: cluster_permutation_test(lambda a, b: b.mean() - a.mean(), P, spoiled(Q, v), G, H, 9),
}
PROBS = {
    "s3 baseline": lambda p: OutputMonitor(n_permutations=9).fit(spoiled(P, p), G),
    "s3 batch": lambda p: OutputMonitor(n_permutations=9).fit(P, G).score(spoiled(Q, p), H),
    "s4 baseline": lambda p: PerformanceEstimator(n_boot=0, n_permutations=9).fit(spoiled(P, p), G),
    "s4 batch": lambda p: PerformanceEstimator(n_boot=0, n_permutations=9).fit(P, G).score(spoiled(Q, p), H),
    "s4 estimate": lambda p: PerformanceEstimator(n_boot=0, n_permutations=9).fit(P, G).estimate(spoiled(Q, p)),
    "s6 baseline": lambda p: ConformalSetMonitor(.5, n_permutations=9).fit(spoiled(P, p), G),
    "s6 batch": lambda p: ConformalSetMonitor(.5, n_permutations=9).fit(P, G).score(spoiled(Q, p), H),
    "s7 low confidence": lambda p: low_confidence(spoiled(Q, p)),
    "quantile baseline": lambda p: quantile_matched_threshold(spoiled(P, p), Q),
    "quantile batch": lambda p: quantile_matched_threshold(P, spoiled(Q, p)),
    "em": lambda p: em_prevalence(spoiled(Q, p), .3),
    "report baseline": lambda p: check_batch(spoiled(P, p), G, Q, H, n_permutations=9),
    "report batch": lambda p: check_batch(P, G, spoiled(Q, p), H, n_permutations=9),
}


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("call", FEATURES.values(), ids=FEATURES.keys())
def test_non_finite_features_are_refused(call, value):
    with pytest.raises(ValueError, match="NaN or infinite"):
        call(value)


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("call", PROBS.values(), ids=PROBS.keys())
def test_non_finite_probabilities_are_refused(call, value):
    with pytest.raises(ValueError, match="NaN or infinite"):
        call(value)


@pytest.mark.parametrize("value", [1.7, -0.2, 3.1])
@pytest.mark.parametrize("call", PROBS.values(), ids=PROBS.keys())
def test_a_value_that_is_not_a_probability_is_refused(call, value):
    with pytest.raises(ValueError, match="outside 0 to 1"):
        call(value)


def test_empty_input_is_refused_in_words():
    with pytest.raises(ValueError, match="empty"):
        Tier1Monitor(n_permutations=9).fit(X).score(Y[:0])
    with pytest.raises(ValueError, match="empty"):
        OutputMonitor(n_permutations=9).fit(P, G).score(Q[:0], H[:0])


def test_a_statistic_that_turns_nan_has_no_p_value():
    with pytest.raises(ValueError, match="no p-value"):
        cluster_permutation_test(lambda a, b: float("nan"), P, Q, G, H, 9)
    calls = iter(range(100))
    def nan_after_first(a, b):
        return 1.0 if next(calls) == 0 else float("nan")
    with pytest.raises(ValueError, match="permuted split"):
        cluster_permutation_test(nan_after_first, P, Q, G, H, 9)


def test_the_message_names_the_slides():
    ids = [f"slide_{i}" for i in range(len(Q))]
    with pytest.raises(ValueError, match="1 of 40 .*slide_0"):
        check_batch(P, G, spoiled(Q), H, slide_ids=ids, n_permutations=9)
    bad = Q.copy()
    bad[:7] = np.nan
    with pytest.raises(ValueError, match=r"7 of 40 .*slide_4 and 2 more"):
        check_batch(P, G, bad, H, slide_ids=ids, n_permutations=9)


def test_the_message_says_which_rows():
    with pytest.raises(ValueError, match="1 of 40 .*row 0"):
        Tier1Monitor(n_permutations=9).fit(X).score(spoiled(Y))


def test_clean_input_is_untouched():
    a = OutputMonitor(n_permutations=49).fit(P, G).score(Q, H)
    b = OutputMonitor(n_permutations=49).fit(P.tolist(), G).score(Q.tolist(), H)
    assert a == b
    assert 0 <= a.p_energy <= 1 and np.isfinite(a.energy)
    r = Tier1Monitor(n_permutations=49).fit(X, G).score(Y, H)
    assert np.isfinite(r.mmd_squared) and r.p_mmd > 1 / 50
    assert np.isfinite(Tier2Monitor().fit(X, groups=G).score(Y, groups=H).mahalanobis_mean)


def _write(path, rows):
    path.write_text("slide_id,case_id,prob\n" + "".join(f"{a},{b},{c}\n" for a, b, c in rows))
    return str(path)


@pytest.mark.parametrize("bad", ["nan", "", "failed", "1.7", "inf"])
def test_cli_stops_and_names_the_slide(tmp_path, capsys, bad):
    from wsidrift.cli import main
    base = _write(tmp_path / "b.csv", [(f"b{i}", f"c{i // 2}", f"{p:.4f}") for i, p in enumerate(P)])
    rows = [(f"n{i}", f"d{i // 2}", f"{p:.4f}") for i, p in enumerate(Q)]
    rows[3] = ("n3", "d1", bad)
    batch = _write(tmp_path / "n.csv", rows)
    with pytest.raises(SystemExit) as e:
        main(["check", "--baseline", base, "--batch", batch, "--permutations", "9"])
    assert "n3" in str(e.value.code)


def test_cli_score_stops_without_a_traceback(tmp_path):
    from wsidrift.cli import main
    a, b = tmp_path / "r.npy", tmp_path / "d.npy"
    np.save(a, X)
    np.save(b, spoiled(Y))
    with pytest.raises(SystemExit) as e:
        main(["score", "--reference", str(a), "--deployment", str(b), "--permutations", "9"])
    assert "NaN or infinite" in str(e.value.code)
