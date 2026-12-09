"""0.3.0: streams, fixes and the lab report refuse a failed slide, and the report names it. Simulated data only."""

import numpy as np
import pytest

from wsidrift.cli import main
from wsidrift.conformal import ConformalMartingale, ConformalSetMonitor, OnlineConformalMartingale
from wsidrift.describe import drift_profile
from wsidrift.prescribe import em_prevalence, quantile_matched_threshold, restandardise
from wsidrift.report import check_batch
from wsidrift.sequential import CusumMonitor

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(60, 8)), rng.normal(size=(40, 8))
G, H = np.arange(60) // 2, np.arange(40) // 2
P, Q = rng.beta(.5, 2, 60), rng.beta(.5, 2, 40)


def spoiled(a):
    b = a.copy()
    b[(0, 0) if b.ndim == 2 else 0] = np.nan
    return b


CALLS = {
    "s5 baseline": lambda: CusumMonitor(h=4).fit(spoiled(P)),
    "s5 stream": lambda: CusumMonitor(h=4).fit(P).update(np.nan),
    "s6a baseline": lambda: ConformalSetMonitor(.5, n_permutations=9).fit(spoiled(P), G),
    "s6a batch": lambda: ConformalSetMonitor(.5, n_permutations=9).fit(P, G).score(spoiled(Q), H),
    "s6b baseline": lambda: ConformalMartingale().fit(spoiled(P)),
    "s6b stream": lambda: ConformalMartingale().fit(P).update(np.nan),
    "s6b online stream": lambda: OnlineConformalMartingale().fit(P).update(np.nan),
    "quantile fix": lambda: quantile_matched_threshold(P, spoiled(Q)),
    "prevalence fix": lambda: em_prevalence(spoiled(Q), .3),
    "restandardise fix": lambda: restandardise(spoiled(Y), X.mean(0), X.std(0)),
    "describe": lambda: drift_profile(X, spoiled(Y)),
    "report": lambda: check_batch(P, G, spoiled(Q), H, n_permutations=9),
}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS.keys())
def test_a_nan_is_refused(call):
    with pytest.raises(ValueError, match="NaN or infinite"):
        call()


def test_a_failed_unit_cannot_erase_a_cusums_evidence():
    """Python's max(0.0, nan) is 0.0, so before the guard one NaN reset the statistic and the build-up was lost."""
    c = CusumMonitor(h=4).fit(P)
    c.update(float(P.mean() - 5 * P.std()))
    built_up = c.s
    assert built_up > 0
    with pytest.raises(ValueError):
        c.update(np.nan)
    assert c.s == built_up


def test_a_refused_stream_unit_leaves_the_state_as_it_was():
    m = OnlineConformalMartingale().fit(P)
    m.update(.4)
    value, n, size = m.value, m.n, len(m._ref)
    with pytest.raises(ValueError):
        m.update(np.nan)
    assert (m.value, m.n, len(m._ref)) == (value, n, size)
    c = CusumMonitor(h=4).fit(P)
    c.update(.1)
    s, n = c.s, c.n
    with pytest.raises(ValueError):
        c.update(np.nan)
    assert (c.s, c.n) == (s, n)


@pytest.mark.parametrize("cell", ["nan", "", "failed", "1.7"])
def test_check_stops_and_names_the_slide(tmp_path, cell):
    def write(name, rows):
        path = tmp_path / name
        path.write_text("slide_id,case_id,prob\n" + "".join(f"{a},{b},{c}\n" for a, b, c in rows))
        return str(path)
    base = write("b.csv", [(f"b{i}", f"c{i // 2}", f"{p:.4f}") for i, p in enumerate(P)])
    rows = [(f"n{i}", f"d{i // 2}", f"{p:.4f}") for i, p in enumerate(Q)]
    rows[3] = ("n3", "d1", cell)
    with pytest.raises(SystemExit) as e:
        main(["check", "--baseline", base, "--batch", write("n.csv", rows), "--permutations", "9"])
    assert "n3" in str(e.value.code)
