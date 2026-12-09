"""0.1 line: does the package do what its README says, mechanically?

Known defects of the literal 0.1.0 release are marked xfail(strict=True): they are recorded, and the suite fails if one
of them stops failing, so this record cannot go stale.
"""

import importlib
import importlib.metadata as md
import inspect

import numpy as np
import pytest

VERSION = md.version("wsidrift")
IS_010 = VERSION == "0.1.0"
LABEL_LIKE = {"label", "labels", "y", "y_true", "target", "targets", "stage", "truth", "ground_truth"}


@pytest.mark.parametrize("module", ["wsidrift", "wsidrift.monitor.divergence", "wsidrift.monitor.embedding",
                                    "wsidrift.monitor.validity_score", "wsidrift.monitor.pipeline", "wsidrift.cli"])
def test_core_modules_import(module):
    importlib.import_module(module)


@pytest.mark.xfail(IS_010, reason="0.1.0: SyntaxError in norm/reinhard.py (fixed in 0.1.1)", strict=True)
def test_norm_module_imports():
    importlib.import_module("wsidrift.norm")


@pytest.mark.xfail(IS_010, reason="0.1.0: MonitorPipeline passes arguments the monitors reject (fixed in 0.1.1)",
                   raises=TypeError, strict=True)
def test_readme_example_runs():
    from wsidrift.monitor.pipeline import MonitorPipeline

    rng = np.random.default_rng(0)
    reference = rng.standard_normal((500, 64))
    deployment = rng.standard_normal((100, 64)) + 0.5
    result = MonitorPipeline(alpha=0.05).fit(reference).score(deployment)
    assert result.invalid is True or result.invalid == np.True_
    assert {"t1_flagged", "t2_flagged", "invalid"} <= set(result.summary())


def test_no_public_monitor_function_takes_a_label():
    """The monitor is label-free by construction, in every version."""
    for name in ["wsidrift.monitor.divergence", "wsidrift.monitor.embedding", "wsidrift.monitor.validity_score",
                 "wsidrift.monitor.pipeline"]:
        mod = importlib.import_module(name)
        for attr, obj in inspect.getmembers(mod):
            if attr.startswith("_") or getattr(obj, "__module__", None) != name:
                continue
            fns = [obj] if inspect.isfunction(obj) else [m for _, m in inspect.getmembers(obj, inspect.isfunction)]
            for fn in fns:
                bad = set(inspect.signature(fn).parameters) & LABEL_LIKE
                assert not bad, f"{name}.{attr}.{fn.__name__} takes {bad}"


@pytest.mark.skipif(IS_010, reason="0.1.0 has a different CLI contract")
def test_cli_scores_a_batch(tmp_path, capsys):
    from wsidrift.cli import main

    rng = np.random.default_rng(1)
    ref, dep = tmp_path / "ref.npy", tmp_path / "dep.npy"
    np.save(ref, rng.standard_normal((120, 6)))
    np.save(dep, rng.standard_normal((60, 6)) + 1.0)
    out = tmp_path / "result.json"
    main(["score", "--reference", str(ref), "--deployment", str(dep), "--permutations", "49", "--output", str(out)])
    assert "T1=FLAGGED" in capsys.readouterr().out
    assert out.exists()


@pytest.mark.skipif(IS_010, reason="0.1.0 scores Tier 2 with invented zero logits when none are given")
def test_tier2_does_not_invent_energy_without_logits():
    from wsidrift.monitor.embedding import Tier2Monitor

    rng = np.random.default_rng(2)
    t2 = Tier2Monitor(n_bootstrap=200).fit(rng.standard_normal((200, 8)))
    result = t2.score(rng.standard_normal((50, 8)))
    assert result.energy_mean is None and result.threshold_energy is None


@pytest.mark.skipif(IS_010, reason="0.1.0 has no public energy function, and flagged the wrong tail")
def test_energy_is_higher_for_less_confident_logits():
    """Liu et al. 2020: out-of-distribution inputs have HIGHER energy. 0.1.0 flagged the wrong tail."""
    from wsidrift.monitor.embedding import energy

    confident = np.array([[8.0, -8.0], [-7.0, 7.0]])
    unsure = np.array([[0.1, -0.1], [-0.2, 0.2]])
    assert energy(unsure).mean() > energy(confident).mean()


@pytest.mark.skipif(IS_010, reason="0.1.0's thresholds are fixed guesses, so there is nothing to compare")
def test_and_rule_can_only_flag_a_subset_of_the_or_rule():
    """The conjunction cannot catch anything neither tier sees. It can only remove alarms."""
    from wsidrift.monitor.divergence import Tier1Monitor
    from wsidrift.monitor.embedding import Tier2Monitor
    from wsidrift.monitor.validity_score import ValidityMonitor

    rng = np.random.default_rng(3)
    ref = rng.standard_normal((150, 6))
    t1 = Tier1Monitor(alpha=0.05, n_permutations=49, seed=0).fit(ref)
    t2 = Tier2Monitor(alpha=0.05, n_bootstrap=200, seed=0).fit(ref)
    both, either = ValidityMonitor(t1, t2, require_both=True), ValidityMonitor(t1, t2, require_both=False)
    for shift in (0.0, 0.2, 0.4, 0.8):
        for _ in range(4):
            x = rng.standard_normal((60, 6)) + shift
            r_and, r_or = both.score(x, embeddings=x), either.score(x, embeddings=x)
            assert not (r_and.overall_flag and not r_or.overall_flag)
            assert r_and.overall_flag == (r_and.tier1.flagged and r_and.tier2.flagged)
            assert r_or.overall_flag == (r_or.tier1.flagged or r_or.tier2.flagged)
