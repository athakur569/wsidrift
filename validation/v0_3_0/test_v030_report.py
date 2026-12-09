"""0.3.0: the lab-facing check. The overall false-alarm promise, the refusal to read labels, and honest wording."""

import csv
import importlib
import inspect
import json

import numpy as np
import pytest

from wsidrift.cli import main
from wsidrift.describe import describe, drift_profile
from wsidrift.report import check_batch, render_html, render_text

LABEL_LIKE = {"label", "labels", "y", "y_true", "target", "targets", "stage", "truth", "ground_truth"}
ALPHA = 0.05


def scores(rng, n_cases=20, per=5, scale=1.0, shift=0.0):
    z = np.repeat(rng.normal(0, 1.5, n_cases), per) + rng.normal(0, 1.5, n_cases * per)
    return 1 / (1 + np.exp(-(z * scale + shift))), np.repeat(np.arange(n_cases), per)


def write(path, rows, extra=None):
    cols = ["slide_id", "case_id", "prob"] + ([extra] if extra else [])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, (p, g) in enumerate(rows):
            w.writerow([f"s{i}", g, p] + ([0] if extra else []))


def test_no_public_function_takes_a_label():
    for name in ["wsidrift.report", "wsidrift.describe"]:
        mod = importlib.import_module(name)
        for attr, obj in inspect.getmembers(mod):
            if attr.startswith("_") or getattr(obj, "__module__", None) != name:
                continue
            fns = [obj] if inspect.isfunction(obj) else [m for _, m in inspect.getmembers(obj, inspect.isfunction)]
            for fn in fns:
                bad = set(inspect.signature(fn).parameters) & LABEL_LIKE
                assert not bad, f"{name}.{attr}.{fn.__name__} takes {bad}"


def test_overall_false_alarm_rate_holds_across_all_the_tests_it_runs():
    """Five tests run on each batch, so without correction the overall rate would be well above alpha."""
    rng = np.random.default_rng(0)
    alerts = []
    for i in range(60):
        p0, g0 = scores(rng)
        p1, g1 = scores(rng)
        alerts.append(check_batch(p0, g0, p1, g1, n_permutations=399, seed=i).verdict == "alert")
    assert np.mean(alerts) <= ALPHA + 3 * np.sqrt(ALPHA * (1 - ALPHA) / 60)


def test_it_alerts_when_the_model_becomes_much_less_sure():
    rng = np.random.default_rng(1)
    alerts = []
    for i in range(20):
        p0, g0 = scores(rng)
        p1, g1 = scores(rng, scale=0.15, shift=-0.5)
        alerts.append(check_batch(p0, g0, p1, g1, n_permutations=399, seed=i).verdict == "alert")
    assert np.mean(alerts) >= 0.8


def test_a_clean_report_says_it_does_not_show_the_model_is_right():
    rng = np.random.default_rng(2)
    p0, g0 = scores(rng)
    p1, g1 = scores(rng)
    c = check_batch(p0, g0, p1, g1, n_permutations=99)
    assert "confident errors" in render_text(c)
    assert "confidently wrong" in render_html(c)
    assert "Not validated for clinical decisions" in render_html(c)


def test_an_alert_offers_opposite_fixes_and_states_what_each_assumes():
    rng = np.random.default_rng(3)
    p0, g0 = scores(rng)
    p1, g1 = scores(rng, scale=0.15, shift=-1.0)
    c = check_batch(p0, g0, p1, g1, n_permutations=199, baseline_prevalence=0.3)
    assumes = " ".join(o["assumes"] for o in c.options)
    assert "case mix did not" in assumes and "scores did not" in assumes
    assert any("labelled check" in o["action"] for o in c.options)


def test_cli_writes_reports(tmp_path, capsys):
    rng = np.random.default_rng(4)
    base, batch = tmp_path / "base.csv", tmp_path / "batch.csv"
    write(base, zip(*scores(rng)))
    write(batch, zip(*scores(rng)))
    out_h, out_j = tmp_path / "r.html", tmp_path / "r.json"
    with pytest.raises(SystemExit) as e:
        main(["check", "--baseline", str(base), "--batch", str(batch), "--permutations", "99",
              "--html", str(out_h), "--json", str(out_j)])
    assert e.value.code == 0
    assert out_h.read_text().startswith("<!doctype html>")
    assert json.loads(out_j.read_text())["verdict"] in ("alert", "no_signal")


@pytest.mark.parametrize("column", ["label", "Stage", "y_true", "diagnosis"])
def test_cli_refuses_a_file_with_a_label_column(tmp_path, column):
    rng = np.random.default_rng(5)
    base, batch = tmp_path / "base.csv", tmp_path / "batch.csv"
    write(base, zip(*scores(rng)))
    write(batch, zip(*scores(rng)), extra=column)
    with pytest.raises(SystemExit) as e:
        main(["check", "--baseline", str(base), "--batch", str(batch)])
    assert "never reads labels" in str(e.value)


def test_describe_names_the_nearest_simulated_damage():
    rng = np.random.default_rng(6)
    base = rng.normal(size=(500, 6))
    blur, stain = np.array([3.0, 2.0, 0, 0, 0, 0]), np.array([0, 0, 0, 2.5, -2.0, 0.0])
    p = drift_profile(base, rng.normal(size=(200, 6)) + blur)
    d = describe(p, {"blur": drift_profile(base, base + blur), "stain": drift_profile(base, base + stain)},
                 names=list("abcdef"))
    assert d.kind == "blur"
    assert {n for n, _ in d.top_statistics} >= {"a", "b"}


def test_describe_declines_to_name_a_change_unlike_any_template():
    rng = np.random.default_rng(7)
    base = rng.normal(size=(500, 6))
    other = np.array([0, 0, 0, 0, 0, 4.0])
    p = drift_profile(base, rng.normal(size=(200, 6)) + other)
    d = describe(p, {"blur": np.array([3.0, 2.0, 0, 0, 0, 0])})
    assert d.kind is None
    assert d.magnitude > 1


def test_known_limit_describe_names_a_kind_of_damage_when_nothing_changed():
    """The floor does not stop a name on a batch with no change; the magnitude is what separates them (in the CAMELYON17 rehearsal,
    unpublished, Describe named a kind of damage on batches with no change)."""
    rng = np.random.default_rng(11)
    templates = {k: rng.normal(size=8) for k in ("blur", "jpeg", "stain", "striping", "clipped")}
    named, null_magnitude = 0, []
    for _ in range(200):
        base, same = rng.normal(size=(300, 8)), rng.normal(size=(100, 8))
        d = describe(drift_profile(base, same), templates)
        named += d.kind is not None
        null_magnitude.append(d.magnitude)
    assert named / 200 > 0.2                      # about 0.35-0.42 across seeds, in this simulation
    shifted = describe(drift_profile(rng.normal(size=(300, 8)), rng.normal(size=(100, 8)) + 2 * templates["blur"]), templates)
    assert shifted.kind == "blur"
    assert shifted.magnitude > 5 * np.quantile(null_magnitude, 0.99)
