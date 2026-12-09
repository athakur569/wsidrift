"""The default monitor: used only when a laboratory chooses none, labelled as the default, and backed by a versioned
evidence table shipped with the package."""

import json
import subprocess
import sys
from importlib import resources

import numpy as np
import pytest

import copy

from wsidrift.defaults import MONITORS, check_table, default_label, default_monitors, evidence_table
from wsidrift.report import check_batch, render_html, render_text


def batch(seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(40), 2)
    return np.clip(rng.beta(2, 2, 80) + shift, 0, 1), g


def test_the_table_is_shipped_and_names_s3_at_its_nominal_line():
    t = evidence_table()
    assert t["table"] == "default_monitor" and t["version"] == 1
    assert t["default"] == {**t["default"], "monitor": "S3", "line": "nominal", "alpha": 0.05}
    assert default_monitors() == ("S3",) and set(default_monitors()) <= set(MONITORS)
    raw = json.loads(resources.files("wsidrift").joinpath("evidence/default_monitor.json").read_text("utf-8"))
    assert raw == t


def test_the_table_holds_the_studys_numbers_with_their_sources():
    virchow, resnet = evidence_table()["evidence"]
    assert virchow["evaluable"] and virchow["status"] == "unpublished"
    assert round(virchow["detection_harmful"], 3) == 0.573 and round(virchow["false_alarm_harmless"], 3) == 0.030
    assert virchow["batches"] == {"harmful": 18520, "harmless": 9480}
    assert round(virchow["exact_comparison"]["false_alarm_harmless"], 3) == 0.029
    assert virchow["source"]["readings_sha256"].startswith("c4196f41")
    assert virchow["source"]["wsidrift"] == "77be0549fb7b0ecb8ce09c7d901f5683873bbb4d"
    assert virchow["settings"] | {} == {**virchow["settings"], "alpha": 0.05, "batch_cases": 47, "permutations": 199,
                                        "baseline_cases": [106, 123]}
    assert not resnet["evaluable"] and "Not evaluable" in resnet["reason"]
    assert resnet["source"]["readings_sha256"].startswith("62dd039b")
    assert "detection_harmful" not in resnet and "false_alarm_harmless" not in resnet     # the decided: no rates
    assert virchow["monitor"] == resnet["monitor"] == "S3"
    for e in (virchow, resnet):                                  # sources by commit and SHA-256, no file paths
        assert not any("/" in str(v) for v in e["source"].values())


def test_the_label_gives_the_rates_with_their_settings_and_drops_them_at_another_alpha():
    label = default_label()
    assert "57.3% of harmful batches detected and 3.0% (2.9% compared exactly) of harmless batches alarmed" in label
    assert "in the study: at alpha 0.05 on batches of 47 cases (about 50 slides) against a baseline of 106 to 123 " \
           "cases, with 199 permutations" in label                # the study's settings, not this check's
    assert "199 permutations" in label and default_label(0.05) == label
    other = default_label(0.1)
    assert "57.3%" not in other and "3.0%" not in other and "do not apply at this check's alpha 0.1" in other
    p0, g0 = batch(0)
    p1, g1 = batch(1)
    assert "57.3%" not in check_batch(p0, g0, p1, g1 + 40, alpha=0.1, n_permutations=199).default


def test_callers_get_a_copy_and_cannot_change_the_default():
    t = evidence_table()
    t["default"]["monitor"] = "S4"
    t["evidence"][0]["detection_harmful"] = 0.99
    assert default_monitors() == ("S3",) and evidence_table()["evidence"][0]["detection_harmful"] < 0.6


@pytest.mark.parametrize("change, message", [
    (lambda t: t["evidence"][0].pop("monitor"), "not the default"),
    (lambda t: t["evidence"][0].update(monitor="S4"), "not the default"),
    (lambda t: t["evidence"][0].pop("detection_harmful"), "gives no detection_harmful"),
    (lambda t: t["evidence"][0].update(false_alarm_harmless=True), "not a proportion"),
    (lambda t: t["evidence"][0].update(false_alarm_harmless="0.03"), "not a proportion"),
    (lambda t: t["evidence"][0].update(detection_harmful=1.2), "not a proportion"),
    (lambda t: t["evidence"][0].pop("settings"), "no settings"),
    (lambda t: t["evidence"][0]["settings"].update(permutations=0), "permutations"),
    (lambda t: t["evidence"][0]["exact_comparison"].update(readings_sha256="abc"), "exact comparison has no SHA-256"),
    (lambda t: t["evidence"][0]["exact_comparison"].update(false_alarm_harmless=-0.1), "not a proportion"),
    (lambda t: t["evidence"][1].update(detection_harmful=0.81), "not evaluable, so it gives no rates"),
    (lambda t: t["evidence"][1].pop("reason"), "gives no reason"),
    (lambda t: t["evidence"][1]["source"].update(readings_sha256="0" * 63), "has no SHA-256"),
    (lambda t: t["evidence"][0].update(evaluable=False), "gives no reason"),
    (lambda t: t["evidence"][0].update(evaluable=False, reason="x"), "not evaluable, so it gives no rates"),
    (lambda t: t["default"].update(alpha=True), "not a proportion"),
    (lambda t: t.update(default="S3"), "the default is not a mapping"),
    (lambda t: t.update(evidence={"study": "x"}), "not a list of studies"),
    (lambda t: t["evidence"].append("S3"), "a study is not a mapping"),
    (lambda t: t["evidence"][0].update(source="abc"), "source is not a mapping"),
    (lambda t: t["evidence"][0].update(batches=[1, 2]), "batches is not a mapping"),
    (lambda t: t["evidence"][0].update(exact_comparison=0.029), "exact comparison is not a mapping"),
])
def test_the_table_check_refuses_a_malformed_table(change, message):
    t = copy.deepcopy(evidence_table())
    check_table(copy.deepcopy(t))                               # the shipped table passes
    change(t)
    with pytest.raises(ValueError, match=message):
        check_table(t)


def test_a_table_that_is_not_a_mapping_is_refused_in_words():
    with pytest.raises(ValueError, match="the table is not a mapping"):
        check_table([evidence_table()])


def test_choosing_nothing_runs_the_default_and_says_so():
    p0, g0 = batch(0)
    p1, g1 = batch(1)
    c = check_batch(p0, g0, p1, g1 + 40, n_permutations=199)
    assert c.monitors == ["S3"] and c.default == default_label() and "the default" in c.default
    assert c.level_s3 == pytest.approx(0.025) and np.isnan(c.level_s4)    # S3 alone, at its nominal line
    assert all(np.isnan(v) for v in c.p_drop.values()) and c.flagged_estimates == []
    text = render_text(c)
    assert "the default (evidence table version 1" in text and "described, not monitored" in text
    assert "evidence table version 1" in render_html(c)


def test_a_laboratorys_choice_overrides_the_default():
    p0, g0 = batch(0)
    p1, g1 = batch(1)
    c = check_batch(p0, g0, p1, g1 + 40, n_permutations=999, monitors=("S3", "S4"))
    assert c.monitors == ["S3", "S4"] and c.default is None
    assert c.level_s3 == pytest.approx(0.005) and c.level_s4 == pytest.approx(0.01)   # 0.05 over 5 tests
    assert "chosen by the laboratory" in render_text(c)
    s4 = check_batch(p0, g0, p1, g1 + 40, n_permutations=999, monitors=("S4",))
    assert s4.monitors == ["S4"] and np.isnan(s4.p_outputs) and not s4.outputs_moved


def test_an_unknown_monitor_is_refused():
    p0, g0 = batch(0)
    for bad in (("S1",), (), ("S3", "S9")):
        with pytest.raises(ValueError, match="choose from"):
            check_batch(p0, g0, p0, g0 + 40, monitors=bad)


def test_the_command_names_the_default_and_takes_a_choice(tmp_path):
    for name, seed, start in (("base.csv", 0, 0), ("batch.csv", 1, 40)):
        p, g = batch(seed)
        rows = "".join(f"s{start}_{i},c{start + int(gi)},{pi}\n" for i, (pi, gi) in enumerate(zip(p, g)))
        (tmp_path / name).write_text("slide_id,case_id,prob\n" + rows)
    cmd = [sys.executable, "-m", "wsidrift.cli", "check", "--baseline", str(tmp_path / "base.csv"),
           "--batch", str(tmp_path / "batch.csv"), "--permutations", "199"]
    default = subprocess.run(cmd, capture_output=True, text=True)
    chosen = subprocess.run(cmd[:-1] + ["999", "--monitors", "S3,S4"], capture_output=True, text=True)
    assert default.returncode == 0 and "the default (evidence table version 1" in default.stdout
    assert chosen.returncode == 0 and "Monitors: S3, S4, chosen by the laboratory" in chosen.stdout
    for empty in ("", " , "):                                   # an empty choice is refused, not read as the default
        r = subprocess.run(cmd + ["--monitors", empty], capture_output=True, text=True)
        assert r.returncode != 0 and "name at least one of S3, S4" in r.stderr and "No signal" not in r.stdout


def test_the_json_is_strict_json(tmp_path):
    # the default run leaves S4's p-values undefined; they are written as null, not as the bare token NaN
    for name, seed, start in (("base.csv", 0, 0), ("batch.csv", 1, 40)):
        p, g = batch(seed)
        rows = "".join(f"s{start}_{i},c{start + int(gi)},{pi}\n" for i, (pi, gi) in enumerate(zip(p, g)))
        (tmp_path / name).write_text("slide_id,case_id,prob\n" + rows)
    out = tmp_path / "check.json"
    r = subprocess.run([sys.executable, "-m", "wsidrift.cli", "check", "--baseline", str(tmp_path / "base.csv"),
                        "--batch", str(tmp_path / "batch.csv"), "--permutations", "199", "--json", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "NaN" not in out.read_text()

    def refuse(token):
        raise ValueError(token)
    d = json.loads(out.read_text(), parse_constant=refuse)
    assert all(v is None for v in d["p_drop"].values()) and d["monitors"] == ["S3"]
