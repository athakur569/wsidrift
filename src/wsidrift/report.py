"""One-page check of a batch of slides against a validated baseline: detect, describe, prescribe. Label-free.

Input is the deployed model's probability for each slide, and a case id so that slides of one case move together. No
labels and no access to the model's internals.

The laboratory chooses which batch monitors raise the alert: S3 (the model's outputs moved) and S4 (estimated
accuracy fell). If it chooses none, the default runs: S3 at its nominal line, named with its evidence in a versioned
table shipped with the package (``wsidrift.defaults``). The overall false-alarm rate is held at ``alpha`` by
Bonferroni across the chosen tests (S3 counts once, each S4 estimate is its own test). S7's per-slide flags are always
listed; they describe the batch and do not raise the alert. A setting in which a chosen test could never flag is
refused before anything runs, rather than reported as "no signal". When S7 could never flag a slide (too few baseline
slides), the chosen tests still run and the check says that slide flags are unavailable for this baseline.

What a clean result means: no evidence that the model's outputs have moved. It does not mean the model is right.
A model that has become confidently wrong looks the same to anything built on its own outputs. This check says when a
labelled verification is worth doing; it does not replace one.
"""

from __future__ import annotations

import html
from dataclasses import asdict, dataclass, field

import numpy as np

from ._exact import _at_least
from .clusters import require_reachable
from .defaults import MONITORS, default_label, default_monitors
from .guards import probabilities, settings
from .output import OutputMonitor
from .performance import ESTIMATORS, PerformanceEstimator
from .prescribe import _prevalence, em_prevalence, prevalence_adjusted_threshold, quantile_matched_threshold
from .slide_flags import SlideFlagger, low_confidence


def n_tests(monitors) -> int:
    """The tests the overall false-alarm rate is split over: S3 counts once, each S4 estimate is its own test."""
    return ("S3" in monitors) + ("S4" in monitors) * len(ESTIMATORS)


@dataclass
class Check:
    verdict: str                         # "alert" or "no_signal"
    n_baseline: int
    n_batch: int
    threshold: float
    alpha: float
    outputs_moved: bool
    positive_rate_baseline: float
    positive_rate_batch: float
    p_outputs: float
    estimated_baseline: dict
    estimated_batch: dict
    estimated_drop: dict
    p_drop: dict
    flagged_estimates: list
    flagged_slides: list
    flag_rate: float
    expected_flag_rate: float
    options: list = field(default_factory=list)
    monitors: list = field(default_factory=list)     # the batch monitors that could raise the alert
    default: str | None = None                       # the default's label when the laboratory chose none
    level_s3: float = float("nan")                   # each of S3's two tests flags at p below this
    level_s4: float = float("nan")                   # each S4 estimate flags at p below this (and a preset fall)
    slide_flags_note: str | None = None              # why S7's slide flags are unavailable, when they are

    def to_dict(self) -> dict:
        return asdict(self)


def check_batch(baseline_probs, baseline_cases, batch_probs, batch_cases, slide_ids=None, threshold: float = 0.5,
                alpha: float = 0.05, n_permutations: int = 1999, seed: int = 0,
                baseline_prevalence: float | None = None, monitors=None) -> Check:
    """Run the chosen batch monitors (``monitors``: any of "S3", "S4"; None runs the default) and S7's per-slide flags,
    and collect the options that apply. See the module docstring for what this means and what it refuses."""
    settings(alpha, threshold, n_permutations)
    chosen = default_monitors() if monitors is None else tuple(dict.fromkeys(monitors))
    if not chosen or set(chosen) - set(MONITORS):
        raise ValueError(f"monitors: choose from {', '.join(MONITORS)} (or none, for the default)")
    p0, g0 = probabilities(baseline_probs, "baseline"), np.asarray(baseline_cases)
    p1, g1 = probabilities(batch_probs, "batch", slide_ids), np.asarray(batch_cases)
    if len(p0) != len(g0) or len(p1) != len(g1):
        raise ValueError("one case id per slide")
    if baseline_prevalence is not None:
        _prevalence(baseline_prevalence, "the baseline prevalence")
    per_test = alpha / n_tests(chosen)
    level_s3 = per_test / 2 if "S3" in chosen else float("nan")
    level_s4 = per_test if "S4" in chosen else float("nan")
    n_ref, n_dep = len(np.unique(g0.astype(str))), len(np.unique(g1.astype(str)))
    never = []
    for name, level in (("S3", level_s3), ("S4", level_s4)):
        if name in chosen:
            try:
                require_reachable(level, n_permutations, n_ref, n_dep, name, symmetric=name == "S3")
            except ValueError as e:
                never.append(str(e))
    if never:
        raise ValueError("Refused: this check could not raise an alarm whatever the data.\n" + "\n".join(never))

    rate0, rate1 = float(np.mean(p0 >= threshold)), float(np.mean(p1 >= threshold))
    s3_flagged, p_outputs = False, float("nan")
    if "S3" in chosen:
        s3 = OutputMonitor(threshold, 2 * level_s3, n_permutations, seed).fit(p0, g0).score(p1, g1)
        s3_flagged, p_outputs = bool(s3.flagged), min(s3.p_energy, s3.p_positive_rate)
    pe = PerformanceEstimator(threshold, alpha=level_s4 if "S4" in chosen else alpha, n_boot=0,
                              n_permutations=n_permutations, seed=seed).fit(p0, g0)
    if "S4" in chosen:
        s4 = pe.score(p1, g1)
        est0, est1, drop, p_drop = s4.baseline, s4.batch, s4.drop, s4.p_value
        flagged_estimates = [k for k in ESTIMATORS if s4.flagged[k]]
    else:                                       # described, not tested
        est0, est1 = pe._est0, pe.estimate(p1)
        drop = {k: est0[k] - est1[k] for k in ESTIMATORS}
        p_drop, flagged_estimates = {k: float("nan") for k in ESTIMATORS}, []
    slide_note, flagged, flag_rate = None, [], float("nan")
    if _at_least(1 / (len(p0) + 1), alpha):            # S7 describes; it cannot stop the alerting monitors
        slide_note = (f"Slide flags are unavailable for this baseline: with {len(p0)} baseline slides the smallest "
                      f"p-value is 1/{len(p0) + 1}, not below {alpha:.4g}, so no slide could be flagged.")
    else:
        pvals, flags = SlideFlagger(alpha).fit(low_confidence(p0, threshold)).flag(low_confidence(p1, threshold))
        ids = list(slide_ids) if slide_ids is not None else [str(i) for i in range(len(p1))]
        flagged = sorted(((str(ids[i]), float(pvals[i])) for i in np.flatnonzero(flags)), key=lambda t: t[1])
        flag_rate = float(flags.mean())
    verdict = "alert" if s3_flagged or flagged_estimates else "no_signal"

    options = []
    if verdict == "alert":
        options.append({"action": "Run a labelled check on a sample of this batch",
                        "assumes": "nothing", "value": None,
                        "note": "The only way to know whether accuracy really fell."})
        options.append({"action": "Look at the case mix first",
                        "assumes": "nothing", "value": None,
                        "note": "Fewer tumours, or more small metastases, move these numbers with nothing wrong."})
        options.append({"action": "Reset the cut-off so the positive rate matches the baseline",
                        "assumes": "the scores moved and the case mix did not",
                        "value": quantile_matched_threshold(p0, p1, threshold),
                        "note": "If the case mix really changed, this manufactures positives."})
        if baseline_prevalence is not None:
            est = em_prevalence(p1, baseline_prevalence)
            options.append({"action": f"Adjust the cut-off for an estimated prevalence of {est:.2f}",
                            "assumes": "the case mix changed and the scores did not",
                            "value": prevalence_adjusted_threshold(baseline_prevalence, est, threshold),
                            "note": "The opposite assumption to the row above. An image-driven shift misleads this."})
    if flagged:
        options.append({"action": f"Send the {len(flagged)} flagged slide(s) for review", "assumes": "nothing",
                        "value": None, "note": "The model is unusually unsure on these."})
    return Check(verdict, len(p0), len(p1), threshold, alpha, s3_flagged, rate0, rate1, p_outputs, est0, est1, drop,
                 p_drop, flagged_estimates, flagged, flag_rate, alpha, options, list(chosen),
                 default_label(alpha) if monitors is None else None, level_s3, level_s4, slide_note)


def _monitor_line(c: Check) -> str:
    if c.default:
        return f"Monitor: {c.default}."
    return f"Monitors: {', '.join(c.monitors)}, chosen by the laboratory."


def _levels(c: Check) -> str:
    parts = []
    if "S3" in c.monitors:
        parts.append(f"S3 alarms when either of its two tests reaches p < {c.level_s3:.4f}")
    if "S4" in c.monitors:
        parts.append(f"an S4 estimate alarms when its fall reaches p < {c.level_s4:.4f} and a preset amount")
    return "; ".join(parts) + f". Together they hold the overall false-alarm rate at {c.alpha:.0%}."


_NAMES = {"accuracy_ac": "Accuracy (average confidence)", "accuracy_atc": "Accuracy (thresholded confidence)",
          "sensitivity_soft": "Sensitivity (estimated)", "specificity_soft": "Specificity (estimated)"}


def render_text(c: Check) -> str:
    head = "ALERT: this batch differs from the baseline." if c.verdict == "alert" else "No signal."
    lines = [head, f"Baseline {c.n_baseline} slides, batch {c.n_batch} slides, cut-off {c.threshold:.3f}, "
                   f"false-alarm rate {c.alpha:.0%}.",
             _monitor_line(c), _levels(c),
             f"Called positive: {c.positive_rate_baseline:.1%} of baseline, {c.positive_rate_batch:.1%} of batch."]
    described = "" if "S4" in c.monitors else "  (described, not monitored)"
    for k in ESTIMATORS:
        mark = "  <- alert" if k in c.flagged_estimates else described
        lines.append(f"{_NAMES[k]}: {c.estimated_baseline[k]:.3f} -> {c.estimated_batch[k]:.3f}{mark}")
    lines.append(c.slide_flags_note or f"Flagged slides: {len(c.flagged_slides)} ({c.flag_rate:.1%}; about "
                 f"{c.expected_flag_rate:.0%} expected with no change)")
    for o in c.options:
        v = f" [{o['value']:.3f}]" if o["value"] is not None else ""
        lines.append(f"- {o['action']}{v}. {o['note']}")
    lines.append("A clean result does not mean the model is right: confident errors are invisible to this check.")
    return "\n".join(lines)


def render_html(c: Check) -> str:
    e = html.escape
    alert = c.verdict == "alert"
    title = "This batch differs from the baseline" if alert else "No signal from this batch"
    sub = ("Worth a labelled check before relying on these results." if alert else
           "No evidence that the model's outputs have moved. This does not show the model is right.")
    rows = "".join(
        f"<tr{' class=hit' if k in c.flagged_estimates else ''}><td>{e(_NAMES[k])}</td>"
        f"<td>{c.estimated_baseline[k]:.3f}</td><td>{c.estimated_batch[k]:.3f}</td><td>{c.estimated_drop[k]:+.3f}</td>"
        f"<td>{'not tested' if np.isnan(c.p_drop[k]) else format(c.p_drop[k], '.4f')}</td></tr>" for k in ESTIMATORS)
    slides = "".join(f"<tr><td>{e(s)}</td><td>{p:.3f}</td></tr>" for s, p in c.flagged_slides[:50])
    more = f"<p class=sub>and {len(c.flagged_slides) - 50} more</p>" if len(c.flagged_slides) > 50 else ""
    slide_table = f"<table><tr><th>Slide</th><th>p</th></tr>{slides}</table>{more}" if slides else ""
    colour = "--alert" if alert else "--ok"
    moved = ("yes" if c.outputs_moved else "no") + f" (p = {c.p_outputs:.4f})" if "S3" in c.monitors else \
        "not tested (S3 not chosen)"
    opts = ""
    for o in c.options:
        value = "" if o["value"] is None else " <b>({:.3f})</b>".format(o["value"])
        opts += "<tr><td>{}{}</td><td>{}</td><td>{}</td></tr>".format(e(o["action"]), value, e(o["assumes"]), e(o["note"]))
    option_table = ("<table><tr><th>Option</th><th>Assumes</th><th>Note</th></tr>" + opts + "</table>") if opts else \
        "<p>Nothing to do from this check.</p>"
    describe = c.slide_flags_note or (f"{len(c.flagged_slides)} of {c.n_batch} slides flagged as unusually uncertain "
                                      f"({c.flag_rate:.1%}; about {c.expected_flag_rate:.0%} expected with no change).")
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>wsidrift batch check</title><style>
:root{{--bg:#fff;--ink:#1c1f24;--mute:#5d6470;--line:#d9dde3;--alert:#a4400f;--ok:#2d6a4f;--tint:#fbf1ea}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16181c;--ink:#e7e9ec;--mute:#9aa1ab;--line:#30343b;--alert:#ef9a6b;--ok:#7fc8a3;--tint:#2a211c}}}}
body{{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:760px;padding:24px 16px}}
h1{{font-size:22px;margin:0;color:var({colour})}}h2{{font-size:15px;margin:26px 0 6px}}
.sub{{color:var(--mute);margin:4px 0}}table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{border-bottom:1px solid var(--line);padding:6px 8px 6px 0;text-align:left;vertical-align:top}}
th{{color:var(--mute);font-weight:500}}tr.hit td{{background:var(--tint)}}.foot{{color:var(--mute);font-size:13px;margin-top:28px}}
</style></head><body>
<h1>{e(title)}</h1><p class=sub>{e(sub)}</p>
<p class=sub>Baseline {c.n_baseline} slides. Batch {c.n_batch} slides. Cut-off {c.threshold:.3f}. Overall false-alarm rate {c.alpha:.0%}.</p>
<p class=sub>{e(_monitor_line(c))}</p>
<h2>Detect</h2>
<p>Called positive: {c.positive_rate_baseline:.1%} of the baseline, {c.positive_rate_batch:.1%} of this batch. Outputs moved: {moved}.</p>
<table><tr><th>Estimated without labels</th><th>Baseline</th><th>Batch</th><th>Drop</th><th>p</th></tr>{rows}</table>
<p class=sub>{e(_levels(c))} Shaded rows are estimates that alarmed.{"" if "S4" in c.monitors else " S4 was not chosen, so these estimates describe the batch and cannot alarm."}</p>
<h2>Describe</h2>
<p>{e(describe)}</p>
{slide_table}
<h2>Prescribe</h2>
{option_table}
<p class=foot>Label-free. Built only on the model's own outputs, so it cannot see a model that has become confidently wrong. It supports, and does not replace, the laboratory's verification of accuracy. Not validated for clinical decisions.</p>
</body></html>
"""
