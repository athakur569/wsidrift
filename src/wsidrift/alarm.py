"""Laboratory-set alarm lines and local qualification: EXPERIMENTAL (wsidrift 0.3.0).

The alarm line is experimental. Its planned TCGA test (endometrial MSI) was not evaluable because the task did not reach
the pre-set learnability bar, so it remains untested on an independent task.

On synthetic damage applied to real TCGA slides (the TCGA ER study, Virchow arm), the appearance monitor (Tier 1, S1:
MMD² against a reference) at its permutation test's nominal line detected 98% of harmful batches but alarmed on 84% of
harmless ones; a line set from labelled slides detected 81% and alarmed on 18% (an unpublished design check, file
SHA-256 d4fc2cdba11a299139810eac5d53a812349a50e8f80f7871da1ebc69dee7e785).
These tools let a laboratory set the line itself, from its own labelled verification slides and a damage ladder
(``wsidrift.ladder``), measure how the monitor then does, and refuse to run below a floor.

* **Graded core** (the functions the planned TCGA test was to grade): ``cap_line`` (the line rule),
  ``fit_combination`` and ``combination_score`` (the combined monitor: a fixed logistic combination of monitors). Since they were
  pinned, one change: ``cap_line`` compares a false-alarm rate with the cap exactly, so a line at exactly the cap
  qualifies.
* ``calibrate_alarm_line`` (the laboratory-set line): S1's line for the laboratory's model, encoder and reference.
* ``qualify``: the line, detection and false alarms (overall and by kind of damage, with intervals), and a
  verdict: qualified, or refused below a floor or for lack of data.
* ``Lock``: every line records the versions it was made with, and ``AlarmLine.flagged`` refuses to compare
  across them. ``reanchor`` re-runs qualification on a new reference (the re-anchoring policy, untested: TCGA has no
  timeline).

Harm is measured against the same slides undamaged (paired), at the model's own decision: a dose is harmful if
sensitivity or specificity falls by at least 0.10 or balanced accuracy by 0.05, harmless if they fall by at most 0.05,
0.05 and 0.02 (the study's rule); each dose is classed once on the whole verification set and its batches inherit the
class. "At least" and "at most" include equality exactly: a drop, a rate or an interval's end that equals its bound is
compared as equal to it, not as the nearest floating-point number. Labels are read only here; a line is then used
label-free.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import __version__
from ._exact import EXACT_TOL, _above, _at_least, _at_most  # noqa: F401  (EXACT_TOL re-exported)
from .guards import binary
from .monitor.divergence import Tier1Monitor, Tier1Result, _mmd2_unbiased, _rbf_kernel

HARMFUL = (0.10, 0.10, 0.05)            # sensitivity, specificity, balanced-accuracy drops that make harm
HARMLESS = (0.05, 0.05, 0.02)           # the drops at or under which a dose is harmless
CAP = 0.10                              # the line rule's cap: at most 10% false alarms, families weighted equally
MIN_PATIENTS_PER_CLASS = 10             # the data rule: patients with a positive slide, and with negative slides only
MIN_SLIDES_PER_BATCH = 3                # the data rule: at least this many times the batch size in slides
MAX_UNRESOLVED = 0.20                   # qualification refuses when more of its bootstrap draws than this resolve no rate
INPUTS = ("S1", "S3", "S4_sensitivity_soft", "S4_specificity_soft", "S9_shadow")    # the combined monitor's inputs
LIMITATIONS = (
    "Rates are on synthetic damage only. Differences between hospitals (preparation, staining, case mix) cannot be "
    "calibrated by any damage ladder: on the TCGA ER study's sealed batches (Virchow arm, every kind of damage in the "
    "ladder), a line meeting the 10% cap on average alarmed on 37% of harmless real-site batches (in an unpublished "
    "design check, file SHA-256 d4fc2cdba11a299139810eac5d53a812349a50e8f80f7871da1ebc69dee7e785). This is a known limitation of the method, not "
    "a property of this laboratory. The average cap can also hide a kind of damage well above it; see the per-kind "
    "rates.")


class LockMismatch(RuntimeError):
    """A line or qualification used with a monitor, reference, encoder or wsidrift version other than its own."""


# ---------------------------------------------------------------------------------------------------------------------
# Graded core (pinned for the planned TCGA test; cap_line's cap comparison since made exact)
# ---------------------------------------------------------------------------------------------------------------------

def cap_line(score: np.ndarray, harmful: np.ndarray, family: np.ndarray, max_false_alarm: float = CAP) -> float:
    """The line rule: the lowest line whose alarm rate on harmless batches, each family weighted equally, is at most
    ``max_false_alarm`` (alarm when score > line). It gives the most detection under the cap. ``inf`` if no line
    meets it. ``harmful`` is True for harmful batches and False for harmless ones (ambiguous batches left out)."""
    score, harmful, family = np.asarray(score, float), np.asarray(harmful, bool), np.asarray(family)
    if not (len(score) == len(harmful) == len(family)):
        raise ValueError("score, harmful and family need one entry per batch")
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    harmless = [score[~harmful & (family == f)] for f in np.unique(family[~harmful])]
    if not harmless:
        raise ValueError("no harmless batch: the cap cannot be applied")
    for t in np.unique(np.concatenate([score, [np.inf]])):          # ascending: the first that meets the cap
        if _at_most(np.mean([(s > t).mean() for s in harmless]), max_false_alarm):
            return float(t)
    return float(np.inf)


@dataclass(frozen=True)
class Combination:
    """The combined monitor: the standardisation and logistic coefficients, in ``inputs`` order."""
    inputs: tuple
    mean: tuple
    scale: tuple
    coef: tuple
    intercept: float


def _design(stats: Mapping[str, np.ndarray], inputs: tuple) -> np.ndarray:
    missing = [k for k in inputs if k not in stats]
    if missing:
        raise ValueError(f"missing statistics: {missing}")
    cols = [np.log(np.maximum(np.asarray(stats[k], float), 1e-4)) if k == "S1" else np.asarray(stats[k], float)
            for k in inputs]
    x = np.column_stack(cols)
    if not np.isfinite(x).all():
        raise ValueError("statistics must be finite")
    return x


def fit_combination(stats: Mapping[str, np.ndarray], harmful: np.ndarray, family: np.ndarray | None = None,
                    exclude_family: str | None = None, inputs: tuple = INPUTS) -> Combination:
    """The combined monitor, fixed in advance: standardised log S1 and the other monitors' statistics, an L2-penalised logistic
    regression of harmful against harmless batches (C = 1, balanced class weights). Batches of ``exclude_family`` are
    left out of the fit (leave one family out)."""
    x, y = _design(stats, inputs), np.asarray(harmful, bool)
    keep = np.ones(len(y), bool) if exclude_family is None else np.asarray(family) != exclude_family
    x, y = x[keep], y[keep]
    if y.all() or not y.any():
        raise ValueError("the fit needs harmful and harmless batches")
    mean, scale = x.mean(0), x.std(0) + 1e-12
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit((x - mean) / scale, y)
    return Combination(tuple(inputs), tuple(mean.tolist()), tuple(scale.tolist()), tuple(m.coef_[0].tolist()),
                       float(m.intercept_[0]))


def combination_score(model: Combination, stats: Mapping[str, np.ndarray]) -> np.ndarray:
    """The combined monitor's score (the logistic regression's decision value) for each batch."""
    x = (_design(stats, model.inputs) - np.asarray(model.mean)) / np.asarray(model.scale)
    return x @ np.asarray(model.coef) + model.intercept


# ---------------------------------------------------------------------------------------------------------------------
# Harm, batches and the version lock
# ---------------------------------------------------------------------------------------------------------------------

def dose_class(labels: np.ndarray, calls_ref: np.ndarray, calls_dose: np.ndarray, harmful: tuple = HARMFUL,
               harmless: tuple = HARMLESS) -> str:
    """'harmful', 'harmless' or 'ambiguous': the drops in sensitivity, specificity and balanced accuracy from the
    undamaged calls to the damaged ones, on the same slides. Labels and calls must be 0 or 1 (ValueError otherwise).
    A drop that cannot be computed (no slide of that class; balanced accuracy then too) neither makes harm nor blocks
    harmlessness."""
    y, a, b = (binary(v, name).astype(int) for v, name in ((labels, "labels"), (calls_ref, "undamaged calls"),
                                                           (calls_dose, "damaged calls")))
    if not len(y) == len(a) == len(b):
        raise ValueError(f"one label and one call of each kind per slide ({len(y)}, {len(a)} and {len(b)} given)")

    def rates(c):
        sens = (c[y == 1] == 1).mean() if (y == 1).any() else np.nan
        spec = (c[y == 0] == 0).mean() if (y == 0).any() else np.nan
        return sens, spec, (sens + spec) / 2
    drop = [r0 - r1 for r0, r1 in zip(rates(a), rates(b))]
    if any(not np.isnan(d) and _at_least(d, t) for d, t in zip(drop, harmful)):
        return "harmful"
    if all(np.isnan(d) or _at_most(d, t) for d, t in zip(drop, harmless)):
        return "harmless"
    return "ambiguous"


def batch_mmd2(monitor: Tier1Monitor, features: np.ndarray) -> float:
    """S1's statistic for one batch: the monitor's own unbiased MMD² against its reference, at its fitted bandwidth,
    without the permutation test."""
    if monitor._reference is None:
        raise RuntimeError("fit the monitor first")
    x, y = monitor._reference, np.asarray(features, float)
    k = _rbf_kernel(np.vstack([x, y]), np.vstack([x, y]), monitor._sigma)
    return _mmd2_unbiased(k, np.arange(len(x)), np.arange(len(x), len(x) + len(y)))


@dataclass(frozen=True)
class Lock:
    """What a line or qualification was made with. Comparisons across any of these are refused."""
    wsidrift_version: str
    encoder_id: str
    encoder_weights_sha256: str
    monitor_config_sha256: str
    reference_fingerprint: str
    created: str

    def matches(self, other: "Lock") -> list:
        return [k for k in ("wsidrift_version", "encoder_id", "encoder_weights_sha256", "monitor_config_sha256",
                            "reference_fingerprint") if getattr(self, k) != getattr(other, k)]


def lock_of(monitor: Tier1Monitor, encoder_id: str, encoder_weights_sha256: str, created: str | None = None) -> Lock:
    if monitor._reference is None:
        raise RuntimeError("fit the monitor first")
    config = {"class": type(monitor).__name__, "alpha": monitor.alpha, "n_permutations": monitor.n_permutations,
              "seed": monitor.seed, "mmd_threshold": monitor.mmd_threshold, "wass_threshold": monitor.wass_threshold,
              "sigma": monitor._sigma}
    ref = hashlib.sha256(np.ascontiguousarray(monitor._reference, dtype=np.float64).tobytes())
    ref.update(str(monitor._reference.shape).encode())
    if monitor._ref_groups is not None:
        ref.update("\x1f".join(map(str, monitor._ref_groups)).encode())
    return Lock(__version__, str(encoder_id), str(encoder_weights_sha256),
                hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(), ref.hexdigest(),
                created or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))


@dataclass(frozen=True)
class AlarmLine:
    """S1's alarm line, set by a laboratory."""
    mmd2: float
    batch_size: int
    max_false_alarm: float
    detection: float                    # on the calibration batches, families weighted equally
    false_alarm: float
    per_family_lines: Mapping[str, float] = field(default_factory=dict)    # each family's own line under the cap
    lock: Lock | None = None
    experimental: bool = True
    batch_slides: tuple = ()            # (fewest, most) slides in the batches that set the line

    def flagged(self, result: Tier1Result, monitor: Tier1Monitor, encoder_id: str, encoder_weights_sha256: str) -> bool:
        """Alarm when the batch's MMD² is above the line. Raises LockMismatch if the monitor, its reference, the encoder
        or wsidrift's version differ from the ones the line was set with: requalify after any pipeline change. Raises
        ValueError for a batch whose size lies outside the sizes the line was set on: MMD²'s spread shrinks as a batch
        grows, so a line set on batches of 50 slides false-alarms far more often on batches of 10."""
        diff = self.lock.matches(lock_of(monitor, encoder_id, encoder_weights_sha256))
        if diff:
            raise LockMismatch(f"this line was set with another {', '.join(diff)}; requalify")
        if len(self.batch_slides) != 2:
            raise ValueError("this line records no batch sizes (it was made by an earlier version); requalify")
        lo, hi = self.batch_slides
        n = result.n_slides
        if n is None or not lo <= n <= hi:
            raise ValueError(f"this line was set on batches of {lo} to {hi} slides; this batch has {n}. Score batches "
                             "of that size, or set a line for this size.")
        return bool(result.mmd_squared > self.mmd2)

    def save(self, path: str | Path) -> None:
        """Writes to ``path`` exactly (no suffix is added), so ``load(path)`` reads it back."""
        meta = {k: v for k, v in asdict(self).items() if k != "lock"} | {"lock": asdict(self.lock)}
        with open(path, "wb") as f:
            np.savez(f, mmd2=np.float64(self.mmd2), meta=np.array(json.dumps(meta)))

    @classmethod
    def load(cls, path: str | Path) -> "AlarmLine":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        meta["batch_slides"] = tuple(meta.get("batch_slides", ()))
        return cls(**{k: v for k, v in meta.items() if k != "lock"}, lock=Lock(**meta["lock"]))


def _family(dose_name: str) -> str:
    return dose_name.rsplit("_", 1)[0]


def _data_shortfall(groups, labels, batch_size: int, min_patients_per_class: int) -> str | None:
    """Why the verification set is too small for batches of ``batch_size``, or None. Under MIN_SLIDES_PER_BATCH x
    batch_size slides, the batches share many of their slides, so batch-to-batch variation and the intervals shrink
    towards a point (at batch_size or fewer slides every batch is the whole set and every interval has zero width), and
    a line set on them false-alarms more often on new batches than its cap. Fewer than ``min_patients_per_class``
    patients in either of the bootstrap's classes (a patient is positive if any of its slides is, negative if all are)
    leave it too few units to resample."""
    groups, labels = np.asarray(groups).astype(str), np.asarray(labels)
    short = []
    if len(labels) < MIN_SLIDES_PER_BATCH * batch_size:
        short.append(f"{len(labels)} slides, fewer than {MIN_SLIDES_PER_BATCH} times the batch size "
                     f"({MIN_SLIDES_PER_BATCH * batch_size})")
    positive = set(groups[labels == 1])                  # counted as the bootstrap counts them
    n_pos, n_neg = len(positive), len(set(groups) - positive)
    for n, name in ((n_pos, "with a positive slide"), (n_neg, "with negative slides only")):
        if n < min_patients_per_class:
            short.append(f"{n} patients {name}, fewer than {min_patients_per_class}")
    return "; ".join(short) or None


def _batches(monitor, ladder, groups, labels, calls, families, batch_size, resamples, harmful, harmless, seed):
    """Each dose's class on the whole set (paired), then ``resamples`` batches of about ``batch_size`` slides per dose,
    drawn by patient, with S1's statistic. Returns per batch: dose, family, class, MMD², slides; and the dose
    classes."""
    groups, labels = np.asarray(groups), binary(labels, "labels").astype(int)
    if "none" not in ladder or "none" not in calls:
        raise ValueError("ladder and calls need the undamaged slides under 'none'")
    if len(groups) != len(labels):
        raise ValueError(f"one patient id per label ({len(groups)} ids, {len(labels)} labels)")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must be 0/1 with both classes present")
    for k, v in ladder.items():
        if len(v) != len(labels) or len(calls[k]) != len(labels):
            raise ValueError(f"dose {k!r}: one feature row and one call per verification slide")
    classes = {d: dose_class(labels, calls["none"], calls[d], harmful, harmless) for d in ladder if d != "none"}
    rng = np.random.default_rng(seed)
    patients = np.unique(groups)
    rows = []
    for d, cls in classes.items():
        for _ in range(resamples):
            idx = []
            for p in rng.permutation(patients):
                idx.extend(np.flatnonzero(groups == p))
                if len(idx) >= batch_size:
                    break
            rows.append((d, (families or {}).get(d, _family(d)), cls, batch_mmd2(monitor, ladder[d][np.sort(idx)]),
                         len(idx)))
    return rows, classes


def _guards(monitor, groups, attested):
    if attested is not True:
        raise ValueError("verification_never_used_to_train_model must be True: on slides a model was trained on, "
                         "every dose looks more harmful than on new patients (every dose's balanced-accuracy drop was "
                         "larger in an unpublished design check, file SHA-256 2a3c12172ce3faaf419164c87128eeb7418c090185666ec6bd1db31fa0b00ea6)")
    if monitor._ref_groups is None:
        raise ValueError("fit the monitor with group ids, so that the verification set can be checked against its "
                         "reference")
    shared = set(map(str, np.asarray(groups))) & set(map(str, monitor._ref_groups))
    if shared:
        raise ValueError(f"{len(shared)} verification patients are in the monitor's reference; use disjoint sets")


def calibrate_alarm_line(monitor: Tier1Monitor, ladder: Mapping[str, np.ndarray], groups: np.ndarray,
                         labels: np.ndarray, calls: Mapping[str, np.ndarray], *,
                         verification_never_used_to_train_model: bool, encoder_id: str, encoder_weights_sha256: str,
                         families: Mapping[str, str] | None = None, batch_size: int = 50, resamples: int = 20,
                         harmful: tuple = HARMFUL, harmless: tuple = HARMLESS, max_false_alarm: float = CAP,
                         min_patients_per_class: int = MIN_PATIENTS_PER_CLASS, seed: int = 0) -> AlarmLine:
    """EXPERIMENTAL: the laboratory-set line. ``ladder``: dose name → the verification slides' features under it (rows aligned with
    ``groups``, ``labels`` and each ``calls[dose]``, the model's 0/1 call per slide); must include 'none'. Each dose
    is classed once on the whole set and its batches inherit the class; ambiguous doses are left out; the line is
    ``cap_line`` over the harmful and harmless batches. Refuses (ValueError) a verification set too small for its
    batches (``_data_shortfall``). The line records the sizes of the batches that set it and refuses other sizes."""
    _guards(monitor, groups, verification_never_used_to_train_model)
    short = _data_shortfall(groups, labels, batch_size, min_patients_per_class)
    if short:
        raise ValueError(f"not enough data for batches of {batch_size}: {short}")
    rows, _ = _batches(monitor, ladder, groups, labels, calls, families, batch_size, resamples, harmful, harmless,
                       seed)
    rows = [r for r in rows if r[2] != "ambiguous"]
    if not any(r[2] == "harmful" for r in rows) or not any(r[2] == "harmless" for r in rows):
        raise ValueError("the ladder needs at least one harmful and one harmless dose on this verification set")
    fam = np.array([r[1] for r in rows])
    hf = np.array([r[2] == "harmful" for r in rows])
    s = np.array([r[3] for r in rows])
    line = cap_line(s, hf, fam, max_false_alarm)
    det = np.mean([(s[hf & (fam == f)] > line).mean() for f in np.unique(fam[hf])])
    fa = np.mean([(s[~hf & (fam == f)] > line).mean() for f in np.unique(fam[~hf])])
    own = {str(f): cap_line(s[fam == f], hf[fam == f], fam[fam == f], max_false_alarm)
           for f in np.unique(fam) if (~hf & (fam == f)).any()}
    sizes = [r[4] for r in rows]
    return AlarmLine(line, batch_size, max_false_alarm, float(det), float(fa), own,
                     lock_of(monitor, encoder_id, encoder_weights_sha256), batch_slides=(min(sizes), max(sizes)))


# ---------------------------------------------------------------------------------------------------------------------
# Qualification
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Qualification:
    line: AlarmLine | None
    detection: tuple                    # (point, lower, upper), out of family: point and 5th and 95th percentiles
    false_alarm: tuple                  # out of family, the honest figure: each family flagged by a line set without it
    separation: tuple
    positive_likelihood_ratio: tuple
    per_family_detection: Mapping[str, tuple]
    per_family_false_alarm: Mapping[str, tuple]
    dose_classes: Mapping[str, str]
    verdict: str
    floor: dict
    detection_in_sample: float = np.nan     # the line's own rates on the batches that set it: optimistic, shown beside
    false_alarm_in_sample: float = np.nan
    bootstrap: Mapping = field(default_factory=dict)
    limitations: str = LIMITATIONS
    experimental: bool = True


def _lr_plus(det, fa, n_hf, n_hl):
    """LR+ with a 0.5 continuity correction on the batch counts, finite when no harmless batch alarms."""
    return ((det * n_hf + 0.5) / (n_hf + 1)) / ((fa * n_hl + 0.5) / (n_hl + 1))


def _kernel_parts(monitor: Tier1Monitor, ladder: Mapping[str, np.ndarray]):
    """The reference's own MMD² term, and per dose the verification slides' kernel among themselves and their mean
    kernel against the reference, so that a batch's MMD² (``batch_mmd2``) is a sum over its rows."""
    x, sigma = monitor._reference, monitor._sigma
    kxx = _rbf_kernel(x, x, sigma)
    cxx = (kxx.sum() - np.trace(kxx)) / (len(x) * (len(x) - 1))
    parts = {}
    for d, f in ladder.items():
        y = np.asarray(f, float)
        parts[d] = (_rbf_kernel(y, y, sigma), _rbf_kernel(x, y, sigma).mean(0))
    return cxx, parts


def _mmd2_rows(cxx: float, part, idx: np.ndarray) -> float:
    """``batch_mmd2`` of the slides at rows ``idx`` (a row may repeat: a patient drawn twice counts twice)."""
    kyy, kxy = part
    sub = kyy[np.ix_(idx, idx)]
    m = len(idx)
    return float(cxx + (sub.sum() - np.trace(sub)) / (m * (m - 1)) - 2 * kxy[idx].mean())


def _lofo_flags(s, hf, fam, max_false_alarm):
    """Each family's batches flagged by the line set on the other families' batches."""
    flag = np.zeros(len(s), bool)
    for f in np.unique(fam):
        other = fam != f
        line_f = cap_line(s[other], hf[other], fam[other], max_false_alarm) if (~hf & other).any() else np.inf
        flag[fam == f] = s[fam == f] > line_f
    return flag


def _rates(idx, flag, hf, fam):
    """Detection and false alarms over the batches at ``idx``, families weighted equally, and the batch counts."""
    h, l = idx[hf[idx]], idx[~hf[idx]]
    det = np.mean([flag[h][fam[h] == f].mean() for f in np.unique(fam[h])]) if len(h) else np.nan
    fa = np.mean([flag[l][fam[l] == f].mean() for f in np.unique(fam[l])]) if len(l) else np.nan
    return det, fa, len(h), len(l)


def _family_dose_draw(rng, dose, fam):
    """Families with replacement, then doses within family with replacement; every batch of a drawn dose."""
    every = np.arange(len(dose))
    names = np.unique(fam)
    idx = []
    for f in rng.choice(names, len(names)):
        doses = np.unique(dose[fam == f])
        for d in rng.choice(doses, len(doses)):
            idx.append(every[dose == d])
    return np.concatenate(idx)


def _passes_floor(separation_lower: float, lr_lower: float, min_separation_lower: float, min_lr_lower: float) -> bool:
    """The floor: separation's lower bound above its minimum (a lower bound equal to it is refused) and LR+'s lower
    bound at least its minimum (equal passes), both compared exactly. NaN never passes."""
    return bool(_above(separation_lower, min_separation_lower) and _at_least(lr_lower, min_lr_lower))


def qualify(monitor: Tier1Monitor, ladder: Mapping[str, np.ndarray], groups: np.ndarray, labels: np.ndarray,
            calls: Mapping[str, np.ndarray], *, verification_never_used_to_train_model: bool, encoder_id: str,
            encoder_weights_sha256: str, families: Mapping[str, str] | None = None, batch_size: int = 50,
            resamples: int = 20, harmful: tuple = HARMFUL, harmless: tuple = HARMLESS,
            max_false_alarm: float = CAP, min_separation_lower: float = 0.0, min_lr_lower: float = 2.0,
            min_harmful_doses: int = 3, min_harmless_doses: int = 4,
            min_patients_per_class: int = MIN_PATIENTS_PER_CLASS, max_unresolved: float = MAX_UNRESOLVED,
            draws: int = 2000, seed: int = 0) -> Qualification:
    """EXPERIMENTAL. Sets the line on the laboratory's ladder and measures the monitor there.

    * **Enough data:** "refused: not enough data" unless the verification set holds at least three times
      ``batch_size`` slides (``MIN_SLIDES_PER_BATCH``) and at least ``min_patients_per_class`` patients with a positive
      slide and as many whose slides are all negative, counted as the bootstrap counts them (``_data_shortfall``: with
      fewer slides the batches share many of their slides, so the intervals shrink towards a point instead of
      widening; at ``batch_size`` slides or fewer every batch is the whole set and every interval has zero width).
      **Near the minimum, the false-alarm rate on new batches can run a few points above the cap:** in a simulation
      with no damage (``experiments/alarm_line_fresh_false_alarms.py``), a line at the 10% cap false-alarmed on 14.9%
      of fresh batches when set from three times the batch size, 14.4% from four times and 11.9% from eight times
      (19.6% from twice). And unless the laboratory's own model
      resolves harm on it: at least ``min_harmful_doses`` doses harmful and ``min_harmless_doses`` harmless, each
      classed on the whole set. These are floors, not a size that is enough.
    * **Rates:** each family's batches are flagged by the line set without that family (leave one family out), so
      the cap is not graded on the batches that set it; detection and false alarms are averaged over families, and
      also given per family. These out-of-family rates are the honest figures. The line's in-sample rates, on the
      batches that set it, are given beside them (``detection_in_sample``, ``false_alarm_in_sample``) and are
      optimistic: the in-sample false-alarm rate meets the cap by construction.
    * **Intervals** (patient-clustered): a laboratory's real uncertainty is which patients it happened to
      verify, and batches built from the same patients are not independent. Each of ``draws`` draws resamples the
      verification patients with replacement within class (a patient is positive if any of its slides is),
      re-classes every dose on the drawn patients, draws its batches afresh from them, re-sets the leave-one-family-out
      lines, then resamples families, and doses within family. Lower and upper are the 5th and 95th percentiles, the
      lower a one-sided 95% bound. A draw whose patients resolve no harmful or no harmless dose, or whose resampled
      families hold no harmful or no harmless batch (its rates do not exist), is left out and counted in
      ``bootstrap["unresolved"]``; qualification is refused when more than ``max_unresolved`` of the draws are
      unresolved, since the intervals would then describe only the draws that happened to resolve. Ladders whose
      families each hold one kind of dose are the usual cause: with two such families, half the draws hold one kind
      only; with four (two of each), one in eight; with six (three of each), one in thirty-two.
    * **Floor:** refused if separation's lower bound is at or below ``min_separation_lower`` or LR+'s is below
      ``min_lr_lower``. LR+ uses a 0.5 continuity correction on the batch counts. A laboratory may raise the floor or
      lower the cap, never the reverse (ValueError).
    """
    if min_separation_lower < 0.0 or min_lr_lower < 2.0 or max_false_alarm > CAP or min_harmful_doses < 3 \
            or min_harmless_doses < 4 or min_patients_per_class < MIN_PATIENTS_PER_CLASS \
            or max_unresolved > MAX_UNRESOLVED:
        raise ValueError("the floor may be raised and the cap lowered, never the reverse")
    _guards(monitor, groups, verification_never_used_to_train_model)
    floor = {"min_separation_lower": min_separation_lower, "min_lr_lower": min_lr_lower,
             "max_false_alarm": max_false_alarm, "min_harmful_doses": min_harmful_doses,
             "min_harmless_doses": min_harmless_doses, "min_patients_per_class": min_patients_per_class,
             "min_slides": MIN_SLIDES_PER_BATCH * batch_size, "max_unresolved": max_unresolved}
    empty = (np.nan, np.nan, np.nan)
    short = _data_shortfall(groups, labels, batch_size, min_patients_per_class)
    if short:
        return Qualification(None, empty, empty, empty, empty, {}, {}, {},
                             f"refused: not enough data ({short})", floor)
    rows, classes = _batches(monitor, ladder, groups, labels, calls, families, batch_size, resamples, harmful,
                             harmless, seed)
    n_hf = sum(c == "harmful" for c in classes.values())
    n_hl = sum(c == "harmless" for c in classes.values())
    if n_hf < min_harmful_doses or n_hl < min_harmless_doses:
        return Qualification(None, empty, empty, empty, empty, {}, {}, classes,
                             f"refused: not enough data ({n_hf} harmful and {n_hl} harmless doses on this "
                             f"verification set; at least {min_harmful_doses} and {min_harmless_doses} needed)", floor)
    line = calibrate_alarm_line(monitor, ladder, groups, labels, calls, verification_never_used_to_train_model=True,
                                encoder_id=encoder_id, encoder_weights_sha256=encoder_weights_sha256,
                                families=families, batch_size=batch_size, resamples=resamples, harmful=harmful,
                                harmless=harmless, max_false_alarm=max_false_alarm,
                                min_patients_per_class=min_patients_per_class, seed=seed)
    rows = [r for r in rows if r[2] != "ambiguous"]
    dose = np.array([r[0] for r in rows])
    fam = np.array([r[1] for r in rows])
    hf = np.array([r[2] == "harmful" for r in rows])
    s = np.array([r[3] for r in rows])
    flag = _lofo_flags(s, hf, fam, max_false_alarm)
    det, fa, nh, nl = _rates(np.arange(len(rows)), flag, hf, fam)
    point = {"det": det, "fa": fa, "sep": det - fa, "lr": _lr_plus(det, fa, nh, nl)}
    by_fam = {f: np.flatnonzero(fam == f) for f in np.unique(fam)}

    # Patient-clustered bootstrap: the ladder's kernels once, then per draw patients → doses' classes and batches →
    # lines → families → doses.
    groups, labels = np.asarray(groups), np.asarray(labels).astype(int)
    cxx, parts = _kernel_parts(monitor, ladder)
    patients = np.unique(groups)
    rows_of = {p: np.flatnonzero(groups == p) for p in patients}
    positive = np.array([labels[rows_of[p]].max() == 1 for p in patients])
    strata = [patients[positive], patients[~positive]]
    fam_of = {d: (families or {}).get(d, _family(d)) for d in ladder if d != "none"}
    rng = np.random.default_rng(seed + 1)
    boot = {k: [] for k in ("det", "fa", "sep", "lr")}
    fam_boot = {f: {"det": [], "fa": []} for f in by_fam}
    unresolved = 0
    for _ in range(draws):
        drawn = [rows_of[p] for st in strata if len(st) for p in rng.choice(st, len(st))]
        r = np.concatenate(drawn)
        b_rows = []
        for d, f in fam_of.items():
            cls = dose_class(labels[r], calls["none"][r], calls[d][r], harmful, harmless)
            if cls == "ambiguous":
                continue
            for _ in range(resamples):
                idx = []
                for k in rng.permutation(len(drawn)):
                    idx.extend(drawn[k])
                    if len(idx) >= batch_size:
                        break
                b_rows.append((d, f, cls == "harmful", _mmd2_rows(cxx, parts[d], np.sort(idx))))
        b_hf = np.array([x[2] for x in b_rows], bool)
        if not b_hf.any() or b_hf.all():
            unresolved += 1
            continue
        b_dose = np.array([x[0] for x in b_rows])
        b_fam = np.array([x[1] for x in b_rows])
        b_flag = _lofo_flags(np.array([x[3] for x in b_rows]), b_hf, b_fam, max_false_alarm)
        idx = _family_dose_draw(rng, b_dose, b_fam)
        d_, f_, a, b = _rates(idx, b_flag, b_hf, b_fam)
        if np.isnan(d_) or np.isnan(f_):                  # the drawn families hold one kind of batch only
            unresolved += 1
            continue
        for k, v in (("det", d_), ("fa", f_), ("sep", d_ - f_), ("lr", _lr_plus(d_, f_, a, b))):
            boot[k].append(v)
        for f in by_fam:
            j = idx[b_fam[idx] == f]
            if len(j):
                fam_boot[f]["det"].append(b_flag[j[b_hf[j]]].mean() if b_hf[j].any() else np.nan)
                fam_boot[f]["fa"].append(b_flag[j[~b_hf[j]]].mean() if (~b_hf[j]).any() else np.nan)

    def ci(pt, v):
        v = np.asarray(v, float)
        if not np.isfinite(v).any():
            return (float(pt), np.nan, np.nan)
        return (float(pt), float(np.nanpercentile(v, 5)), float(np.nanpercentile(v, 95)))
    out = {k: ci(point[k], boot[k]) for k in boot}

    def fam_ci(f, k):
        j = by_fam[f][hf[by_fam[f]] == (k == "det")]
        return ci(flag[j].mean(), fam_boot[f][k]) if len(j) else empty
    per_det = {str(f): fam_ci(f, "det") for f in by_fam}
    per_fa = {str(f): fam_ci(f, "fa") for f in by_fam}
    ok = _passes_floor(out["sep"][1], out["lr"][1], min_separation_lower, min_lr_lower)
    if _above(unresolved / draws, max_unresolved):
        verdict = (f"refused: {unresolved} of {draws} bootstrap draws unresolved (more than {max_unresolved:.0%}); "
                   "the intervals would describe only the draws that resolved. More patients, or more kinds of "
                   "damage holding harmful and harmless doses, are needed")
    else:
        verdict = "qualified" if ok else "refused: below the floor"
    return Qualification(line, out["det"], out["fa"], out["sep"], out["lr"], per_det, per_fa, classes, verdict, floor,
                         detection_in_sample=line.detection, false_alarm_in_sample=line.false_alarm,
                         bootstrap={"draws": draws, "unresolved": unresolved,
                                    "levels": "patients within class; families; doses within family",
                                    "patients": {"positive": int(positive.sum()), "negative": int((~positive).sum())}})


def reanchor(monitor: Tier1Monitor, ladder: Mapping[str, np.ndarray], groups: np.ndarray, labels: np.ndarray,
             calls: Mapping[str, np.ndarray], **kwargs) -> Qualification:
    """The re-anchoring policy (untested: TCGA has no timeline to test it on). One anchor, one alarm: a laboratory
    moves its reference only after a labelled laboratory verification, pooled across verification cycles until
    they meet qualification's data rule. ``monitor`` is fitted on the new reference; the verification cases are the
    pooled ones. Qualification is re-run in full, so the new line carries a new lock and the old line refuses the new
    monitor."""
    return qualify(monitor, ladder, groups, labels, calls, **kwargs)
