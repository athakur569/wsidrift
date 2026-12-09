"""The default monitor, used when a laboratory chooses none, and the evidence it rests on.

At install a laboratory chooses its monitors and their lines. If it chooses nothing, wsidrift uses the option the
current evidence favours (one evaluable study), named in a versioned evidence table shipped with the package
(``wsidrift/evidence/default_monitor.json``): which study, which numbers, at which settings, and where they come from.
Today that is S3, the output monitor, at its nominal line. The default changes only when a sealed result supports the
change, and each change gets a new table version. The evidence is unpublished; each number is pinned by the SHA-256 of
the file it was read from.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from importlib import resources

from ._exact import EXACT_TOL

MONITORS = ("S3", "S4")                 # the batch monitors a laboratory can choose in ``check_batch``
_REQUIRED = {"table", "version", "default", "rule", "evidence"}
_RATES = ("detection_harmful", "false_alarm_harmless")


def _proportion(v, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
        raise ValueError(f"evidence table: {where} is not a proportion ({v!r})")
    return float(v)


def _sha256(v, where: str) -> None:
    if not isinstance(v, str) or len(v) != 64 or set(v) - set("0123456789abcdef"):
        raise ValueError(f"evidence table: {where} has no SHA-256")


def _dict(v, where: str) -> dict:
    if not isinstance(v, dict):
        raise ValueError(f"evidence table: {where} is not a mapping ({type(v).__name__})")
    return v


def _count(v, where: str) -> None:
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise ValueError(f"evidence table: {where} is not a positive whole number ({v!r})")


def check_table(t: dict) -> dict:
    """ValueError unless ``t`` is a well-formed evidence table: one default monitor; every study names that monitor
    and carries a SHA-256 for its source; at least one study is evaluable; an evaluable study gives both rates, as
    proportions, the batch counts and the settings the rates hold for; a study that is not evaluable gives a reason and
    no rates; an exact-comparison reading carries its own SHA-256 and rates."""
    missing = _REQUIRED - set(_dict(t, "the table"))
    if missing:
        raise ValueError(f"evidence table: missing {sorted(missing)}")
    monitor = _dict(t["default"], "the default").get("monitor")
    if monitor not in MONITORS:
        raise ValueError(f"evidence table: the default monitor {monitor!r} is not one of {MONITORS}")
    _proportion(t["default"].get("alpha"), "the default's alpha")
    if not isinstance(t["evidence"], list) or not t["evidence"]:
        raise ValueError("evidence table: the evidence is not a list of studies, or holds none")
    for e in t["evidence"]:
        name = repr(_dict(e, "a study").get("study"))
        if e.get("monitor") != monitor:
            raise ValueError(f"evidence table: {name} is evidence for {e.get('monitor')!r}, not the default {monitor!r}")
        if not isinstance(e.get("evaluable"), bool):
            raise ValueError(f"evidence table: {name} does not say whether it is evaluable")
        source = _dict(e.get("source", {}), f"{name}'s source")
        _sha256(source.get("readings_sha256"), f"{name}'s source")
        if e["evaluable"]:
            for k in _RATES:
                if k not in e:
                    raise ValueError(f"evidence table: {name} is evaluable but gives no {k}")
                _proportion(e[k], f"{name} {k}")
            for k in ("harmful", "harmless"):
                _count(_dict(e.get("batches", {}), f"{name}'s batches").get(k), f"{name}'s {k} batches")
            s = e.get("settings")
            if not isinstance(s, dict):
                raise ValueError(f"evidence table: {name} gives no settings for its rates")
            _proportion(s.get("alpha"), f"{name}'s alpha")
            for k in ("batch_cases", "permutations"):
                _count(s.get(k), f"{name}'s {k}")
            if "exact_comparison" in e:
                x = _dict(e["exact_comparison"], f"{name}'s exact comparison")
                _sha256(x.get("readings_sha256"), f"{name}'s exact comparison")
                for k in _RATES:
                    _proportion(x.get(k), f"{name}'s exact comparison {k}")
        else:
            if not e.get("reason"):
                raise ValueError(f"evidence table: {name} is not evaluable and gives no reason")
            present = [k for k in (*_RATES, "exact_comparison") if k in e]
            if present:
                raise ValueError(f"evidence table: {name} is not evaluable, so it gives no rates (found {present})")
    if not any(e["evaluable"] for e in t["evidence"]):
        raise ValueError("evidence table: no evaluable study supports the default")
    return t


@lru_cache(maxsize=1)
def _shipped() -> dict:
    return check_table(json.loads(resources.files("wsidrift").joinpath("evidence/default_monitor.json")
                                  .read_text("utf-8")))


def evidence_table() -> dict:
    """The shipped evidence table, checked (``check_table``). Each call returns a fresh copy, so a caller that changes
    it cannot change the default."""
    return copy.deepcopy(_shipped())


def default_monitors() -> tuple:
    """The monitors ``check_batch`` runs when the laboratory chooses none."""
    return (_shipped()["default"]["monitor"],)


def default_label(alpha: float | None = None) -> str:
    """One line naming the default and its evidence, for reports: the rates with the settings they hold for. Given the
    check's ``alpha``, the rates are left out when it differs from the alpha they were measured at."""
    t = _shipped()
    e = next(e for e in t["evidence"] if e["evaluable"])
    s = e["settings"]
    head = (f"{t['default']['monitor']} at its nominal line, the default (evidence table version {t['version']}: "
            f"{e['study']}, {e['status']}; ")
    if alpha is not None and abs(alpha - s["alpha"]) > EXACT_TOL:
        return head + (f"its rates were measured at alpha {s['alpha']:g} and do not apply at this check's alpha "
                       f"{alpha:g})")
    exact = e.get("exact_comparison")
    fa = f"{e['false_alarm_harmless']:.1%}" + (f" ({exact['false_alarm_harmless']:.1%} compared exactly)"
                                               if exact else "")
    base = s.get("baseline_cases")
    against = f" against a baseline of {base[0]} to {base[1]} cases" if isinstance(base, list) and len(base) == 2 else ""
    return head + (f"{e['detection_harmful']:.1%} of harmful batches detected and {fa} of harmless batches alarmed, "
                   f"in the study: at alpha {s['alpha']:g} on batches of {s['batch_cases']} cases (about "
                   f"{s.get('batch_slides_about', s['batch_cases'])} slides){against}, with {s['permutations']} "
                   f"permutations, on {e['damage'].split(':')[0]})")
