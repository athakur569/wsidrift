"""0.2.0: no monitor reads a label, and S7, the per-slide flag.

S7 answers the user's actual question about one unlabelled slide. Its promise is narrow: under no change, at most alpha
of slides are flagged. Whether a flag means the model is wrong is graded with outcomes inside these tests only.
"""

import importlib
import inspect

import numpy as np

from wsidrift.slide_flags import EmbeddingDistance, SlideFlagger, conformal_pvalues, low_confidence

LABEL_LIKE = {"label", "labels", "y", "y_true", "target", "targets", "stage", "truth", "ground_truth"}
ALPHA = 0.05


def test_no_public_function_takes_a_label():
    for name in ["wsidrift.clusters", "wsidrift.output", "wsidrift.performance", "wsidrift.slide_flags"]:
        mod = importlib.import_module(name)
        for attr, obj in inspect.getmembers(mod):
            if attr.startswith("_") or getattr(obj, "__module__", None) != name:
                continue
            fns = [obj] if inspect.isfunction(obj) else [m for _, m in inspect.getmembers(obj, inspect.isfunction)]
            for fn in fns:
                bad = set(inspect.signature(fn).parameters) & LABEL_LIKE
                assert not bad, f"{name}.{attr}.{fn.__name__} takes {bad}"


def test_conformal_pvalues_formula_and_range():
    b = np.array([1.0, 2.0, 3.0, 4.0])
    assert conformal_pvalues(b, np.array([0.0, 2.5, 9.0])).tolist() == [1.0, 3 / 5, 1 / 5]


def test_flag_rate_is_at_most_alpha_when_nothing_changed():
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(300):
        base, new = rng.normal(size=80), rng.normal(size=80)
        _, flags = SlideFlagger(alpha=ALPHA).fit(base).flag(new)
        rates.append(flags.mean())
    assert np.mean(rates) <= ALPHA + 0.005


def test_a_score_fitted_on_the_baseline_itself_inflates_flags():
    """The trap in the module docstring: in-sample baseline scores are small, so new slides look strange. It needs a
    score that uses all the dimensions; with heavy PCA truncation the bias can run the other way. Either way the rule is
    the same, and only a fixed external fit holds the promise."""
    rng = np.random.default_rng(1)
    external, inflated = [], []
    for _ in range(40):
        train, base, new = (rng.standard_normal((100, 30)) for _ in range(3))
        fixed = EmbeddingDistance(n_components=30, shrinkage=0.0).fit(train)
        _, f = SlideFlagger(ALPHA).fit(fixed.score(base)).flag(fixed.score(new))
        external.append(f.mean())
        in_sample = EmbeddingDistance(n_components=30, shrinkage=0.0).fit(base)
        _, f = SlideFlagger(ALPHA).fit(in_sample.score(base)).flag(in_sample.score(new))
        inflated.append(f.mean())
    assert np.mean(external) <= 2 * ALPHA
    assert np.mean(inflated) >= 3 * ALPHA


def test_low_confidence_flags_concentrate_errors_when_calibrated():
    rng = np.random.default_rng(2)
    z = rng.normal(0, 3, 8000)
    p = 1 / (1 + np.exp(-z))
    y = rng.random(len(p)) < p
    half = len(p) // 2
    _, flags = SlideFlagger(ALPHA).fit(low_confidence(p[:half])).flag(low_confidence(p[half:]))
    wrong = (p[half:] >= 0.5) != y[half:]
    assert wrong[flags].mean() >= 3 * wrong[~flags].mean()


def test_low_confidence_respects_the_operating_threshold():
    assert low_confidence(np.array([0.4]), threshold=0.3)[0] == 1 - 0.4
    assert low_confidence(np.array([0.2]), threshold=0.3)[0] == 1 - 0.8


def test_known_limit_appearance_flags_do_not_concentrate_errors():
    """Appearance is not harm, at the level of one slide. New slides look different, the model is no worse, and a flag
    built on image features fires often while saying nothing about who is wrong. Real-data analogue: 23% flagged, error
    enrichment 0.84-0.99 (v0.2 Stage A)."""
    rng = np.random.default_rng(3)
    d = 30
    train, base = rng.standard_normal((400, d)), rng.standard_normal((200, d))
    new = rng.standard_normal((2000, d)) + 0.5
    z = rng.normal(0, 3, 2000)                      # the model's scores are independent of the appearance shift
    p = 1 / (1 + np.exp(-z))
    wrong = (p >= 0.5) != (rng.random(2000) < p)
    distance = EmbeddingDistance(n_components=20).fit(train)
    _, flags = SlideFlagger(ALPHA).fit(distance.score(base)).flag(distance.score(new))
    assert flags.mean() >= 3 * ALPHA
    assert 0.6 <= wrong[flags].mean() / wrong[~flags].mean() <= 1.4
