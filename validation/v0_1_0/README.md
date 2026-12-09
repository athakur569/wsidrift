# Suite for the 0.1 line

Runs against PyPI 0.1.0, PyPI 0.1.1 and `main` before 0.2. Each gets a different result, and that difference is the point.

## What 0.1.x claims

Compare a deployment batch with a validated reference and flag the batch when it has shifted.
- **Tier 1:** a permutation two-sample test on MMD² and mean Wasserstein distance.
- **Tier 2:** Mahalanobis distance on embeddings and, if given, energy on logits.
- **AND rule:** the batch is flagged only when both tiers flag.

## What is tested

| Test file | Checks |
|---|---|
| `test_v010_api.py` | Modules import; the README example runs; the CLI works; no function takes a label; Tier 2 invents nothing without logits; the energy direction; the AND rule flags a subset of the OR rule |
| `test_v010_statistics.py` | False-alarm rate on independent samples; power on a clear shift; the correlated-tile limit; the cluster fix on `main`; determinism |

## Known defects of the literal 0.1.0 release

Recorded rather than hidden. All were fixed in 0.1.1.
- `MonitorPipeline` crashes on every call
- `wsidrift.norm` has a syntax error
- Tier 1's default thresholds are fixed guesses, and it raised a false alarm on every simulated no-shift batch tried
- It needs PyTorch, Lightning and OpenSlide to import

## A NaN feature decides the result, in the PyPI 0.1 releases

One NaN gives a NaN statistic. With 0.1.0's fixed thresholds it can never alarm. With Tier 1's permutation test in 0.1.1
it always alarms, at the smallest possible p-value. Tier 2 goes the other way: it never flags, so the AND rule stays silent
even on a clear shift. Tested as known limits on those releases. `main` refuses the input, and that is tested too.

## Known limit of 0.1.1

Tier 1 permutes single tiles, and tiles of one slide are correlated, so it false-alarms with no shift at all. On real
CAMELYON17 tiles that was 82-100% at a nominal 10%. `main` adds `groups`, which fixes this for correlated tiles, but it
was never released to PyPI.

## Later findings not encoded here

The rehearsal found that even with `groups`, the choice of unit and of reference still decides whether the monitor works
on real data (see `stainrob-benchmark/docs/posthoc_analyses.md`). It also found that a calibrated input monitor alarms
at every new hospital: it tracks appearance, not harm. That is why 0.2.0 watches the model instead.
