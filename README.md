# wsidrift

A label-free, model-agnostic validity monitor for deployed computational pathology pipelines.

It compares a batch of deployment data with a validated reference batch and flags when the batch has shifted. Its monitors read input features, embeddings or the deployed model's output probabilities, never labels. An experimental route sets an alarm line once from a laboratory's labelled verification slides.

> **Status: pre-alpha (0.3.0).** The input monitors (Tier 1 and Tier 2) are implemented and tested on synthetic data; Tier 1 has also been checked on real whole-slide-image tiles with no shift; with slide groups it stayed within its nominal false-alarm rate (see Limitations). 0.3.0 adds monitors of the deployed model's outputs at the slide level, a one-page check for laboratories, label-free fixes and, as an experiment, alarm lines a laboratory sets from its own slides. Detection of real, harmful shifts has **not** yet been demonstrated, and no flag is yet linked to measured performance loss. Don't use it for clinical decisions.

> **CLIA.** wsidrift has not been validated against, and does not currently meet, any CLIA requirement; whether it could support a laboratory's CLIA obligations is untested.

## How it works

```
Input features ──► Tier 1: Input divergence (MMD², Wasserstein)  ─┐
                                                                  ├─► Conjunction rule ──► Validity flag
Embeddings (+ logits) ──► Tier 2: Model response (Mahalanobis, energy) ─┘
```

- **Tier 1** tests whether the deployment features come from the same distribution as the reference. It uses a permutation two-sample test on MMD² and mean Wasserstein-1, at false-alarm rate α.
- **Tier 2** checks whether deployment embeddings sit unusually far from the reference, or unusually close to its centre (Mahalanobis distance, two-sided), and optionally whether the classifier is unusually uncertain (energy score). Thresholds are calibrated on held-out reference data at false-alarm rate α.
- **The flag** is raised when both tiers flag. Use `require_both=False` to flag when either does.

α is the false-alarm rate of each tier separately. The combined flag has its own rate: lower with the AND rule, higher
with OR. With no shift, α = 0.05 per tier and the same features feeding both tiers, the AND flag fired in 0.2% of
batches in 16 dimensions and 0.5% in 64, and the OR flag in 8.0% and 9.5% (`experiments/combined_false_alarms.py`).

## Monitors of the deployed model

Tier 1 and Tier 2 look at the inputs. These monitors read the deployed model's own output, one probability per slide,
with a case id so that slides of one case move together. They need no labels and no access to the model's internals.

| Monitor | Question | Module |
|---|---|---|
| S3 | Has the distribution of the model's probabilities moved? | `wsidrift.output.OutputMonitor` |
| S4 | Has its accuracy probably fallen? Label-free estimates of accuracy, sensitivity and specificity | `wsidrift.performance.PerformanceEstimator` |
| S5, S5b | In a stream of cases: has a CUSUM statistic, or the rate of flagged slides, risen? | `wsidrift.sequential` |
| S6 | Are conformal prediction sets less certain? Is the stream still exchangeable? | `wsidrift.conformal` |
| S7 | Which slides are unlike the validated baseline? | `wsidrift.slide_flags` |
| S9 | Could a model that agrees with yours on validated slides disagree with it on this batch? | `wsidrift.shadow` |

`wsidrift.prescribe` offers label-free fixes (a cut-off reset by quantile matching, re-estimating the positive rate,
re-standardising features) and says what each assumes. `wsidrift.describe` names the nearest kind of simulated damage,
which is a suggestion, not a finding.

For a laboratory, `wsidrift check` puts the detection, the slides to look at and the fixes on one page:

```bash
wsidrift check --baseline baseline.csv --batch batch.csv --threshold 0.5 --html report.html
```

Both files have the columns `slide_id`, `case_id` and `prob`, and no labels: the command refuses a file with a column
named `label`, `labels`, `y`, `y_true`, `target`, `targets`, `stage`, `truth`, `ground_truth` or `diagnosis`. See the
[lab guide](https://github.com/athakur569/wsidrift/blob/main/docs/lab_guide.md).

**The default monitor.** The laboratory chooses which monitors raise the alert (`--monitors S3,S4`). If it chooses
none, the default runs: S3 at its nominal line (an overall false-alarm rate of 5% under no change, split over its two
tests), and the report says it is the default. The default is the option the current evidence favours (one
evaluable study), named in a versioned evidence table shipped with the package
(`wsidrift/evidence/default_monitor.json`, read by `wsidrift.defaults`). Version 1 rests on the TCGA ER study's
Virchow arm, unpublished: on synthetic damage applied to real TCGA slides, S3 at its nominal line detected 57.3% of
harmful batches and alarmed on 3.0% of harmless ones (2.9% with a drop on a harm bound compared exactly), at alpha
0.05 on batches of 47 cases (about 50 slides) against a baseline of 106 to 123 cases, with 199 permutations; other
settings give other rates, and the report leaves the rates out when the check's alpha differs. The ResNet-50 arm was
not evaluable. Each number is pinned by the SHA-256 of the file it was read from. The default changes only when a sealed result supports the change, with a new
table version. The check refuses, before running, any setting in which a chosen test could never flag.

## Alarm lines a laboratory sets (experimental)

On synthetic damage applied to real TCGA slides (the TCGA ER study, Virchow arm), Tier 1's MMD² at its permutation
test's nominal line detected 98% of harmful batches but alarmed on 84% of harmless ones; a line set from labelled
slides, as below, detected 81% and alarmed on 18% (an unpublished design check, file SHA-256
`d4fc2cdba11a299139810eac5d53a812349a50e8f80f7871da1ebc69dee7e785`). `wsidrift.alarm` lets a laboratory set the line itself, from its own labelled verification
slides, and measure how the monitor then does:

1. Apply the damage ladder (`wsidrift.ladder`) to verification slides the model was never trained on, and record the
   model's call on every slide under every dose.
2. `qualify` classes each dose by how far sensitivity, specificity and balanced accuracy fall against the same slides
   undamaged: harmful at 0.10, 0.10 or 0.05 or more, harmless at 0.05, 0.05 and 0.02 or less. It sets the line that
   detects the most harmful damage with at most 10% false alarms on harmless damage, each kind of damage weighted
   equally, and measures detection and false alarms with patient-clustered intervals, each kind graded by a line set
   without it. The verdict is "qualified", "refused: below the floor" (separation's lower bound must be above 0 and
   the positive likelihood ratio's at least 2) or "refused: not enough data" (at least three times the batch size in
   slides, 10 patients with a positive slide and 10 with negative slides only, and 3 harmful and 4 harmless doses
   are needed). A laboratory may raise the floor or lower the cap, never the reverse. Near the minimum, a line can
   false-alarm on new batches a few points above its cap: in a simulation with no damage, 14.9% against the 10% cap
   when set from three times the batch size, 11.9% from eight times (`experiments/alarm_line_fresh_false_alarms.py`).
3. The qualified line is then used without labels. It records the wsidrift version, encoder, monitor settings and
   reference it was set with, and refuses any other: requalify after any change to the pipeline.

Labels are read only to qualify. See the limitations below before relying on a line.

## Install

```bash
pip install wsidrift            # numpy, scipy, scikit-learn only
pip install "wsidrift[torch]"   # adds PyTorch, needed only for Tier2Monitor.from_encoder
pip install "wsidrift[ladder]"  # adds OpenCV and scikit-image, needed only for the damage ladder
```

## Example

```python
import numpy as np
from wsidrift.monitor.pipeline import MonitorPipeline

rng = np.random.default_rng(0)
reference = rng.standard_normal((500, 64))            # e.g. encoder embeddings of validated slides
deployment = rng.standard_normal((100, 64)) + 0.5     # a shifted batch

pipe = MonitorPipeline(alpha=0.05).fit(reference)
result = pipe.score(deployment)
print(result.invalid)       # True
print(result.summary())     # statistics, p-values and thresholds
```

To give Tier 1 its own input features (for example stain or colour statistics) and Tier 2 encoder embeddings and logits:

```python
pipe = MonitorPipeline().fit(ref_features, reference_embeddings=ref_emb, reference_logits=ref_logits)
result = pipe.score(dep_features, embeddings=dep_emb, logits=dep_logits)
```

Command line, Tier 1 only:

```bash
wsidrift score --reference ref.npy --deployment dep.npy --alpha 0.05
# tile-level data: one slide id per row, one per line
wsidrift score --reference ref.csv --deployment dep.csv \
    --reference-groups ref_slides.txt --deployment-groups dep_slides.txt
```

Features can be `.npy` or comma-separated `.csv` (a header row is detected and skipped).

## What's implemented

| Component | State |
|---|---|
| Tier 1 (MMD², Wasserstein, permutation test) | Implemented; synthetic tests only |
| Tier 2 (Mahalanobis, energy, calibrated thresholds) | Implemented; synthetic tests only |
| Conjunction rule and `MonitorPipeline` | Implemented; synthetic tests only |
| Macenko and Reinhard normalization, ΔG and statistics helpers | Implemented; not validated |
| Slide-level monitors (S3 to S9), `wsidrift check` and its default monitor, describe and prescribe | Implemented; simulated-data suites in `validation/`; used in the stainrob-benchmark studies |
| Alarm lines, local qualification and the damage ladder | Implemented; experimental; synthetic tests only; untested on an independent task |
| Link from divergence to predicted performance loss (ΔG) | Not implemented |
| E1 to E9 model training | Not part of this package ([stainrob-benchmark](https://github.com/athakur569/stainrob-benchmark)) |

On synthetic Gaussian data at α = 0.05 (16 dimensions, 1,000 fresh reference sets of 400 samples, batches of 100), the measured false-alarm rate is 3.6% for Tier 1 and 6.0% for Tier 2 (`experiments/null_false_alarms.py`). The figures first reported, 2.5% and 5.4%, came from settings that were not recorded; before Tier 2 became two-sided the same script gave 4.8%. Tier 2 runs somewhat above α when the reference is small for its dimension: 6.6 to 7.3% with 40 reference samples in 5 and 16 dimensions, 5.3 to 5.9% with 100 and 4.5 to 5.5% with 200 (`experiments/tier2_reference_size.py`), and 6.5% with 500 samples in 64 dimensions (`experiments/combined_false_alarms.py`). These numbers say the calibration roughly works as designed; they say nothing about performance on pathology data.

## Versions and where each number comes from

| Version | Commit | Note |
|---|---|---|
| 0.1.0 (PyPI, tag `v0.1.0`) | `10d4e42` | The uploaded source matches this commit file for file. |
| 0.1.1 (PyPI, tag `v0.1.1`) | `b85875f` | The uploaded source matches this commit file for file. The commit titled "release: 0.1.1" (`4db4e95`) is four commits earlier. |
| 0.1.2 (PyPI, tag `v0.1.2`) | the tagged commit | Adds `groups`, input guards, the two-sided Tier 2 and the other fixes in the CHANGELOG. |
| 0.3.0 (PyPI, tag `v0.3.0`) | the tagged commit | Everything in 0.1.2, plus the slide-level monitors, `wsidrift check` and its default monitor, describe, prescribe and the experimental alarm lines. 0.2.0 was not released on its own. |

Check any release yourself with `python tools/verify_pypi_release.py 0.1.2` (from a clone with tags): it downloads
the source archive from PyPI and compares it with the tagged commit file for file. If you use `main` after a release,
cite its commit hash as well as the version.

| Number | Where | First reported in | Script |
|---|---|---|---|
| False-alarm rates with no shift, synthetic: 3.6% (Tier 1) and 6.0% (Tier 2, two-sided) | above | `4db4e95` (as 2.5% and 5.4%, settings not recorded) | `experiments/null_false_alarms.py` |
| Tier 2 by reference size: 50 to 100% below 40 samples, 4.5 to 7.3% from 40 to 200 | above, Limitations | this table | `experiments/tier2_reference_size.py` |
| Tier 2 with groups, by reference clusters: up to 81% below 12, 4 to 9% from 12 (α = 0.05) | Limitations | this table | `experiments/tier2_reference_clusters.py` |
| Combined flag with no shift: AND 0.2% / 0.5%, OR 8.0% / 9.5% | How it works | this table | `experiments/combined_false_alarms.py` |
| AND rule against shrinking spread: 100% (two-sided Tier 2); 0% under 0.1.1's one-sided rule | Limitations | this table | `experiments/and_rule_power.py` |
| Runtime about 13 s (1,000 × 200 samples, 2,048 features) | Limitations | `4db4e95` | `experiments/tier1_runtime.py` (13.4 s on an Apple-silicon Mac, 5 Nov; machine-dependent) |
| Clustered simulation: Tier 1 100% → 6%, Tier 2 64% → 6% (one-sided, as first reported: 52% → 11%) | CHANGELOG | `737321c` | `experiments/clustered_false_alarms.py` |
| CAMELYON17 no-shift check: 82% / 100% → 5% / 2% | Limitations, CHANGELOG | `cc29c11` | stainrob-benchmark [`scripts/null_check_tile_vs_slide.py`](https://github.com/athakur569/stainrob-benchmark/blob/9a8cf62b4eb07b4b5318593b365e2328de19e1d0/scripts/null_check_tile_vs_slide.py), from the training-split features of its `scripts/extract_tier1.py`; reproduced 5 Nov |

| Alarm lines on the TCGA ER study (Virchow arm): nominal line 98% detected, 84% harmless alarmed; a laboratory-set line 81% and 18%; 37% on harmless real-site batches | Alarm lines, Limitations | 0.3.0 | none in this repository: an unpublished design check, file SHA-256 `d4fc2cdba11a299139810eac5d53a812349a50e8f80f7871da1ebc69dee7e785` |
| Default monitor evidence: S3 57.3% detected, 3.0% (2.9% compared exactly) harmless alarmed | The default monitor | 0.3.0 | none in this repository: the study's readings, SHA-256 in `wsidrift/evidence/default_monitor.json` |
| A laboratory-set line's false alarms on new batches, no damage: 19.6% (verification set twice the batch size), 14.9% (three times), 14.4% (four), 11.9% (eight), against a 10% cap | Alarm lines, CHANGELOG | this table | `experiments/alarm_line_fresh_false_alarms.py` |

Until a number has a script, treat it as reported, not reproducible from this repository.

## Limitations

- **Correlated samples (important).** Tiles from one slide resemble each other. Release 0.1.1 permutes and
  bootstraps single tiles, which treats them as independent: on real CAMELYON17 tiles with no shift at all
  (training slides split into two random halves), Tier 1 alarmed in 82% (pixel statistics) and 100%
  (DenseNet-121 features) of 40 splits at a nominal 10%. From 0.1.2, `fit` and `score` take `groups` (one slide
  or patient id per sample); with slide groups the same check alarmed in 5% and 2%. Pass `groups` for any
  tile-level data.
- **Bad input in 0.1.1.** Release 0.1.1 does not check for NaN or infinite values, and one such value decides the
  result. In Tier 1 it gives a NaN statistic and the smallest possible p-value, so the batch is flagged whatever the data
  show. In Tier 2 it gives a NaN mean distance that never flags, so the AND rule stays silent even on a clear shift. With
  0.1.1, check your features with `numpy.isfinite` before calling `score`. From 0.1.2 the monitors refuse such input and name the rows.
- **Shifts that shrink the spread: fixed in 0.1.2, not in 0.1.1.** In 0.1.1, Tier 2 flags only when distances from
  the reference grow. Deployment embeddings that are less spread out than the reference (pulled toward its mean, as
  blank or blurred tiles might be) never trip it, so the default AND flag never fires either, whatever Tier 1 sees.
  From 0.1.2, Tier 2's Mahalanobis check is two-sided, each tail at half its share of α. Synthetic check (64
  dimensions, 500 reference samples, batches of 100, α = 0.05, 200 runs; `experiments/and_rule_power.py`): spread
  × 0.8, × 0.5 and × 0.01 are flagged by Tier 1 in 100% of runs and by the AND rule in 100%, against 0% under the
  one-sided rule. With 0.1.1, read Tier 1 and Tier 2 separately, or use `require_both=False`.
- **The AND rule catches no more than its weaker tier.** A shift that Tier 2 barely registers in either direction
  goes unflagged even when Tier 1 sees it clearly: a mean shift of 0.1 in every dimension is flagged by Tier 1 in 97%
  of runs and by the AND rule in 12% (same script). Requiring both tiers lowers false alarms (0.2 to 0.5% with no shift,
  against 8.0 to 9.5% for OR; `experiments/combined_false_alarms.py`); it never adds detections.
- **Small reference sets are refused.** Tier 2 needs at least 40 reference samples to calibrate its threshold
  out of sample; below that it false-alarmed in 50 to 71% of clean batches in 5 dimensions and 100% in 16, at a
  nominal 5% (`experiments/tier2_reference_size.py`). With `groups`, it also needs at least 12 reference clusters
  (slides): with fewer, and strong slide effects, it false-alarmed in up to 81% of clean batches at a nominal 5%,
  and 11 to 34% with 4 to 10 slides; from 12 slides, 4 to 9% (`experiments/tier2_reference_clusters.py`). 0.1.2 raises
  an error in both cases (pass `allow_small_reference=True` to override). Tier 1 refuses settings in which it could
  never flag: too few permutations for α, or too few samples or clusters for a permutation test to reach α.
- **Validation so far.** Tier 1 has been checked on real tiles under the null (above; [the finding that neighbouring tiles are correlated](https://github.com/athakur569/stainrob-benchmark/blob/c2a1d2706f1062fb76b7ea8e3db3639bdeb0f366/docs/research_log.md#iss-039--statistics--neighbouring-tiles-are-correlated)); Tier 2 and the
  conjunction rule have been tested on simulated data only. Detection of real, harmful shifts is the subject
  of ongoing work and is not yet demonstrated.
- **Alarm lines are experimental and untested on an independent task.** Their planned TCGA test (endometrial MSI) was
  not evaluable, because the task did not reach the study's pre-set learnability bar.
- **No damage ladder can calibrate differences between hospitals.** Preparation, staining and case mix are not
  synthetic damage. On the TCGA ER study's batches (Virchow arm, every kind of damage in the ladder), a line meeting
  the 10% cap on average alarmed on 37% of harmless real-site batches (an unpublished design check, file SHA-256
  `d4fc2cdba11a299139810eac5d53a812349a50e8f80f7871da1ebc69dee7e785`). Every qualification carries this limitation (`Qualification.limitations`).
- **The 10% cap is an average over kinds of damage.** One kind can sit well above it, so the per-kind rates are always
  reported beside it.
- **Harm near the bound cannot be resolved on a small batch, even with labels.** On a batch of 50 slides with 25
  positive, the standard error of a sensitivity of 0.8 is 0.08, close to the 0.10 bound itself. There is no amber
  level for such batches.
- **Re-anchoring is a policy, not evidence.** One reference and one alarm; the reference moves only after a labelled
  verification, and any change to the pipeline means requalifying. TCGA has no timeline, so this is untested.
- **Verification slides must be new to the model.** On slides a model was trained on, every dose looks more harmful
  than on new patients, so `qualify` refuses unless told the slides were never used for training.
- Assumes covariate shift: the input distribution changes while the relationship between inputs and labels stays the same. This is reasonable for stain and scanner variation, and doesn't hold for changes in label definitions.
- Tier 1 runs a permutation test, so it costs more on large batches: about 13 seconds for 1,000 reference and 200 deployment samples with 2,048-dimensional features (`experiments/tier1_runtime.py`: 13.4 s on an Apple-silicon Mac, 5 Nov 2026; the time depends on the machine).
- Tier 2's Mahalanobis statistic is less sensitive than Tier 1 to small shifts spread across many dimensions.

## License

Apache License 2.0, from 0.3.0 (see `LICENSE`). Releases 0.1.0, 0.1.1 and 0.1.2 remain under the MIT License.
