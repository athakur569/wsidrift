# Changelog

## 0.3.0: 9 December 2026, pre-alpha

Includes every change in 0.1.2 below. 0.2.0 was not released on its own; its slide-level monitors ship here.

### Added

**Alarm lines a laboratory sets, and local qualification (experimental).**
- `wsidrift.alarm`: a laboratory sets the alarm line of the appearance monitor (Tier 1's MMD²) from its own labelled
  verification slides and a damage ladder, measures how the monitor then does, and gets a verdict.
  `calibrate_alarm_line` sets the line: the lowest one whose false-alarm rate on harmless damage, each kind of damage
  weighted equally, is at most 10%. `qualify` measures detection and false alarms out of family (each kind of damage
  flagged by a line set without it), overall and per kind, with patient-clustered intervals, and returns "qualified",
  "refused: below the floor" or "refused: not enough data". A laboratory may raise the floor or lower the cap, never
  the reverse. `reanchor` re-runs qualification on a new reference after a labelled verification (the policy is
  untested). Every line records the wsidrift version, encoder, monitor settings and reference it was made with
  (`Lock`), and `AlarmLine.flagged` refuses any other. Labels are read only to qualify; a line is then used without
  them. A drop, rate or interval end equal to its bound counts as equal to it (to within 1e-12), so a value exactly on
  a bound is not put on the wrong side by floating point.
- Qualification refuses ("not enough data") a verification set with fewer than three times the batch size in
  slides, or fewer than 10 patients with a positive slide or with negative slides only (counted as its bootstrap
  counts them): below that the batches share many of their slides and the intervals shrink towards a point. Near the
  minimum, a line's false-alarm rate on new batches can still run a few points above its cap: in a simulation with no
  damage, 14.9% against the 10% cap from three times the batch size, 11.9% from eight times
  (`experiments/alarm_line_fresh_false_alarms.py`). It also refuses when more than 20% of its bootstrap draws resolve
  no rate (their resampled kinds of damage hold only harmful or only harmless doses), and reports the count. A line
  records the sizes of the batches that set it and refuses a batch of another size, and a line that records none
  (made by an earlier version) is refused with "requalify".
- `wsidrift.ladder`: the damage ladder (blur, scanner striping, missing tissue, JPEG compression, stain intensity and
  colour, consistent over-staining, each at graded strengths), a port of the TCGA study's dose code with the same
  output byte for byte at the study's library versions. Needs `pip install "wsidrift[ladder]"`.
- Experimental, opt-in, and untested on an independent task: its planned test was not evaluable. See the README's
  limitations.

**Monitors of the deployed model, at the slide level.**
- `wsidrift.clusters`: `cluster_permutation_test` (exact; whole clusters reassigned) and `cluster_bootstrap`.
  Permute the unit the batches were assembled from, within any strata they were balanced on.
- S3 `wsidrift.output.OutputMonitor`: has the distribution of the model's probabilities moved (energy distance of
  logits, and the positive rate at the operating threshold)?
- S4 `wsidrift.performance.PerformanceEstimator`: label-free accuracy (average confidence; ATC, Garg et al. 2022),
  soft sensitivity and specificity at any operating threshold, each with an exact cluster-permutation alarm and a
  minimum drop. Assumes calibrated probabilities; under-reports a harder case mix.
- S6 `wsidrift.conformal`: `ConformalSetMonitor` (non-singleton prediction sets against a developer-calibrated
  quantile), `ConformalMartingale` and `OnlineConformalMartingale` (exchangeability-valid; Vovk et al. 2003).
- S5 `wsidrift.sequential.CusumMonitor`, with `calibrate_bootstrap` for small baselines (reference uncertainty
  propagated), and S5b `FlagRateMonitor`, an anytime-valid betting test that the flagged-slide rate has risen.
- S7 `wsidrift.slide_flags`: per-slide conformal flags (`SlideFlagger`) on low confidence or on distance in a fixed
  external projection (`EmbeddingDistance`).
- S9 `wsidrift.shadow.ShadowDisagreement`: could a model that agrees with yours on validated slides disagree on this
  batch? After Detectron (Ginsberg et al. 2023): black-box, a nearest-neighbour shadow, exact cluster permutation.
- `wsidrift.prescribe`: label-free fixes, namely a cut-off reset by quantile matching, EM prevalence re-estimation
  (Saerens et al. 2002) with the matching threshold, and feature re-standardisation.

**The laboratory check and its default monitor.**
- `wsidrift check`: a one-page check of a batch of slide scores against a baseline (`wsidrift.report`), and
  `wsidrift.describe`, which names the nearest simulated damage. Label-free: the CLI refuses a file with a label column.
  See `docs/lab_guide.md`.
- The laboratory chooses which monitors raise the alert (`--monitors`, `check_batch(monitors=...)`: S3, S4). If it
  chooses none, the default runs, S3 at its nominal line, and the report names it as the default.
  `wsidrift.defaults` reads the versioned evidence table shipped with the package
  (`wsidrift/evidence/default_monitor.json`, version 1): the study, its numbers, the settings they hold for (alpha,
  batch and baseline size, permutations) and the SHA-256 of the files they were read from. The report quotes the
  rates with those settings, introduced as the study's ("in the study:"), and leaves them out when the check's alpha
  differs. The table is checked when read, its shape included (a malformed one is refused with a message naming the
  part), and callers get a copy. The default changes only when a sealed result supports the change.
- `validation/`: separate acceptance suites for 0.1.x, 0.2.0 and 0.3.0, sharing no code.

### Changed
- Licence: from 0.3.0, wsidrift is released under the Apache License 2.0. Releases 0.1.0, 0.1.1 and 0.1.2,
  and the unreleased 0.2 code, remain under the MIT License.
- The conformal martingale keeps its value in log space (`log_value`), so it no longer overflows once evidence is
  overwhelming; alarms are unchanged.
- S4 compares a drop with its minimum exactly, as the alarm lines do: 0.95 to 0.90 is a drop of 0.05, though it
  computes as 0.04999..., and now reaches a minimum of 0.05.
- Tier 1 results record the batch's size (`n_slides`).

### Fixed
- **Input guards for the new monitors.** 0.1.2's refusal of NaN or infinite input now covers every monitor, fix and
  report added since, which also refuse any "probability" outside 0 to 1 and name the slides. Before release, one NaN
  in a CUSUM stream wiped its accumulated evidence to zero, and one in its baseline meant it could never alarm.
- **A test that could never flag is refused, not reported as "no signal".** The cluster permutation test, S3, S4,
  S6, S9, S7 and `wsidrift check` refuse a setting in which the p-value they expect for the most extreme batch
  possible is not below the level they flag at: too few permutations, too few clusters, or too few baseline slides.
  A statistic that does not change when the two batches swap (S3's energy distance, every two-sided test) reaches
  that extreme on a split and its mirror when the two sides hold as many clusters, so it counts both. Before
  release, three cases a side gave "No signal", so did 40 a side at 99 permutations, and four a side flagged by the
  luck of the permutations in 20 of 100 seeds. When S7 alone could never flag a slide, `wsidrift check` runs the
  alerting monitors and says that slide flags are unavailable for that baseline.
- **Other inputs that passed silently now stop with a message:** a conformal calibration set too small for its
  coverage (the quantile was the largest score; it does not exist), a CUSUM baseline of one value or with no spread,
  a prevalence outside 0 to 1 (with a hint when it looks like a percentage), cluster ids of another length than their
  values, calls or labels other than 0 and 1 in `dose_class` (0.7 was cast to 0), and a damage-ladder dose that does
  not exist (a negative level wrapped round). Balanced accuracy with one class absent is now uncomputable, as
  sensitivity or specificity is, rather than the other one alone. `AlarmLine.save` writes to the path it is given (it
  added ".npz", so `load` of the same path failed). `--monitors ""` is refused (it ran the default).
- `wsidrift check --json` and `wsidrift score --output` write null for a value that does not exist; they wrote NaN,
  which strict JSON parsers reject.
- **Settings a check cannot use are refused.** `check_batch` and `wsidrift check` refuse an alpha that is not strictly
  between 0 and 1, a threshold that is not a probability from 0 to 1 and a number of permutations that is not a
  positive whole number; `wsidrift score` refuses such an alpha or number of permutations. Before release,
  `wsidrift check --alpha nan` printed "No signal." on a batch whose positive rate went from 0% to 100%.

### Known issues
- Tier 1's permutation test (`Tier1Monitor`, `wsidrift score`) still refuses as released in 0.1.2: by the smallest
  p-value its permutations can give and by the number of distinct splits, without the Monte Carlo term that the other
  permutation tests now count. On very small batches (a few rows, or a few clusters, a side) it can run in a setting
  where it would flag only by the luck of its permutations.

## 0.1.2: 8 November 2026, pre-alpha

### Fixed (second external review pass, 6 November 2026)
- **Tier 2 with groups and few reference clusters** false-alarmed far above `alpha` without a warning: with strong
  slide effects and no shift, up to 81% at a nominal 5% below 12 reference slides, 11 to 34% with 4 to 10
  (`experiments/tier2_reference_clusters.py`). `fit` now raises below 12 reference clusters, with the same overrides
  as below 40 samples (`allow_small_reference=True`, or a fixed `maha_threshold`).
- **`Tier1Monitor.load` failed on groups saved from an object array** (what a pandas column's `.to_numpy()` gives):
  "Object arrays cannot be loaded when allow_pickle=False". `save` now stores groups as text; scores are unchanged.
- **Tile-level Tier 1 with tiny batches** (2 to 4 samples a side) could never flag and was not refused. It now raises when
  the number of distinct splits cannot give a p-value below α/2, as the cluster test already did.
- `wsidrift score --header auto|yes|no`: a CSV whose header row is all numbers (e.g. `1,2,3`) was read as data; pass
  `--header yes` for such files. The default (auto) is unchanged.

### Added (6 November 2026)
- `tools/verify_pypi_release.py VERSION`: compares a PyPI release's source with its tag, file for file.

### Fixed (external review, 5 November 2026)
- **Tier 2 below 40 reference samples** set its threshold on in-sample distances and false-alarmed in 50 to 100% of
  clean batches at a nominal 5% (50 to 71% in 5 dimensions with 20 to 30 samples, 100% in 16, two-sided;
  `experiments/tier2_reference_size.py`), with only a log message. `fit` now raises,
  unless `allow_small_reference=True` (or `t2_allow_small_reference=True` on `MonitorPipeline`) or a fixed
  `maha_threshold` is given.
- **Settings where Tier 1 could never flag** now raise: α/2 not above 1/(n_permutations + 1) (e.g. α = 0.005 with
  200 permutations, which stayed silent on a 50σ shift), and cluster tests with so few clusters that the p-value
  cannot fall below α/2 (2 slides per side allow 3 distinct splits).
- **Tier 2 with one reference cluster** returned a NaN distance that never flags. It now raises.
- **Logits with a different row count** from the embeddings were accepted. Tier 2 now raises.
- **The CLI crashed on `.csv` input**: it imported pandas, which is not a dependency, and would have dropped the first
  row as a header. CSV is now read with numpy; a header row is detected.
- `guards.probabilities` named the wrong row for 2-D input.
- Macenko normalization: a blank tile crashed with an IndexError, and float images scaled 0 to 1 gave meaningless output.
  Both now raise a clear error.
- A batch of 1 gave Tier 1 a misleading "statistic is NaN" error; it now says each batch needs 2 samples.
- **`MonitorPipeline.score` accepted inputs that differ from `fit`.** Fitted with `reference_embeddings` but scored
  without `embeddings`, Tier 2 scored the features against the embedding model (silently, if the widths matched);
  reference logits at `fit` but none at `score` dropped the energy check without a word. `score` now refuses any
  difference in embeddings, logits or groups and says which. A `ValidityMonitor` with a Tier 2 monitor now refuses a
  call without embeddings instead of quietly deciding on Tier 1 alone.
- **README's synthetic false-alarm rates corrected to what their script reproduces:** 3.6% (Tier 1) and 6.0%
  (Tier 2, two-sided; 4.8% one-sided) over 1,000 reference sets, not 2.5% and 5.4%, whose settings were not
  recorded.

### Changed
- **Tier 2's Mahalanobis check is two-sided** (decided 6 November 2026). It flags a batch whose mean distance from the
  reference is unusually large or unusually small, each tail at half the Mahalanobis share of α, both from the same
  cross-fitted bootstrap. One-sided, it could never flag a batch less spread out than the reference (blank, blurred or
  near-duplicate tiles), so the default AND rule stayed silent whatever Tier 1 saw: in `experiments/and_rule_power.py`
  spread × 0.8, × 0.5 and × 0.01 were flagged by the AND rule in 0% of runs; now in 100%. With no shift Tier 2
  false-alarms in 6.0% at α = 0.05 (`experiments/null_false_alarms.py`; one-sided 4.8%), and a mean shift that only
  Tier 1 sees well is flagged by the AND rule in 12% (one-sided 14%). The energy check stays one-sided, and a fixed
  `maha_threshold` keeps the old upper-only rule. `Tier2Result` gains `threshold_maha_low` (None in fixed mode), and
  `mahalanobis_flagged` covers both tails. Behaviour change: a batch that shrinks now alarms.
- Tier 2's bootstrap runs in chunks: memory no longer grows with reference size × `n_bootstrap` (about 0.64 GB at
  20,000 reference tiles). Results are identical.
- Tier 2 logs a warning when it falls back to per-dimension variances (half-reference size ≤ dimensions + 1).
- `Tier1Monitor.save` writes the settings and the fitted reference to `.npz`; the new `Tier1Monitor.load` restores a
  monitor that scores identically. The old JSON file held no reference and could not be loaded.
- `DeltaGap` reports the sample standard deviation across seeds (ddof = 1; NaN for one seed), not the population one.
- `bonferroni_correct`: docstring and return type now say it returns a decision per p-value.

### Added
- `wsidrift score --reference-groups / --deployment-groups`: one cluster id per row.
- `groups` through `MonitorPipeline.fit/score` and `ValidityMonitor.score`, to both tiers (the features and
  embeddings must then have the same rows). The CLI passes its groups through `ValidityMonitor`.
- `experiments/`: one script per synthetic number in this file and the README, with fixed seeds and settings (see
  `experiments/README.md`).
- Tags `v0.1.0` and `v0.1.1` at the commits whose source matches the PyPI uploads; README table of which commit
  first reported each number; pinned test environment, CI workflow and `CITATION.cff`.

### Fixed (earlier)
- **A NaN read as drift.** In 0.1.1, one NaN feature gave Tier 1 a NaN statistic; every comparison with NaN is false, so
  no permuted value exceeded it and the p-value came out as the smallest possible. A failed slide looked like the
  strongest signal there is. Tier 2 failed the other way: a NaN mean distance never flags, so the AND rule stayed silent
  even on a clear shift. (In 0.1.0, with fixed thresholds, a NaN could never alarm.) Tier 1 and Tier 2 now refuse NaN or
  infinite input and name the rows (`wsidrift.guards`). They stop rather than drop them, because a run of failed slides
  may be what needs attention.

### Added
- `groups` (cluster id per sample, e.g. slide or patient) for `Tier1Monitor.fit/score` and
  `Tier2Monitor.fit/score`. Tiles of one slide are correlated; tile-level permutation and bootstrap
  treat them as independent and false-alarm far above `alpha`. With groups, Tier 1 permutes whole
  clusters, and Tier 2 cross-fits by cluster and bootstraps its batch threshold over clusters.
  Simulation with strong slide effects and no real shift, alpha = 0.10 (200 deployments, 40 reference
  slides): Tier 1 false alarms 100% tile-level vs 6% cluster-level; Tier 2 64% vs 6% (two-sided; 52% vs 11% with
  the one-sided rule first measured).
  Calls without `groups` behave as before.
  Real-data check (CAMELYON17 training slides split into random halves, no shift, 40 splits, nominal 10%):
  Tier 1 on pixel statistics 82% tile-level vs 5% with slide groups; on DenseNet-121 features 100% vs 2%
  (stainrob-benchmark `scripts/null_check_tile_vs_slide.py`).

## 0.1.1: pre-alpha

### Fixed
- `MonitorPipeline` crashed on every call: it passed argument names the monitors don't accept and used a `ValidityMonitor` API that doesn't exist. Rebuilt on the current classes.
- Energy score flagged the wrong tail. Out-of-distribution inputs have **higher** energy (Liu et al. 2020); the flag now fires when batch energy exceeds the threshold. A fixed `energy_threshold` now means "flag above".
- `wsidrift.norm.reinhard` had a syntax error, so `import wsidrift.norm` failed (also in 0.1.0).
- Macenko normalization estimated stain vectors from the wrong data (angles of the SVD basis
  vectors instead of the projected tissue pixels), giving arbitrary stain matrices. It now
  follows Macenko et al. (2009): pixel angles, SVD sign fix, 99th-percentile concentrations.
  On synthetic two-stain tiles it recovers the true H&E vectors (cosine > 0.99).
- Tests now import every module, so a broken module can't ship unnoticed.
- Tier 2 no longer invents all-zero logits when none are given. Energy is only used when reference logits were supplied at `fit()`, or when a fixed energy threshold is set.

### Changed
- **Thresholds are calibrated by default** at false-alarm rate `alpha` (default 0.05), replacing fixed guesses that false-alarmed on clean data:
  - Tier 1: permutation two-sample test on MMD² and Wasserstein, α/2 each. Results include `p_mmd` and `p_wass`.
  - Tier 2: out-of-sample (2-fold cross-fitted) reference Mahalanobis distances, and a bootstrap threshold per batch size that includes reference sampling error.
  - Fixed thresholds still work when passed explicitly. Tier 1 requires both or neither.
- `MonitorPipeline.fit/score` take Tier 1 features and, optionally, separate Tier 2 embeddings and logits.
- Wasserstein-1 for unequal batch sizes is now exact and vectorized (it was a per-feature Python loop).
- PyTorch is imported only by `Tier2Monitor.from_encoder`, not by the monitors themselves.
- Development status set to Pre-Alpha. README and architecture doc state what is and isn't implemented.

### Removed
- Unfinished or unused modules: `wsidrift.cyclegan` (stub), `wsidrift.data` (dataset loaders),
  `wsidrift.adapt` (DANN). None was used by the monitor or covered by tests; model training
  belongs in the research repository.
- Dependencies the monitor does not use (torchvision, pytorch-lightning, pandas, openslide,
  OpenCV, Pillow, omegaconf, tqdm). Core install is now numpy, scipy and scikit-learn;
  `pip install wsidrift[torch]` adds PyTorch for `Tier2Monitor.from_encoder`.

### Repository only (not in the package)
- `scripts/run_ablation.py` returned random AUCs and saved them as ΔG results. Removed.
- `scripts/monitor_dashboard.py` used the same broken API; rebuilt on `MonitorPipeline`. Its action text no longer claims a predicted ΔG or concept drift.

## 0.1.0

Initial upload.
