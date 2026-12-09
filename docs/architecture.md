# wsidrift Architecture

## Overview

wsidrift is a label-free, model-agnostic validity monitor for deployed computational
pathology pipelines. It sits between image ingestion and the downstream diagnostic model,
flagging when the current batch of slides may lie outside the reference it was validated on.

> **Status (pre-alpha, 0.3.0):** the Tier 1 and Tier 2 monitors and the conjunction rule are
> implemented and tested on synthetic data; Tier 1 has also been checked on real WSI tiles with no shift;
> with slide groups it stayed within its nominal false-alarm rate. 0.3.0 adds slide-level monitors of the
> deployed model's outputs, the laboratory check, label-free fixes and, as an experiment, alarm lines a
> laboratory sets and qualifies on its own slides (see the README for what each has and has not been tested on).
> Detection of real, harmful shifts has not yet been demonstrated.
> The divergence-ΔG relationship is not implemented. Model training (E1 to E9) lives in the
> [stainrob-benchmark](https://github.com/athakur569/stainrob-benchmark) research repository, not in this package.

## Module Map

```
wsidrift/
├── monitor/          # Core validity signal
│   ├── divergence.py     Tier 1: MMD² + Wasserstein
│   ├── embedding.py      Tier 2: Mahalanobis + energy score
│   ├── validity_score.py Conjunction rule → validity flag
│   └── pipeline.py       Unified entry point
├── norm/             # Stain normalization (E2, E3, E9)
│   ├── macenko.py        SVD stain vector estimation
│   └── reinhard.py       Lab channel mean/std transfer
├── eval/             # Evaluation
│   ├── delta_gap.py      ΔG multi-seed computation
│   └── stats.py          Paired t-test, Wilcoxon, Bonferroni
├── output.py         # S3: has the distribution of the model's probabilities moved?
├── performance.py    # S4: label-free accuracy, sensitivity and specificity estimates
├── sequential.py     # S5, S5b: CUSUM and flagged-slide-rate monitors for a stream
├── conformal.py      # S6: conformal prediction sets and exchangeability martingales
├── slide_flags.py    # S7: per-slide conformal flags
├── shadow.py         # S9: disagreement with a shadow model (after Detectron)
├── clusters.py       # Exact cluster permutation test and cluster bootstrap
├── describe.py       # Nearest kind of simulated damage (a suggestion, not a finding)
├── prescribe.py      # Label-free fixes: cut-off reset, prevalence, re-standardisation
├── report.py         # wsidrift check: one page of detect, describe, prescribe
├── defaults.py       # The default monitor and its versioned evidence table (evidence/default_monitor.json)
├── alarm.py          # Alarm lines a laboratory sets, and local qualification (experimental)
├── ladder.py         # The damage ladder used to qualify a line
├── guards.py         # Refuses NaN, infinite and out-of-range input, naming the slides
├── _exact.py         # Compares a drop, rate or interval end with its bound exactly
└── cli.py            # wsidrift score and wsidrift check
```

## The Tiered Monitor

### Tier 1: Input Divergence
Covariate-shift detection in feature space. Requires no model access.
- **MMD²** (Maximum Mean Discrepancy, RBF kernel, median bandwidth; unbiased estimator)
- **Wasserstein-1** (per-feature marginal, exact for unequal batch sizes, averaged)
- **Flag:** permutation two-sample test on both statistics at false-alarm rate α,
  split α/2 per statistic (Bonferroni). Fixed thresholds are available as an override.

### Tier 2: Model Response
Detects when the encoder's internal representation of deployment data departs
from reference behavior. Requires encoder embeddings and optionally logits.
- **Mahalanobis distance** (precision matrix estimated from reference; diagonal when n ≤ d+1)
- **Energy score** (E = −T log Σexp(logits/T); Liu et al. NeurIPS 2020). Higher energy
  means more out-of-distribution. Used only when reference logits are supplied at fit time.
- **Flag:** reference distances are computed out-of-sample with two half-data models
  (2-fold cross-fitting), and deployment samples are scored with the same two models. A
  batch of size m is compared with the bootstrap distribution of the difference between a
  size-m batch mean and the reference mean, so reference sampling error is included. The
  Mahalanobis check is two-sided (α/2 per tail): it flags a batch that sits unusually far
  from the reference and one that is unusually concentrated near its centre (blank, blurred
  or near-duplicate tiles), which an upper-only rule could never flag. The energy check is
  upper-only.

### Conjunction Rule
Flags "likely invalid" when Tier 1 AND Tier 2 both flag. Requiring both lowers the
false-alarm rate, at the cost of missing shifts that only one tier detects.
`require_both=False` switches to an OR rule.

## Development vs Deployment

| Stage | Signal | Labels needed |
|---|---|---|
| Development | ΔG (observed outcome) | Yes |
| Deployment | Predicted ΔG (Tier 1 + Tier 2) | No |

The divergence-ΔG relationship is to be learned during development on TCGA/CAMELYON17
(not yet implemented). At deployment, only the label-free half runs.

## E1-E9 Ablation

The nine stain-handling conditions are trained and evaluated in the
[stainrob-benchmark](https://github.com/athakur569/stainrob-benchmark) research repository. wsidrift provides the label-free monitor those runs are scored with.
