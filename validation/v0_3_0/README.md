# Suite for 0.3.0

## What 0.3.0 claims

Accumulate evidence over time on a small baseline, with guarantees where stated, then say what to do.
- **S5:** a one-sided CUSUM on a per-unit number, with a threshold that carries the baseline's own uncertainty
- **S6:** conformal prediction-set monitoring, and conformal test martingales
- **Prescribe:** fixes that need no labels to apply: reset the cut-off by quantile matching, re-estimate prevalence by EM, re-standardise features
- **Report:** `wsidrift check`, one page, detect, describe and prescribe. See `docs/lab_guide.md`
- **Alarm line (experimental):** a laboratory sets Tier 1's line from its own labelled verification slides and a damage ladder, qualifies it, then uses it without labels

## What is tested

| Test file | Checks |
|---|---|
| `test_v030_conformal.py` | Prediction-set coverage; p-value uniformity with ties; the online martingale's guarantee on a small baseline; detection after onset |
| `test_v030_sequential.py` | One-sidedness and reset; the false-alarm budget with large and small baselines; plain against bootstrap calibration; detection delay |
| `test_v030_prescribe.py` | Each fix on the situation it assumes and on the one that breaks it; no public function takes a label |
| `test_v030_input_guard.py` | Streams, fixes, Describe and the report refuse a failed slide; a refused stream unit leaves the monitor's state unchanged; `wsidrift check` names the slide |
| `test_v030_report.py` | The lab-facing `wsidrift check`: the overall false-alarm rate across all its tests; refuses a file with a label column; a clean report says it does not show the model is right; an alert states what each fix assumes; Describe names the nearest simulated damage and declines when nothing fits |
| `test_v030_alarm.py` | The line meets the 10% cap on the batches that set it; a clear ladder qualifies and the line then runs without labels and refuses another encoder; verification slides must be new to the model; a drop exactly on a bound is on it |
| `test_v030_refusals.py` | A check that could never alarm stops instead of saying no signal; the default monitor is named and a laboratory's choice replaces it; a verification set no larger than its batches is refused; a line is used only on batches of the size that set it |

## Known limits, tested as limits

- **The fixed-reference martingale and plain CUSUM calibration overspend their false-alarm budget on a small baseline.** Use `OnlineConformalMartingale` and `calibrate_bootstrap`
- **Quantile matching manufactures positives when the case mix really changed**
- **EM reads an image-driven score shift as a change in prevalence**
- **Describe names a kind of damage when nothing changed.** The floor does not prevent it; read the magnitude first (in the CAMELYON17 rehearsal, unpublished, it named one on 17 of 25 batches with no change)
- **Conformal quantiles need enough calibration points.** Below (1 - alpha)/alpha points the quantile does not exist, so the function refuses
- **The 10% cap is an average over kinds of damage:** one harmless kind can false-alarm at 30% under a line that meets it
- **A kind of damage the line was not set on can false-alarm far above the cap,** here over 50% for a harmless kind that moves the features as much as harmful damage does

The first two fixes assume opposite things about what changed, so choosing between them needs the Describe stage.
