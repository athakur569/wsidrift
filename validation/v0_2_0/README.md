# Suite for 0.2.0

## What 0.2.0 claims

Watch the deployed model at the level of the slide, without labels.
- **S3:** has the distribution of the model's outputs moved from the baseline?
- **S4:** has accuracy probably fallen? Average confidence, thresholded confidence, soft sensitivity and specificity.
- **S7:** is this one slide unlike the baseline? A conformal per-slide flag a pathologist can act on.

## What is tested

| Test file | Checks |
|---|---|
| `test_v020_permutation.py` | The test's exactness; **rule 1**, permute the unit the batches were assembled from (correlated clusters, and P1e's hospital blocks with its control); **rule 2**, a projection fitted on one batch breaks the test |
| `test_v020_detect.py` | S3 and S4 hold alpha and detect a less certain model; S4's estimates match truth when calibrated, at any operating threshold; the `min_drop` gate |
| `test_v020_input_guard.py` | A NaN or infinite value stops S1, Tier 2, S3, S4 and S7 instead of reading as drift; a logit is not accepted as a probability |
| `test_v020_labelfree_and_flags.py` | No public function takes a label; S7's flag-rate promise; the in-sample trap; error enrichment; appearance flags that say nothing about error |

## Known limits, tested as limits

- **S3 alarms on a changed case mix.** Fewer tumour cases move the outputs, and it cannot tell why
- **S4 is blind to confident errors.** Every estimate built on the model's own confidence stays put when the model is confidently wrong. This is the silent failure, and no output monitor can see it
- **A harder case mix lowers true sensitivity with no image change, and the estimate under-reports it.** The
  probabilities are calibrated on the reference mix, so hard positives that score like negatives count as negatives.
  In the CAMELYON17 rehearsal soft sensitivity moved 0.03 against a true drop of 0.12 and never alarmed (unpublished).
  It is silent on the cause as well
- **Appearance flags do not concentrate errors.** In simulation, and on real slides in the rehearsal's second round
- All S4 estimates assume the probabilities are calibrated. Calibrating them is the model developer's job, done once before shipping

Any label-free accuracy estimate must fail on some shifts (Garg et al., ICLR 2022), so these limits are not bugs to fix.
