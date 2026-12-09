# Checking a batch of slides

For a laboratory running a pathology AI model. **Not validated for clinical decisions.** It is research software, and the
evidence on real slides is still being gathered.

## What it answers

*Has this batch of slides moved far enough from your validated baseline that the model may not be accurate on it?*

| Stage | Question | What you get |
|---|---|---|
| **Detect** | Have the model's outputs moved? Has its accuracy probably fallen? | An alert or no signal, at a false-alarm rate you set |
| **Describe** | Which slides? What kind of change? | Slides the model is unusually unsure about; if you supply image statistics, how far they moved and the nearest kind of simulated damage, which is a suggestion and not a finding |
| **Prescribe** | What could you do? | Options, and what each one assumes |

**It needs no labels, and it refuses a file that has them.** The study that tests this method uses known answers to grade
it. You do not need any.

## What you need

Two CSV files, with columns `slide_id`, `case_id`, `prob`:

- **Baseline:** the model's probability on slides you have validated, with no diagnoses. A few dozen cases is the realistic minimum, and more is better
- **Batch:** the same for the slides you want to check

`case_id` matters. Slides of one case move together, so they are tested together.

**A slide with no usable score stops the check, and the message names it.** That means an empty cell, NaN, or a value
outside 0 to 1, which usually means logits or percentages. A failed slide is not evidence of drift, so it is not counted
as drift, and it is not quietly dropped either. Find out why it failed, then rerun without it.

## Run

```bash
pip install wsidrift
wsidrift check --baseline baseline.csv --batch batch.csv --threshold 0.5 --html report.html
```

Use your model's actual operating threshold. `--baseline-prevalence`, from the model's developer, adds one more option;
give it as a proportion (0.3, not 30).

**Which monitors.** You choose which monitors can raise the alert: `--monitors S3` (the model's outputs moved),
`--monitors S4` (its estimated accuracy fell) or `--monitors S3,S4`. If you choose none, the default runs, S3 at its
nominal line, and the report says so and names the evidence behind it (on synthetic damage applied to real TCGA
slides, unpublished: 57.3% of harmful batches detected, 3.0% (2.9% compared exactly) of harmless batches alarmed, at
alpha 0.05 on batches of 47 cases, about 50 slides; other settings give other rates). The more monitors you
choose, the stricter each one's own threshold, so that the overall false-alarm rate stays where you set it.

**If the check refuses to run.** With too few cases or too few permutations, a test could never reach its threshold,
and it would report "no signal" whatever the data. The check refuses instead and says what is short: more cases on
each side, more permutations (`--permutations`), or fewer monitors. It also refuses settings it cannot use: an alpha
that is not between 0 and 1, a threshold that is not a probability, or a number of permutations that is not a
positive whole number.

## How to read it

**Alert.** Worth a labelled check on a sample before relying on this batch. Look at the case mix first: fewer tumours, or
more small metastases, move these numbers with nothing wrong with the model or the images.

**No signal.** No evidence that the outputs have moved. *This does not show the model is right.*

## What it cannot see

- **A model that has become confidently wrong.** Everything here is built on the model's own outputs, so a shift that makes it confidently wrong looks like nothing happened. In our CAMELYON17 rehearsal (unpublished), about three-quarters of the model's errors were not flagged as uncertain
- **The cause.** It can tell you the outputs moved. It cannot tell a harder case mix from a staining problem
- **Which fix is right.** Resetting the cut-off and adjusting for prevalence assume opposite things about what changed. The report shows both and says so
- **What kind of change it is, on real slides.** Naming the nearest kind of damage worked on simulated damage (92%, with a sibling dose of the same kind among the templates, in our CAMELYON17 rehearsal, unpublished). But in that rehearsal, on batches with no change at all, it named a kind of damage 17 times out of 25 at the default floor, with similarity up to 0.94, higher than at any real hospital. So a name is not a finding. How far the image statistics moved did separate most hospitals from no change, so it can suggest that the images moved, not what moved them
- **Whether a reset is helping.** Resetting the cut-off follows whatever moved the positive rate, whatever the cause. In our CAMELYON17 rehearsal on real slides (unpublished), it recovered part of a real loss at one hospital (sensitivity +0.09, specificity −0.05), but only because the direction happened to be right. It cost 0.09 to 0.19 of sensitivity at two hospitals where a changed case mix had raised the positive rate. Adjusting for prevalence made the first hospital worse: it estimated 0.18 against a true 0.38. Check any fix on cases with known answers before you rely on it

No label-free method can estimate accuracy in general (Garg et al., ICLR 2022), so these limits are inherent.

## Where it fits

It does not replace your laboratory's verification of accuracy. It tells you when a verification is worth doing between
scheduled ones. Whether a regulator would accept it for any purpose is untested.

## Setting your own alarm line (experimental)

`wsidrift check` needs no labels. A second, experimental route does: a laboratory applies graded synthetic damage to its
own labelled verification slides, sets the alarm line of the appearance monitor from what the damage did to its model,
and gets a verdict on whether the monitor is good enough to use there. Once set, the line runs without labels. It has
not been tested on an independent task, and no synthetic damage can stand in for differences between hospitals. It
needs at least three times the batch size in verification slides, and 10 patients with a positive slide and 10 with
negative slides only. Near that minimum, expect the line to false-alarm on new batches a few points above its 10%
cap: 14.9% when set from three times the batch size, in a simulation with no damage. See "Alarm lines a laboratory
sets" and the limitations in the [README](../README.md).
