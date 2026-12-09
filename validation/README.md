# Version test suites

Three separate test suites, one for each package version. They share no code, so each version can be checked alone and
its claims reproduced later without the others.

| Suite | Version | What it checks |
|---|---|---|
| [`v0_1_0/`](v0_1_0/README.md) | 0.1.0, 0.1.1, and `main` before 0.2 | Tier 1 and Tier 2 distribution monitors; the AND rule; what each release got wrong |
| [`v0_2_0/`](v0_2_0/README.md) | 0.2.0 | Slide-level monitors of the deployed model: outputs (S3), estimated performance (S4), per-slide flags (S7); the resampling rules |
| [`v0_3_0/`](v0_3_0/README.md) | 0.3.0 | Conformal and sequential monitors (S5, S6) on small baselines; Prescribe; the alarm line a laboratory sets (experimental) |

## Run

```bash
validation/run_all.sh            # builds one environment per version, runs its suite, writes validation/results/
```

Or one suite by hand, against whatever version is installed:

```bash
pip install "wsidrift==0.1.1" pytest
pytest validation/v0_1_0
```

A suite is skipped against the wrong version. `WSIDRIFT_ANY_VERSION=1` overrides that, which the 0.3.0 suite needs until
0.3.0 is tagged.

## What these prove, and what they do not

They run on **simulated data**, so they need no slides and run anywhere in about a minute. They show that the code does
what it claims, that the false-alarm promises hold, and that each stated limit is real.

**They say nothing about performance on pathology slides.** That evidence comes from the slide-level testbed in
`stainrob-benchmark` (`validation/` there, one driver per version on the same slides and the same grading).

Tests named `test_known_limit_*` assert a limit on purpose. If one starts failing, the method changed or the
documentation is wrong, and either way someone should look.

Known defects of old releases are `xfail(strict=True)`, so that record cannot go stale either.

## Latest results

See [`results/summary.md`](results/summary.md).
