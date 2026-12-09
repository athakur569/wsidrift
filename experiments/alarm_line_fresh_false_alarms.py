"""How often a laboratory-set line false-alarms on new batches, by the size of the verification set that set it.

A laboratory sets S1's line from batches drawn from its own verification slides. When the set is small, those batches
share many slides, so the line fits that set more than the laboratory's future batches, and it false-alarms on new
batches more often than its cap. Settings: 16-dimensional standard Gaussian features, one slide per patient, no shift
and no damage (every batch is harmless, which isolates the line's calibration); each simulated laboratory has its own
reference of 200 slides (Tier 1, S1's MMD², ``batch_mmd2``) and a verification set of 2, 3, 4 or 8 times the batch
size of 50; the line is set by ``cap_line`` at the 10% cap on 80 batches of 50 slides drawn by patient from the set (4
families of 20, as qualification's default 20 resamples on its minimum of 4 harmless doses); it is then scored on 200
fresh batches of 50 new slides. 200 laboratories per size; seed 0. Prints the mean false-alarm rate on fresh batches
with its standard error over laboratories. A few minutes.

    python experiments/alarm_line_fresh_false_alarms.py
"""

import numpy as np

from wsidrift.alarm import batch_mmd2, cap_line
from wsidrift.monitor.divergence import Tier1Monitor

LABS, BATCH, DIM, REF, FAMILIES, RESAMPLES, FRESH, CAP = 200, 50, 16, 200, 4, 20, 200, 0.10


def lab(rng, multiple: int) -> float:
    ref = rng.standard_normal((REF, DIM))
    monitor = Tier1Monitor().fit(ref, groups=np.arange(REF))
    verification = rng.standard_normal((multiple * BATCH, DIM))
    scores = [batch_mmd2(monitor, verification[rng.choice(len(verification), BATCH, replace=False)])
              for _ in range(FAMILIES * RESAMPLES)]
    line = cap_line(np.array(scores), np.zeros(len(scores), bool), np.repeat(np.arange(FAMILIES), RESAMPLES), CAP)
    fresh = [batch_mmd2(monitor, rng.standard_normal((BATCH, DIM))) for _ in range(FRESH)]
    return float(np.mean(np.array(fresh) > line))


def main() -> None:
    rng = np.random.default_rng(0)
    for multiple in (2, 3, 4, 8):
        fa = np.array([lab(rng, multiple) for _ in range(LABS)])
        print(f"verification set {multiple} x the batch size ({multiple * BATCH} slides): false alarms on fresh "
              f"batches {fa.mean():.1%} (SE {fa.std(ddof=1) / np.sqrt(LABS):.1%}) against the {CAP:.0%} cap; "
              f"laboratories above the cap {np.mean(fa > CAP):.0%}")


if __name__ == "__main__":
    main()
