"""S5 (sequential decision layer, 0.3.0): accumulate evidence day by day instead of needing one large batch.

``CusumMonitor`` watches one label-free number per unit (e.g. a patient's mean model confidence, the S4 quantity) for a
downward shift. Values are standardised with the baseline units' mean and SD; the one-sided CUSUM
S_t = max(0, S_{t−1} + (μ0 − x_t)/σ0 − k) alarms when S_t > h. ``calibrate`` chooses h by simulating streams
resampled from the baseline units (no labels, no target data) so that the probability of any alarm within a horizon
of null units stays at or below ``alpha``, the laboratory's chosen false-alarm budget.
"""

from __future__ import annotations

import numpy as np

from .guards import finite, finite_value


class CusumMonitor:
    def __init__(self, k: float = 0.5, h: float | None = None):
        self.k, self.h = k, h

    def fit(self, baseline_values: np.ndarray) -> "CusumMonitor":
        """Refuses (ValueError) fewer than 2 baseline values or values that never vary: the standard deviation the
        CUSUM is scaled by would be undefined or zero, and the monitor could never alarm, or would alarm on anything."""
        b = finite(baseline_values, "baseline values")
        if len(b) < 2:
            raise ValueError(f"CUSUM needs at least 2 baseline values to estimate their spread; {len(b)} given")
        if np.ptp(b) == 0:
            raise ValueError("CUSUM baseline values are all equal: their spread is zero, so no change can be scaled")
        self.mu0, self.sd0 = float(b.mean()), float(b.std(ddof=1) + 1e-12)
        self._b = b
        self.reset()
        return self

    def reset(self) -> None:
        self.s, self.alarmed, self.n = 0.0, False, 0

    def _path(self, values: np.ndarray) -> np.ndarray:
        s, out = 0.0, np.empty(len(values))
        for i, x in enumerate(values):
            s = max(0.0, s + (self.mu0 - x) / self.sd0 - self.k)
            out[i] = s
        return out

    def calibrate(self, horizon: int, alpha: float = 0.05, n_sim: int = 2000, seed: int = 0) -> float:
        """h such that P(any alarm within ``horizon`` null units) ≤ α, by resampling baseline units."""
        rng = np.random.default_rng(seed)
        peaks = np.array([self._path(rng.choice(self._b, horizon, replace=True)).max() for _ in range(n_sim)])
        self.h = float(np.quantile(peaks, 1 - alpha))
        return self.h

    def calibrate_bootstrap(self, horizon: int, alpha: float = 0.05, n_sim: int = 2000, seed: int = 0) -> float:
        """h with the reference's own uncertainty propagated: each simulated null stream re-estimates μ0 and σ0 from a
        resampled pseudo-baseline (same size as the baseline) and draws its units from an independent resample.
        ``calibrate`` treats the baseline mean and SD as known, which is too permissive for a small baseline."""
        rng = np.random.default_rng(seed)
        n = len(self._b)
        peaks = np.empty(n_sim)
        for i in range(n_sim):
            ref = rng.choice(self._b, n, replace=True)
            mu, sd = ref.mean(), ref.std(ddof=1) + 1e-12
            s, peak = 0.0, 0.0
            for x in rng.choice(self._b, horizon, replace=True):
                s = max(0.0, s + (mu - x) / sd - self.k)
                peak = max(peak, s)
            peaks[i] = peak
        self.h = float(np.quantile(peaks, 1 - alpha))
        return self.h

    def update(self, value: float) -> float:
        if self.h is None:
            raise RuntimeError("set h or call calibrate() first")
        value = finite_value(value, "value")
        self.s = max(0.0, self.s + (self.mu0 - value) / self.sd0 - self.k)
        self.n += 1
        self.alarmed = self.alarmed or self.s > self.h
        return self.s


class FlagRateMonitor:
    """S5b: is the share of flagged slides rising? An anytime-valid test of H0: flag rate ≤ ``rate0``.

    Each slide contributes x_t = 1 if flagged (e.g. by S7) else 0. The betting martingale
    M_t = Π (1 + λ (x_t − rate0)) has expectation at most 1 under H0, so alarming when M_t ≥ 1/α keeps the chance of
    any false alarm, ever, at or below α (Ville's inequality; Podkopaev & Ramdas 2022 and Waudby-Smith & Ramdas 2023 for
    betting tests). λ ∈ (0, 1/rate0) sets how fast evidence accrues. Exact only if flags are independent under H0; set
    ``rate0`` above the flag rate expected with no change (e.g. α_flag plus a tolerance) to absorb mild dependence.
    """

    def __init__(self, rate0: float = 0.10, lam: float = 0.5, alpha: float = 0.05):
        if not 0 < lam < 1 / rate0:
            raise ValueError("lam must lie in (0, 1/rate0)")
        self.rate0, self.lam, self.alpha = rate0, lam, alpha
        self.reset()

    def reset(self) -> None:
        self.log_value, self.alarmed, self.n = 0.0, False, 0

    @property
    def value(self) -> float:
        return float(np.exp(self.log_value))

    def update(self, flagged: float) -> float:
        x = finite_value(flagged, "flag")
        if x not in (0.0, 1.0):
            raise ValueError("a flag is 0 or 1")
        self.log_value += float(np.log1p(self.lam * (x - self.rate0)))
        self.n += 1
        self.alarmed = self.alarmed or self.log_value >= np.log(1 / self.alpha)
        return self.value
