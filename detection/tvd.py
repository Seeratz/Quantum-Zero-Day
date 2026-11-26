"""TVD detector, calibration and statistics (pure NumPy)."""
import math

import numpy as np


def tvd(p, q):
    """Total variation distance between distributions (rows allowed): 0.5 * sum |p - q|."""
    return 0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum(axis=-1)


def sample_batches(rng, dist, shots, n_batches):
    """n_batches independent runs of `shots` shots -> empirical distributions, shape (n_batches, 16)."""
    return rng.multinomial(shots, dist, size=n_batches) / shots


class TVDDetector:
    """
    Calibrate on noise-only batches:
      half A -> reference distribution (pooled)
      half B -> TVD of each batch to the reference; threshold = (1 - target_fpr) quantile
    A new batch is flagged as 'attacked' if its TVD to the reference is above the threshold.
    """

    def __init__(self, target_fpr=0.05):
        self.target_fpr = target_fpr

    def calibrate(self, batches):
        half = len(batches) // 2
        self.reference = batches[:half].mean(axis=0)
        self.calib_tvds = tvd(batches[half:], self.reference)
        self.threshold = float(np.quantile(self.calib_tvds, 1 - self.target_fpr))
        return self

    def scores(self, batches):
        return tvd(batches, self.reference)

    def flags(self, batches):
        return self.scores(batches) > self.threshold


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(flags):
    """(rate, ci_low, ci_high, k, n) for a boolean array."""
    k, n = int(np.sum(flags)), len(flags)
    lo, hi = wilson(k, n)
    return k / n, lo, hi, k, n
