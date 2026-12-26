"""Paired bootstrap for the difference between two systems on the same questions."""

import numpy as np


def paired_bootstrap(a, b, samples=10_000, seed=0):
    """Mean of a - b with a 95% interval. a and b hold one score per question."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (samples, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"diff": float(diff.mean()), "low": float(low), "high": float(high)}
