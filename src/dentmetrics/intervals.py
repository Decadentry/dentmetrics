"""Confidence intervals for proportions and bootstrap helpers.

All functions are deterministic given a seed. Proportion intervals follow the
standard textbook definitions (Wilson score, Clopper-Pearson exact, Jeffreys,
Wald); see Brown, Cai & DasGupta (Statistical Science 2001) for a comparison.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = [
    "Interval",
    "proportion_ci",
    "wilson",
    "clopper_pearson",
    "jeffreys",
    "wald",
    "bootstrap_ci",
    "cluster_bootstrap_ci",
]


@dataclass(frozen=True)
class Interval:
    """A point estimate with a two-sided confidence interval."""

    estimate: float
    lower: float
    upper: float
    level: float = 0.95
    method: str = ""

    def as_dict(self) -> dict:
        return {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "level": self.level,
            "method": self.method,
        }

    def __str__(self) -> str:  # pragma: no cover - formatting only
        return f"{self.estimate:.3f} ({self.lower:.3f} to {self.upper:.3f})"


def _check(k: int, n: int, level: float) -> None:
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")


def wilson(k: int, n: int, level: float = 0.95) -> Interval:
    """Wilson score interval for k successes in n trials."""
    _check(k, n, level)
    if n == 0:
        return Interval(float("nan"), 0.0, 1.0, level, "wilson")
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    if k == 0:
        lo = 0.0
    if k == n:
        hi = 1.0
    return Interval(p, float(lo), float(hi), level, "wilson")


def clopper_pearson(k: int, n: int, level: float = 0.95) -> Interval:
    """Exact (Clopper-Pearson) interval."""
    _check(k, n, level)
    if n == 0:
        return Interval(float("nan"), 0.0, 1.0, level, "clopper-pearson")
    a = 1 - level
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return Interval(k / n, float(lo), float(hi), level, "clopper-pearson")


def jeffreys(k: int, n: int, level: float = 0.95) -> Interval:
    """Jeffreys (Beta(1/2, 1/2) prior) equal-tailed interval, with the Brown-Cai-DasGupta (2001) boundary
    modification: lower bound 0 when k = 0 and upper bound 1 when k = n."""
    _check(k, n, level)
    if n == 0:
        return Interval(float("nan"), 0.0, 1.0, level, "jeffreys")
    a = 1 - level
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k + 0.5, n - k + 0.5)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 0.5, n - k + 0.5)
    return Interval(k / n, float(lo), float(hi), level, "jeffreys")


def wald(k: int, n: int, level: float = 0.95) -> Interval:
    """Wald interval (included for comparison only; poor coverage near 0 or 1)."""
    _check(k, n, level)
    if n == 0:
        return Interval(float("nan"), 0.0, 1.0, level, "wald")
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    half = z * np.sqrt(p * (1 - p) / n)
    return Interval(p, float(max(0.0, p - half)), float(min(1.0, p + half)), level, "wald")


_METHODS: dict[str, Callable[[int, int, float], Interval]] = {
    "wilson": wilson,
    "clopper-pearson": clopper_pearson,
    "exact": clopper_pearson,
    "jeffreys": jeffreys,
    "wald": wald,
}


def proportion_ci(k: int, n: int, level: float = 0.95, method: str = "wilson") -> Interval:
    """Interval for a binomial proportion using the named method."""
    try:
        fn = _METHODS[method.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(_METHODS)}") from exc
    return fn(int(k), int(n), level)


def bootstrap_ci(
    statistic: Callable[[np.ndarray], float],
    data: Sequence | np.ndarray,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap over rows of ``data`` (first axis)."""
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    arr = np.asarray(data)
    n = arr.shape[0]
    if n == 0:
        raise ValueError("empty data")
    rng = np.random.default_rng(seed)
    est = float(statistic(arr))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = statistic(arr[rng.integers(0, n, n)])
    finite = np.isfinite(vals)
    dropped = int((~finite).sum())
    vals = vals[finite]
    a = (1 - level) / 2
    lo, hi = (np.quantile(vals, [a, 1 - a]) if vals.size else (np.nan, np.nan))
    method = "percentile bootstrap" + (f" ({dropped} of {n_boot} replicates undefined and dropped)" if dropped else "")
    return Interval(est, float(lo), float(hi), level, method)


def cluster_bootstrap_ci(
    statistic: Callable[[np.ndarray], float],
    data: np.ndarray,
    clusters: Sequence,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap that resamples whole clusters (e.g. patients with several teeth)."""
    arr = np.asarray(data)
    cl = np.asarray(clusters)
    if cl.shape[0] != arr.shape[0]:
        raise ValueError("clusters must have one entry per row of data")
    ids, inverse = np.unique(cl, return_inverse=True)
    groups = [np.flatnonzero(inverse == g) for g in range(ids.size)]
    rng = np.random.default_rng(seed)
    est = float(statistic(arr))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, ids.size, ids.size)
        idx = np.concatenate([groups[g] for g in pick])
        vals[b] = statistic(arr[idx])
    finite = np.isfinite(vals)
    dropped = int((~finite).sum())
    vals = vals[finite]
    a = (1 - level) / 2
    lo, hi = (np.quantile(vals, [a, 1 - a]) if vals.size else (np.nan, np.nan))
    method = "cluster bootstrap" + (f" ({dropped} of {n_boot} replicates undefined and dropped)" if dropped else "")
    return Interval(est, float(lo), float(hi), level, method)
