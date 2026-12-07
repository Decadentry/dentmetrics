"""Threshold-free and probabilistic metrics: AUROC, AUPRC (average precision), Brier score, ECE."""

from __future__ import annotations

import numpy as np
from scipy import stats

from .intervals import Interval

__all__ = [
    "auroc",
    "auroc_delong",
    "average_precision",
    "auprc_ci",
    "roc_curve",
    "pr_curve",
    "brier",
    "expected_calibration_error",
    "calibration_intercept_slope",
]


def _validate(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    y_raw = np.asarray(y_true, dtype=float).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y_raw.shape != s.shape:
        raise ValueError("y_true and scores must have the same length")
    if not np.all(np.isin(y_raw, (0.0, 1.0))):
        raise ValueError("y_true must be binary 0/1")
    y = y_raw.astype(int)
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    return y, s


def auroc(y_true, scores) -> float:
    """Area under the ROC curve (Mann-Whitney form; ties count 1/2)."""
    y, s = _validate(y_true, scores)
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_delong(y_true, scores, level: float = 0.95) -> Interval:
    """AUROC with the DeLong (1988) variance and a logit-transformed CI (stays inside (0, 1))."""
    y, s = _validate(y_true, scores)
    pos, neg = s[y == 1], s[y == 0]
    m, n = pos.size, neg.size
    if m < 2 or n < 2:
        return Interval(auroc(y, s), float("nan"), float("nan"), level, "delong")
    # placement values via midranks
    all_r = stats.rankdata(np.r_[pos, neg])
    pos_r, neg_r = stats.rankdata(pos), stats.rankdata(neg)
    v10 = (all_r[:m] - pos_r) / n  # for each positive: fraction of negatives below
    v01 = 1 - (all_r[m:] - neg_r) / m  # for each negative: fraction of positives above
    auc = float(v10.mean())
    var = v10.var(ddof=1) / m + v01.var(ddof=1) / n
    z = stats.norm.ppf(0.5 + level / 2)
    if auc in (0.0, 1.0) or var <= 0:
        # perfect (or perfectly inverted) separation: the DeLong variance is zero and no CI is estimable
        return Interval(auc, float("nan"), float("nan"), level, "delong (not estimable: complete separation)")
    lg = np.log(auc / (1 - auc))
    se_lg = np.sqrt(var) / (auc * (1 - auc))
    lo, hi = lg - z * se_lg, lg + z * se_lg
    return Interval(auc, float(1 / (1 + np.exp(-lo))), float(1 / (1 + np.exp(-hi))), level, "delong (logit)")


def roc_curve(y_true, scores) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """False-positive rate, true-positive rate and thresholds (descending)."""
    y, s = _validate(y_true, scores)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), y.size - 1]
    tps = np.cumsum(y)[distinct]
    fps = (distinct + 1) - tps
    tpr = np.r_[0, tps] / max(y.sum(), 1)
    fpr = np.r_[0, fps] / max((1 - y).sum(), 1)
    return fpr, tpr, np.r_[np.inf, s[distinct]]


def pr_curve(y_true, scores) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and thresholds (descending scores)."""
    y, s = _validate(y_true, scores)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), y.size - 1]
    tps = np.cumsum(y)[distinct]
    pp = distinct + 1
    precision = tps / pp
    recall = tps / max(y.sum(), 1)
    return precision, recall, s[distinct]


def average_precision(y_true, scores) -> float:
    """Average precision: sum over thresholds of (R_k - R_{k-1}) * P_k (step AUPRC, no interpolation)."""
    y, _ = _validate(y_true, scores)
    if y.sum() == 0:
        return float("nan")
    p, r, _ = pr_curve(y_true, scores)
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


def auprc_ci(y_true, scores, level: float = 0.95, n_boot: int = 2000, seed: int = 0) -> Interval:
    """Average precision with a stratified percentile bootstrap CI."""
    y, s = _validate(y_true, scores)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    est = average_precision(y, s)
    if pos.size == 0 or neg.size == 0:
        return Interval(est, float("nan"), float("nan"), level, "stratified bootstrap")
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.r_[rng.choice(pos, pos.size), rng.choice(neg, neg.size)]
        vals[b] = average_precision(y[idx], s[idx])
    a = (1 - level) / 2
    lo, hi = np.quantile(vals, [a, 1 - a])
    return Interval(est, float(lo), float(hi), level, "stratified bootstrap")


def brier(y_true, prob) -> float:
    y, p = _validate(y_true, prob)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be in [0, 1]")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    """ECE with equal-width bins (weighted mean |observed - predicted|)."""
    y, p = _validate(y_true, prob)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be in [0, 1]")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def calibration_intercept_slope(y_true, prob) -> dict[str, float]:
    """Logistic recalibration: slope (logit p as only covariate) and calibration-in-the-large (offset)."""
    y, p = _validate(y_true, prob)
    eps = 1e-6
    lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))

    def fit(x: np.ndarray | None, offset: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(lp)] + ([x] if x is not None else [])
        X = np.c_[tuple(cols)]
        beta = np.zeros(X.shape[1])
        for _ in range(100):
            eta = X @ beta + offset
            mu = 1 / (1 + np.exp(-eta))
            W = mu * (1 - mu) + 1e-12
            grad = X.T @ (y - mu)
            H = X.T @ (X * W[:, None])
            step = np.linalg.solve(H, grad)
            beta += step
            if np.max(np.abs(step)) < 1e-10:
                break
        return beta

    slope_fit = fit(lp, np.zeros_like(lp))
    citl = fit(None, lp)
    return {"slope": float(slope_fit[1]), "intercept_in_the_large": float(citl[0])}
