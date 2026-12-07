"""Binary confusion-matrix metrics with confidence intervals.

Sensitivity and recall are the same quantity (TP / (TP + FN)); precision and
positive predictive value (PPV) are the same quantity (TP / (TP + FP)). The
library uses one name per quantity and lists the synonyms in ``SYNONYMS`` so
that reports never present them as different metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .intervals import Interval, bootstrap_ci, cluster_bootstrap_ci, proportion_ci

__all__ = ["ConfusionMatrix", "SYNONYMS", "ppv_at_prevalence", "npv_at_prevalence"]

SYNONYMS: dict[str, list[str]] = {
    "sensitivity": ["recall", "true positive rate", "TPR", "hit rate"],
    "specificity": ["true negative rate", "TNR", "selectivity"],
    "ppv": ["precision", "positive predictive value"],
    "npv": ["negative predictive value"],
    "f1": ["F1 score", "F-measure", "Dice (for binary sets)"],
    "balanced_accuracy": ["mean of sensitivity and specificity"],
}

# metrics that are simple proportions k/n -> exact binomial-type intervals apply
_PROPORTIONS = {
    "sensitivity": ("tp", "pos"),
    "specificity": ("tn", "neg"),
    "ppv": ("tp", "pred_pos"),
    "npv": ("tn", "pred_neg"),
    "accuracy": ("correct", "n"),
    "prevalence": ("pos", "n"),
}


def _div(a: float, b: float) -> float:
    return a / b if b else float("nan")


@dataclass(frozen=True)
class ConfusionMatrix:
    """Counts of a binary test against a reference standard."""

    tp: int
    fp: int
    fn: int
    tn: int

    def __post_init__(self) -> None:
        for name in ("tp", "fp", "fn", "tn"):
            v = getattr(self, name)
            if int(v) != v or v < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {v!r}")

    # ---- construction -------------------------------------------------
    @classmethod
    def from_labels(cls, y_true, y_pred) -> ConfusionMatrix:
        t_raw, p_raw = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
        for name, arr in (("y_true", t_raw), ("y_pred", p_raw)):
            if arr.dtype != bool and not np.all(np.isin(arr.astype(float), (0.0, 1.0))):
                raise ValueError(f"{name} must be binary 0/1 or bool")
        t, p = t_raw.astype(bool), p_raw.astype(bool)
        if t.shape != p.shape:
            raise ValueError("y_true and y_pred must have the same length")
        return cls(int(np.sum(t & p)), int(np.sum(~t & p)), int(np.sum(t & ~p)), int(np.sum(~t & ~p)))

    @classmethod
    def from_rates(cls, sensitivity: float, specificity: float, n_pos: int, n_neg: int) -> ConfusionMatrix:
        """Nearest-integer matrix for given rates and group sizes (for worked examples)."""
        tp = int(round(sensitivity * n_pos))
        tn = int(round(specificity * n_neg))
        return cls(tp, n_neg - tn, n_pos - tp, tn)

    # ---- totals -------------------------------------------------------
    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def pos(self) -> int:
        return self.tp + self.fn

    @property
    def neg(self) -> int:
        return self.tn + self.fp

    @property
    def pred_pos(self) -> int:
        return self.tp + self.fp

    @property
    def pred_neg(self) -> int:
        return self.tn + self.fn

    @property
    def correct(self) -> int:
        return self.tp + self.tn

    # ---- metrics ------------------------------------------------------
    @property
    def sensitivity(self) -> float:
        return _div(self.tp, self.pos)

    recall = sensitivity

    @property
    def specificity(self) -> float:
        return _div(self.tn, self.neg)

    @property
    def ppv(self) -> float:
        return _div(self.tp, self.pred_pos)

    precision = ppv

    @property
    def npv(self) -> float:
        return _div(self.tn, self.pred_neg)

    @property
    def accuracy(self) -> float:
        return _div(self.correct, self.n)

    @property
    def prevalence(self) -> float:
        return _div(self.pos, self.n)

    @property
    def balanced_accuracy(self) -> float:
        return (self.sensitivity + self.specificity) / 2

    @property
    def f1(self) -> float:
        return _div(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def jaccard(self) -> float:
        """TP / (TP + FP + FN): IoU of the positive sets (equals F1 / (2 - F1))."""
        return _div(self.tp, self.tp + self.fp + self.fn)

    @property
    def mcc(self) -> float:
        den = math.sqrt(self.pred_pos * self.pred_neg * self.pos * self.neg)
        return _div(self.tp * self.tn - self.fp * self.fn, den) if den else float("nan")

    @property
    def youden(self) -> float:
        return self.sensitivity + self.specificity - 1

    @property
    def lr_pos(self) -> float:
        return _div(self.sensitivity, 1 - self.specificity)

    @property
    def lr_neg(self) -> float:
        return _div(1 - self.sensitivity, self.specificity)

    @property
    def dor(self) -> float:
        return _div(self.tp * self.tn, self.fp * self.fn)

    def metrics(self) -> dict[str, float]:
        names = [
            "prevalence", "sensitivity", "specificity", "ppv", "npv", "accuracy",
            "balanced_accuracy", "f1", "jaccard", "mcc", "youden", "lr_pos", "lr_neg", "dor",
        ]
        return {k: float(getattr(self, k)) for k in names}

    # ---- intervals ----------------------------------------------------
    def interval(self, metric: str, level: float = 0.95, method: str = "wilson",
                 n_boot: int = 2000, seed: int = 0) -> Interval:
        """CI for one metric. Proportions use ``method``; the rest a percentile bootstrap of cases."""
        if metric in _PROPORTIONS:
            k_attr, n_attr = _PROPORTIONS[metric]
            return proportion_ci(getattr(self, k_attr), getattr(self, n_attr), level, method)
        rows = self._rows()
        if rows.shape[0] == 0:
            return Interval(float("nan"), float("nan"), float("nan"), level, "bootstrap")
        return bootstrap_ci(lambda r: getattr(ConfusionMatrix.from_labels(r[:, 0], r[:, 1]), metric),
                            rows, n_boot=n_boot, level=level, seed=seed)

    def _rows(self) -> np.ndarray:
        t = np.r_[np.ones(self.tp + self.fn), np.zeros(self.fp + self.tn)]
        p = np.r_[np.ones(self.tp), np.zeros(self.fn), np.ones(self.fp), np.zeros(self.tn)]
        return np.c_[t, p]

    def report(self, level: float = 0.95, method: str = "wilson", n_boot: int = 2000, seed: int = 0) -> dict:
        """All metrics with CIs, as a plain dict (JSON-serialisable)."""
        out = {"counts": {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn, "n": self.n}}
        out["metrics"] = {}
        for k in ["prevalence", "sensitivity", "specificity", "ppv", "npv", "accuracy", "balanced_accuracy", "f1", "mcc"]:
            out["metrics"][k] = self.interval(k, level, method, n_boot, seed).as_dict()
        for k in ["youden", "lr_pos", "lr_neg", "dor", "jaccard"]:
            out["metrics"][k] = {"estimate": float(getattr(self, k))}
        return out


def ppv_at_prevalence(sensitivity: float, specificity: float, prevalence: float) -> float:
    """PPV by Bayes' theorem for a target prevalence."""
    num = sensitivity * prevalence
    return _div(num, num + (1 - specificity) * (1 - prevalence))


def npv_at_prevalence(sensitivity: float, specificity: float, prevalence: float) -> float:
    """NPV by Bayes' theorem for a target prevalence."""
    num = specificity * (1 - prevalence)
    return _div(num, num + (1 - sensitivity) * prevalence)


def clustered_interval(y_true, y_pred, clusters, metric: str, level: float = 0.95,
                       n_boot: int = 2000, seed: int = 0) -> Interval:
    """Cluster-bootstrap CI for a metric when units (teeth, sites) are nested in patients."""
    rows = np.c_[np.asarray(y_true, float), np.asarray(y_pred, float)]
    return cluster_bootstrap_ci(lambda r: getattr(ConfusionMatrix.from_labels(r[:, 0], r[:, 1]), metric),
                                rows, clusters, n_boot=n_boot, level=level, seed=seed)


__all__.append("clustered_interval")
