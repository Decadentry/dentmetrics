"""Consistency check for reported confusion-matrix metrics (a GRIM-style test).

Given a sample size and a set of reported, rounded metrics (e.g. sensitivity
85.3 %, specificity 91.0 %, accuracy 89.2 %, n = 412), enumerate every integer
confusion matrix (TP, FP, FN, TN) that reproduces *all* reported values after
rounding. No matrix means the reported set is internally inconsistent (a typo,
a different denominator, a different unit of analysis, or averaging over
folds/classes). One or a few matrices allow the counts to be reconstructed,
e.g. for meta-analysis.

Leave-one-out feasibility tells which reported metric is incompatible with
the others.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Reported", "check", "SUPPORTED"]

SUPPORTED = ("prevalence", "sensitivity", "specificity", "ppv", "npv", "accuracy", "balanced_accuracy", "f1", "mcc")
_ALIASES = {"recall": "sensitivity", "precision": "ppv", "tpr": "sensitivity", "tnr": "specificity",
            "f1_score": "f1", "dice": "f1", "bacc": "balanced_accuracy"}


@dataclass(frozen=True)
class Reported:
    """A reported value with the number of decimals shown (as a fraction or percent)."""

    value: float
    decimals: int
    percent: bool = False

    def bounds(self, mode: str = "round") -> tuple[float, float]:
        scale = 100.0 if self.percent else 1.0
        step = 10.0 ** (-self.decimals)
        eps = 1e-9
        if mode == "round":
            lo, hi = self.value - step / 2, self.value + step / 2
        elif mode == "truncate":
            lo, hi = self.value, self.value + step
        elif mode == "either":
            lo, hi = self.value - step / 2, self.value + step
        else:
            raise ValueError("mode must be 'round', 'truncate' or 'either'")
        return lo / scale - eps, hi / scale + eps

    @classmethod
    def parse(cls, text: str) -> Reported:
        """Parse '85.3%', '0.853' or '85.3' (values > 1 are read as percent)."""
        t = str(text).strip()
        pct = t.endswith("%")
        t = t.rstrip("%").strip()
        if not re.fullmatch(r"-?\d+(\.\d+)?", t):
            raise ValueError(f"cannot read reported value {text!r}: use plain decimals such as 0.853 or 85.3%")
        dec = len(t.split(".")[1]) if "." in t else 0
        v = float(t)
        if not pct and v > 1:
            pct = True
        if (pct and not -100 <= v <= 100) or (not pct and not -1 <= v <= 1):
            raise ValueError(f"reported value {text!r} is out of range")
        return cls(v, dec, pct)


@dataclass
class CheckResult:
    n: int
    consistent: bool
    n_solutions: int
    solutions: list[tuple[int, int, int, int]] = field(default_factory=list)
    truncated: bool = False
    leave_one_out: dict[str, int] = field(default_factory=dict)
    mode: str = "round"

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "consistent": self.consistent,
            "n_solutions": self.n_solutions,
            "solutions_tp_fp_fn_tn": [list(s) for s in self.solutions],
            "solutions_truncated": self.truncated,
            "leave_one_out_solutions": self.leave_one_out,
            "rounding_mode": self.mode,
        }


def _metric(name: str, tp, fp, fn, tn):
    with np.errstate(divide="ignore", invalid="ignore"):
        n = tp + fp + fn + tn
        if name == "prevalence":
            return (tp + fn) / n
        if name == "sensitivity":
            return tp / (tp + fn)
        if name == "specificity":
            return tn / (tn + fp)
        if name == "ppv":
            return tp / (tp + fp)
        if name == "npv":
            return tn / (tn + fn)
        if name == "accuracy":
            return (tp + tn) / n
        if name == "balanced_accuracy":
            return (tp / (tp + fn) + tn / (tn + fp)) / 2
        if name == "f1":
            return 2 * tp / (2 * tp + fp + fn)
        if name == "mcc":
            den = np.sqrt((tp + fp) * (tn + fn) * (tp + fn) * (tn + fp))
            return (tp * tn - fp * fn) / den
    raise ValueError(f"unsupported metric {name!r}")


def _normalise(reported: dict) -> dict[str, Reported]:
    out = {}
    for k, v in reported.items():
        key = _ALIASES.get(k.lower(), k.lower())
        if key not in SUPPORTED:
            raise ValueError(f"unsupported metric {k!r}; supported: {SUPPORTED}")
        if key in out:
            raise ValueError(f"metric {key!r} given twice (synonyms count as the same metric)")
        r = v if isinstance(v, Reported) else Reported.parse(v)
        lo_allowed = -1.0 if key == "mcc" else 0.0
        val = r.value / (100.0 if r.percent else 1.0)
        if not lo_allowed <= val <= 1.0:
            raise ValueError(f"{key} = {r.value} is outside its possible range")
        out[key] = r
    return out


def _solve(n: int, rep: dict[str, Reported], mode: str, n_pos: int | None, limit: int) -> tuple[int, list, bool]:
    bounds = {k: v.bounds(mode) for k, v in rep.items()}
    total, sols = 0, []
    pos_range = [n_pos] if n_pos is not None else range(0, n + 1)
    for pos in pos_range:
        neg = n - pos
        if "prevalence" in bounds:
            lo, hi = bounds["prevalence"]
            if not lo <= pos / n <= hi:
                continue
        tp = np.arange(pos + 1)
        if "sensitivity" in bounds:
            lo, hi = bounds["sensitivity"]
            tp = tp[(tp / pos >= lo) & (tp / pos <= hi)] if pos else tp[:0]
        tn = np.arange(neg + 1)
        if "specificity" in bounds:
            lo, hi = bounds["specificity"]
            tn = tn[(tn / neg >= lo) & (tn / neg <= hi)] if neg else tn[:0]
        if tp.size == 0 or tn.size == 0:
            continue
        TP, TN = np.meshgrid(tp.astype(float), tn.astype(float), indexing="ij")
        FN, FP = pos - TP, neg - TN
        ok = np.ones(TP.shape, bool)
        for k, (lo, hi) in bounds.items():
            if k in ("prevalence", "sensitivity", "specificity"):
                continue
            val = _metric(k, TP, FP, FN, TN)
            ok &= np.isfinite(val) & (val >= lo) & (val <= hi)
            if not ok.any():
                break
        hits = int(ok.sum())
        total += hits
        if hits and len(sols) < limit:
            for i, j in np.argwhere(ok)[: limit - len(sols)]:
                t, s = int(tp[i]), int(tn[j])
                sols.append((t, neg - s, pos - t, s))
    return total, sols, total > len(sols)


def check(n: int, reported: dict, n_pos: int | None = None, mode: str = "round", limit: int = 20,
          leave_one_out: bool = True) -> CheckResult:
    """Enumerate confusion matrices with ``n`` cases that reproduce all ``reported`` values.

    ``reported`` maps metric names (or synonyms, e.g. ``recall``) to strings such as ``"85.3%"`` /
    ``"0.853"`` or to :class:`Reported` objects. ``n_pos`` fixes the number of reference-positive cases.
    """
    if int(n) != n or n <= 0:
        raise ValueError("n must be a positive integer")
    if n > 3000 and n_pos is None:
        raise ValueError("n > 3000 needs the number of reference-positive cases (n_pos / --n-pos) (enumeration cost)")
    if n > 20000:
        raise ValueError("n > 20000 is not supported (enumeration cost)")
    if n_pos is not None and not 0 <= n_pos <= n:
        raise ValueError("n_pos must be between 0 and n")
    rep = _normalise(reported)
    if not rep:
        raise ValueError("give at least one reported metric")
    total, sols, trunc = _solve(int(n), rep, mode, n_pos, limit)
    loo = {}
    if leave_one_out and total == 0 and len(rep) > 1:
        for k in rep:
            sub = {kk: vv for kk, vv in rep.items() if kk != k}
            loo[k] = _solve(int(n), sub, mode, n_pos, 1)[0]
    return CheckResult(int(n), total > 0, total, sols, trunc, loo, mode)
