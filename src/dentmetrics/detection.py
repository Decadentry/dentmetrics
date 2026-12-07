"""Object-detection metrics: box IoU, greedy matching, average precision and mAP.

Boxes are ``(x1, y1, x2, y2)`` with x2 > x1 and y2 > y1 (2D) or
``(x1, y1, z1, x2, y2, z2)`` (3D, e.g. CBCT). A prediction is a true
positive when it is matched (highest score first) to a not-yet-matched
reference box of the same class with IoU >= threshold; if its best-overlapping
reference is already taken, it may match the next unmatched reference above the
threshold (COCO-style matching; the PASCAL VOC devkit counts it as a false
positive instead). AP is computed with
all-point interpolation (``"all"``, PASCAL VOC 2010+) or 101-point
interpolation (``"coco"``). mAP averages AP over classes and, optionally,
IoU thresholds (COCO-style 0.50:0.05:0.95).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["Box", "box_iou", "match", "average_precision_det", "mean_average_precision", "COCO_THRESHOLDS"]

COCO_THRESHOLDS = tuple(np.round(np.arange(0.5, 0.96, 0.05), 2))


@dataclass(frozen=True)
class Box:
    image: str
    label: str
    coords: tuple[float, ...]
    score: float = 1.0

    def __post_init__(self) -> None:
        c = self.coords
        if len(c) not in (4, 6):
            raise ValueError("coords must have 4 (2D) or 6 (3D) values")
        d = len(c) // 2
        if any(c[i + d] <= c[i] for i in range(d)):
            raise ValueError(f"degenerate box {c}")


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two axis-aligned boxes (2D or 3D)."""
    if len(a) != len(b) or len(a) not in (4, 6):
        raise ValueError("boxes must both be 2D (4 values) or 3D (6 values)")
    d = len(a) // 2
    inter = 1.0
    va = vb = 1.0
    for i in range(d):
        lo, hi = max(a[i], b[i]), min(a[i + d], b[i + d])
        inter *= max(0.0, hi - lo)
        va *= a[i + d] - a[i]
        vb *= b[i + d] - b[i]
    union = va + vb - inter
    return float(inter / union) if union > 0 else 0.0


def match(preds: Iterable[Box], refs: Iterable[Box], threshold: float = 0.5) -> dict[str, list]:
    """Greedy matching per image and class. Returns per-class lists of (score, is_tp) and reference counts."""
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    by_key: dict[tuple[str, str], list[Box]] = defaultdict(list)
    n_ref: dict[str, int] = defaultdict(int)
    for r in refs:
        by_key[(r.image, r.label)].append(r)
        n_ref[r.label] += 1
    used: dict[tuple[str, str], set[int]] = defaultdict(set)
    out: dict[str, list] = defaultdict(list)
    for p in sorted(preds, key=lambda b: -b.score):
        cands = by_key.get((p.image, p.label), [])
        best, best_iou = -1, threshold
        for i, r in enumerate(cands):
            if i in used[(p.image, p.label)]:
                continue
            v = box_iou(p.coords, r.coords)
            if v >= best_iou:
                best, best_iou = i, v
        if best >= 0:
            used[(p.image, p.label)].add(best)
        out[p.label].append((p.score, best >= 0))
    return {"detections": dict(out), "n_ref": dict(n_ref)}


def _ap(scored: list[tuple[float, bool]], n_ref: int, method: str) -> float:
    if n_ref == 0:
        return float("nan")
    if not scored:
        return 0.0
    scored = sorted(scored, key=lambda t: -t[0])
    tp = np.cumsum([s[1] for s in scored]).astype(float)
    fp = np.cumsum([not s[1] for s in scored]).astype(float)
    recall = tp / n_ref
    precision = tp / (tp + fp)
    # precision envelope (monotone non-increasing from the right)
    mpre = np.r_[0.0, precision, 0.0]
    mrec = np.r_[0.0, recall, recall[-1]]
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    if method == "all":
        idx = np.flatnonzero(np.diff(mrec) > 0) + 1
        return float(np.sum((mrec[idx] - mrec[idx - 1]) * mpre[idx]))
    if method == "coco":
        pts = np.linspace(0, 1, 101)
        vals = []
        for t in pts:
            ok = mrec[1:-1] >= t
            vals.append(mpre[1:-1][ok].max() if ok.any() else 0.0)
        return float(np.mean(vals))
    raise ValueError("method must be 'all' or 'coco'")


def average_precision_det(preds: Iterable[Box], refs: Iterable[Box], threshold: float = 0.5,
                          method: str = "all") -> dict[str, float]:
    """AP per class at one IoU threshold."""
    m = match(list(preds), list(refs), threshold)
    labels = set(m["n_ref"]) | set(m["detections"])
    return {lab: _ap(m["detections"].get(lab, []), m["n_ref"].get(lab, 0), method) for lab in sorted(labels)}


def mean_average_precision(preds: Iterable[Box], refs: Iterable[Box],
                           thresholds: Sequence[float] = (0.5,), method: str = "all") -> dict:
    """mAP over classes (classes without references are skipped) and IoU thresholds."""
    preds, refs = list(preds), list(refs)
    per_t = {}
    for t in thresholds:
        aps = average_precision_det(preds, refs, t, method)
        vals = [v for v in aps.values() if np.isfinite(v)]
        per_t[float(t)] = {"per_class": aps, "map": float(np.mean(vals)) if vals else float("nan")}
    maps = [v["map"] for v in per_t.values() if np.isfinite(v["map"])]
    return {"map": float(np.mean(maps)) if maps else float("nan"), "by_threshold": per_t, "method": method}
