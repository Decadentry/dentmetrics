"""Segmentation overlap metrics: Dice similarity coefficient (DSC), IoU (Jaccard), HD95.

Per mask, IoU = DSC / (2 - DSC) and DSC = 2 IoU / (1 + IoU): the two are a
monotonic transform of each other, so they rank single predictions
identically. Rankings can differ once values are *averaged* over images,
because the transform is non-linear (see ``aggregate``).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["dice", "iou", "dice_to_iou", "iou_to_dice", "aggregate", "hausdorff", "boundary_distances"]


def _masks(pred, ref) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pred).astype(bool)
    r = np.asarray(ref).astype(bool)
    if p.shape != r.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {r.shape}")
    return p, r


def dice(pred, ref, empty: float = 1.0) -> float:
    """DSC = 2|A∩B| / (|A| + |B|). ``empty`` is returned when both masks are empty."""
    p, r = _masks(pred, ref)
    s = p.sum() + r.sum()
    return float(empty) if s == 0 else float(2 * np.logical_and(p, r).sum() / s)


def iou(pred, ref, empty: float = 1.0) -> float:
    """IoU = |A∩B| / |A∪B|. ``empty`` is returned when both masks are empty."""
    p, r = _masks(pred, ref)
    u = np.logical_or(p, r).sum()
    return float(empty) if u == 0 else float(np.logical_and(p, r).sum() / u)


def dice_to_iou(d):
    d = np.asarray(d, dtype=float)
    if np.any((d < 0) | (d > 1)):
        raise ValueError("DSC must be in [0, 1]")
    return d / (2 - d)


def iou_to_dice(j):
    j = np.asarray(j, dtype=float)
    if np.any((j < 0) | (j > 1)):
        raise ValueError("IoU must be in [0, 1]")
    return 2 * j / (1 + j)


def aggregate(preds, refs, empty: float = 1.0) -> dict[str, float]:
    """Mean-of-cases vs pooled (all pixels together) DSC and IoU over a set of images."""
    preds, refs = list(preds), list(refs)
    if len(preds) != len(refs) or not preds:
        raise ValueError("need equally many (>0) predictions and references")
    d = [dice(p, r, empty) for p, r in zip(preds, refs, strict=True)]
    j = [iou(p, r, empty) for p, r in zip(preds, refs, strict=True)]
    inter = sum(int(np.logical_and(*_masks(p, r)).sum()) for p, r in zip(preds, refs, strict=True))
    size = sum(int(_masks(p, r)[0].sum() + _masks(p, r)[1].sum()) for p, r in zip(preds, refs, strict=True))
    union = size - inter
    return {
        "mean_dice": float(np.mean(d)),
        "mean_iou": float(np.mean(j)),
        "pooled_dice": float(2 * inter / size) if size else float(empty),
        "pooled_iou": float(inter / union) if union else float(empty),
        "n_cases": len(d),
    }


def _surface(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def boundary_distances(pred, ref, spacing=None) -> tuple[np.ndarray, np.ndarray]:
    """Distances from each boundary voxel of ``pred`` to ``ref``'s boundary and vice versa."""
    p, r = _masks(pred, ref)
    if not p.any() or not r.any():
        raise ValueError("boundary distances need two non-empty masks")
    sp, sr = _surface(p), _surface(r)
    dt_r = ndimage.distance_transform_edt(~sr, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return dt_r[sp], dt_p[sr]


def hausdorff(pred, ref, percentile: float = 95.0, spacing=None) -> float:
    """Symmetric (percentile) Hausdorff distance between mask boundaries; 100 gives the maximum.

    Convention: the larger of the two directed percentile distances (as in MONAI). Some tools instead take
    the percentile of the pooled distances in both directions; the two can differ.
    """
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    a, b = boundary_distances(pred, ref, spacing)
    return float(max(np.percentile(a, percentile), np.percentile(b, percentile)))
