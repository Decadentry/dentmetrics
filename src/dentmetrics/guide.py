"""Plain-language metric explanations and task-aware metric sets.

The task -> metric suggestions are a compact summary written for this
package. They follow the principles of problem-aware metric selection in
Metrics Reloaded (Maier-Hein et al., Nat Methods 2024) and the pitfalls
catalogue of Reinke et al. (Nat Methods 2024); they are not a substitute for
those frameworks and are not an official recommendation of any group.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["METRICS", "TASKS", "explain", "suggest", "MetricInfo", "TaskInfo"]


@dataclass(frozen=True)
class MetricInfo:
    name: str
    synonyms: tuple[str, ...]
    formula: str
    plain: str
    use_for: str
    pitfalls: str


@dataclass(frozen=True)
class TaskInfo:
    name: str
    unit: str
    core: tuple[str, ...]
    add: tuple[str, ...]
    avoid: str
    note: str


METRICS: dict[str, MetricInfo] = {
    "accuracy": MetricInfo(
        "Accuracy", (), "(TP + TN) / N",
        "Share of all cases the model labels correctly.",
        "Balanced classes where both error types matter equally.",
        "Dominated by the majority class: with 5% prevalence, calling everything negative scores 95%."),
    "balanced_accuracy": MetricInfo(
        "Balanced accuracy", (), "(sensitivity + specificity) / 2",
        "Average of the hit rate in diseased and in healthy cases, so each class counts equally.",
        "Imbalanced classification when both classes matter.",
        "Ignores prevalence, so it says nothing about how trustworthy a positive call is (PPV)."),
    "sensitivity": MetricInfo(
        "Sensitivity", ("recall", "true positive rate"), "TP / (TP + FN)",
        "Of the cases that truly have the condition, the share the model finds. Recall is the same number.",
        "When missed disease is costly (screening, cancer).",
        "Can be made 100% by calling everything positive: always report it with specificity or PPV."),
    "specificity": MetricInfo(
        "Specificity", ("true negative rate",), "TN / (TN + FP)",
        "Of the healthy cases, the share the model correctly leaves alone.",
        "When false alarms are costly (unnecessary treatment).",
        "Does not depend on prevalence; the share of false alarms among positive calls does (see PPV)."),
    "ppv": MetricInfo(
        "Positive predictive value", ("precision",), "TP / (TP + FP)",
        "Of the cases the model calls positive, the share that truly are. Precision is the same number.",
        "When each positive call triggers an intervention.",
        "Falls with prevalence: the same model has a much lower PPV in a low-prevalence population."),
    "npv": MetricInfo(
        "Negative predictive value", (), "TN / (TN + FN)",
        "Of the cases the model calls negative, the share that truly are.",
        "Rule-out use.", "Rises as prevalence falls; looks excellent in low-prevalence data almost regardless of the model."),
    "f1": MetricInfo(
        "F1 score", ("F-measure", "Dice for binary sets"), "2TP / (2TP + FP + FN)",
        "Harmonic mean of precision and recall; ignores true negatives.",
        "Positive class rare and of main interest; detection and segmentation at a fixed threshold.",
        "Ignores TN and depends on prevalence; not comparable across datasets with different prevalence."),
    "mcc": MetricInfo(
        "Matthews correlation coefficient", ("phi coefficient",),
        "(TP·TN - FP·FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))",
        "Correlation between predicted and true labels, from -1 to 1; uses all four cells.",
        "Single-number summary of a binary classifier under imbalance.",
        "Hard to interpret clinically; still report the four counts."),
    "auroc": MetricInfo(
        "Area under the ROC curve", ("AUC", "c-statistic"), "P(score of a random positive > score of a random negative)",
        "How well scores separate diseased from healthy cases across all thresholds.",
        "Threshold-free ranking quality; does not depend on prevalence itself (but still on case mix and spectrum).",
        "Says nothing about calibration or about performance at the threshold actually used; can look high when PPV is poor in rare outcomes."),
    "auprc": MetricInfo(
        "Area under the precision-recall curve", ("average precision", "AP"), "sum_k (R_k - R_(k-1)) · P_k",
        "Average precision over all recall levels; baseline equals the prevalence.",
        "Rare positive class where false positives among the positives matter.",
        "Depends on prevalence: compare only on the same data, and report the prevalence baseline. Not the same as "
        "detection AP (area under the precision-recall curve of matched boxes at an IoU threshold; see mAP)."),
    "dice": MetricInfo(
        "Dice similarity coefficient", ("DSC", "F1 of pixels"), "2|A∩B| / (|A| + |B|)",
        "Overlap between predicted and reference regions (0 = none, 1 = identical).",
        "Segmentation of structures (teeth, lesions) where volume overlap matters.",
        "Insensitive to boundary details and unstable for very small structures; pair with a boundary distance (HD95)."),
    "iou": MetricInfo(
        "Intersection over union", ("Jaccard index",), "|A∩B| / |A∪B|",
        "Overlap divided by the combined area. For one mask IoU = DSC / (2 - DSC): same ranking, lower number.",
        "Matching boxes or masks in detection (IoU threshold); segmentation overlap.",
        "Not a classification metric. Averages over images can rank methods differently from mean DSC."),
    "hd95": MetricInfo(
        "95th-percentile Hausdorff distance", ("HD95",), "max(P95 d(A→B), P95 d(B→A)) over boundary points",
        "How far the predicted outline strays from the reference outline (in pixels or mm).",
        "Segmentation where the exact contour matters (e.g. full root extent).",
        "Undefined when a mask is empty; report how empty cases were handled."),
    "map": MetricInfo(
        "Mean average precision", ("mAP",), "mean over classes (and IoU thresholds) of AP",
        "Combines localisation (IoU threshold) and classification of every detected object.",
        "Multi-object, multi-class detection (several lesions per scan).",
        "Depends on the IoU threshold(s) and interpolation: always state them (e.g. mAP@0.5, COCO 0.50:0.95)."),
    "brier": MetricInfo(
        "Brier score", (), "mean((p - y)^2)",
        "Average squared gap between predicted probability and outcome (lower is better).",
        "Probabilistic predictions (risk models).", "Its value depends on prevalence; report a reference (e.g. prevalence-only model)."),
    "ece": MetricInfo(
        "Expected calibration error", ("ECE",), "sum_b (n_b/N) |observed_b - predicted_b|",
        "Average gap between predicted risk and observed frequency across risk bins.",
        "Checking whether probabilities can be taken at face value.", "Depends on the binning; show a calibration plot as well."),
    "cross_entropy": MetricInfo(
        "Cross-entropy loss", ("log loss",), "-mean(y log p + (1-y) log(1-p))",
        "A training objective. It is also a proper scoring rule for probabilities.",
        "Optimising models; comparing probabilistic predictions on the same data.",
        "Not an interpretable performance metric for clinicians; do not report it in place of task metrics."),
}

TASKS: dict[str, TaskInfo] = {
    "classification": TaskInfo(
        "Image- or patient-level classification (e.g. caries yes/no per image)", "image or patient",
        ("sensitivity", "specificity", "ppv", "npv", "auroc"), ("balanced_accuracy", "mcc", "brier", "ece"),
        "accuracy alone; IoU/DSC",
        "Report the 2x2 counts and prevalence. If several teeth per patient are scored, use cluster-aware CIs."),
    "rare_outcome": TaskInfo(
        "Risk prediction for a rare outcome (e.g. implant failure)", "patient",
        ("auroc", "auprc", "brier", "ece"), ("sensitivity", "ppv"),
        "accuracy; cross-entropy as the reported performance",
        "Give the prevalence baseline for AUPRC and a calibration plot; decision curves show clinical utility."),
    "detection": TaskInfo(
        "Object detection / localisation (e.g. several lesions per CBCT)", "object (lesion)",
        ("map", "sensitivity", "ppv"), ("f1",),
        "image-level accuracy; DSC",
        "State the IoU threshold(s), interpolation and the number of false positives per image."),
    "segmentation": TaskInfo(
        "Semantic segmentation (e.g. outline every tooth on a panoramic)", "pixel/voxel within structure",
        ("dice", "hd95"), ("iou",),
        "pixel accuracy (dominated by background)",
        "Report per-structure mean and spread, how empty masks were handled, and mean-of-cases vs pooled."),
}


def explain(metric: str) -> MetricInfo:
    """Look up a metric by name or synonym (case-insensitive)."""
    key = metric.strip().lower().replace("-", "_").replace(" ", "_")
    if key in METRICS:
        return METRICS[key]
    for k, info in METRICS.items():
        names = {info.name.lower().replace(" ", "_")} | {s.lower().replace(" ", "_").replace("-", "_") for s in info.synonyms}
        if key in names:
            return METRICS[k]
    raise KeyError(f"unknown metric {metric!r}; known: {sorted(METRICS)}")


def suggest(task: str) -> TaskInfo:
    key = task.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in TASKS:
        raise KeyError(f"unknown task {task!r}; known: {sorted(TASKS)}")
    return TASKS[key]
