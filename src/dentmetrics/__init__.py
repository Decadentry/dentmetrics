"""dentmetrics: task-aware performance metrics for dental AI with confidence intervals.

Research and education use only; not a medical device.
"""

__version__ = "1.0.0"

from .confusion import SYNONYMS, ConfusionMatrix, clustered_interval, npv_at_prevalence, ppv_at_prevalence
from .consistency import Reported, check
from .detection import Box, box_iou, mean_average_precision
from .guide import explain, suggest
from .intervals import Interval, proportion_ci
from .overlap import aggregate, dice, dice_to_iou, hausdorff, iou, iou_to_dice
from .ranking import auprc_ci, auroc, auroc_delong, average_precision, brier, expected_calibration_error

__all__ = [
    "ConfusionMatrix", "SYNONYMS", "clustered_interval", "ppv_at_prevalence", "npv_at_prevalence",
    "Reported", "check", "Box", "box_iou", "mean_average_precision", "explain", "suggest",
    "Interval", "proportion_ci", "aggregate", "dice", "iou", "dice_to_iou", "iou_to_dice", "hausdorff",
    "auroc", "auroc_delong", "average_precision", "auprc_ci", "brier", "expected_calibration_error",
    "__version__",
]
