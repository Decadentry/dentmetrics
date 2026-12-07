"""Loader and scorer for the open survey data of Ramani et al. (Int Dent J 2026).

Data: "Knowledge and awareness of Performance Metrics in Dental Image Analysis:
A Cross-Sectional Survey of Researchers and Clinicians", Zenodo,
doi:10.5281/zenodo.18111904 (CC BY 4.0). The file is downloaded by
``scripts/download_survey.py`` and is not redistributed with this package.

Answer keys follow Tables 3 and 4 of the article. For the balanced-accuracy
item the article lists "Mean of sensitivity & specificity; Adjusts for class
imbalance"; the key below uses the three response options that carry those two
ideas, which is the key that reproduces the published 6% fully-correct rate
(see ``docs/IMPLEMENTATION_NOTES.md``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["ITEMS", "Item", "load_survey", "score", "summarise", "CONFIDENCE_METRICS", "PROFICIENCY_LEVELS"]


@dataclass(frozen=True)
class Item:
    id: str
    kind: str  # "theory" (select all that apply) or "applied" (single answer)
    topic: str
    header_prefix: str
    options: tuple[str, ...]
    key: frozenset[str]


ITEMS: tuple[Item, ...] = (
    Item("T1", "theory", "Positive-case identification metric",
         "Which metrics are used to measure the proportion of correctly identified positive cases",
         ("Recall", "Precision", "Sensitivity", "Specificity", "F1 Score"),
         frozenset({"Recall", "Sensitivity"})),
    Item("T2", "theory", "Metrics for multi-threshold classification",
         "Which metrics are most suited to evaluate performance in classification tasks across multiple thresholds",
         ("Accuracy", "Area Under the Precision-Recall Curve",
          "Area Under the Receiver Operating Characteristic (ROC) Curve",
          "Matthews Correlation Coefficient (MCC)", "Mean Average Precision"),
         frozenset({"Area Under the Precision-Recall Curve", "Area Under the Receiver Operating Characteristic (ROC) Curve"})),
    Item("T3", "theory", "Object detection evaluation",
         "In object detection, which metrics evaluate both localization and classification",
         ("Intersection over Union (IoU)", "Precision", "Recall", "Mean Average Precision (mAP)",
          "Dice Similarity Coefficient (DSC)"),
         frozenset({"Mean Average Precision (mAP)"})),
    Item("T4", "theory", "F1 score properties",
         "Which of the following statements about the F1 score are correct",
         ("F1 score is calculated as the harmonic mean of precision and recall.",
          "It measures the trade-off between sensitivity and specificity.",
          "F1 score is suitable even for imbalanced datasets where the minority class is of higher interest.",
          "It represents the true positive rate in segmentation tasks.",
          "Unlike specificity and precision, F1 score takes into account both false positives and false negatives."),
         frozenset({"F1 score is calculated as the harmonic mean of precision and recall.",
                    "F1 score is suitable even for imbalanced datasets where the minority class is of higher interest.",
                    "Unlike specificity and precision, F1 score takes into account both false positives and false negatives."})),
    Item("T5", "theory", "IoU vs DSC",
         "What is the difference between Intersection over Union (IoU) and Dice",
         ("DSC is more sensitive to minor segmentation errors than IoU",
          "IoU penalizes small overlaps more than DSC.",
          "Both metrics evaluate the boundary similarity, IoU for bounding boxes and DSC for segmentation masks.",
          "DSC and IoU are mathematically identical metrics.",
          "IoU is used for bounding boxes, while DSC is commonly used for pixel-based segmentation."),
         frozenset({"IoU penalizes small overlaps more than DSC.",
                    "IoU is used for bounding boxes, while DSC is commonly used for pixel-based segmentation."})),
    Item("T6", "theory", "Balanced accuracy definition",
         "What is balanced accuracy and why is it important",
         ("It is the arithmetic mean of sensitivity and specificity.",
          "It is important because accuracy is sensitive to class imbalance.",
          "It improves the precision of minority class predictions.",
          "It adjusts for class imbalances by weighting each class equally.",
          "It reduces overfitting in highly imbalanced datasets."),
         frozenset({"It is the arithmetic mean of sensitivity and specificity.",
                    "It is important because accuracy is sensitive to class imbalance.",
                    "It adjusts for class imbalances by weighting each class equally."})),
    Item("A1", "applied", "Minimise missed oral cancer cases (screening)",
         "A model is being developed to screen clinical intra-oral in vivo microscopy",
         ("Recall", "Precision", "Accuracy", "Intersection over Union (IoU)", "Dice similarity coefficient (DSC)"),
         frozenset({"Recall"})),
    Item("A2", "applied", "Capture the full tooth extent in orthodontic radiology imaging",
         "Orthodontics scientists at a top treatment planning company",
         ("Dice similarity coefficient (DSC)", "Mean average precision (mAP)", "Accuracy",
          "Area Under the Receiver Operating Characteristic (ROC) Curve", "F1 score"),
         frozenset({"Dice similarity coefficient (DSC)"})),
    Item("A3", "applied", "Avoid false positives in caries detection",
         "The research team at a dental AI startup is developing a new dental caries detection tool",
         ("Precision", "Recall", "Specificity", "Accuracy", "Sensitivity"),
         frozenset({"Precision"})),
    Item("A4", "applied", "Identify & localise multiple lesions in CBCT",
         "A new deep learning model is being trialled to identify and localise",
         ("Intersection over Union (IoU)", "Accuracy", "Recall", "Mean Average Precision (mAP)",
          "Dice Similarity Coefficient (DSC)"),
         frozenset({"Mean Average Precision (mAP)"})),
    Item("A5", "applied", "Balance false positives & false negatives in cancer screening",
         "An AI model is being developed to screen patient saliva biomarkers",
         ("Specificity", "F1 Score", "Precision", "Accuracy", "Dice Similarity Coefficient (DSC)"),
         frozenset({"F1 Score"})),
    Item("A6", "applied", "Predict rare implant failure across thresholds",
         "A dental hospital has trained a model to predict the likelihood of patients requiring a repeat surgery",
         ("Accuracy", "Cross entropy loss", "Matthews Correlation Coefficient",
          "Area Under the Receiver Operating Characteristic (ROC) Curve", "F1 score"),
         frozenset({"Area Under the Receiver Operating Characteristic (ROC) Curve"})),
)

CONFIDENCE_METRICS = ("Accuracy", "Precision", "Recall", "Specificity", "F1 Score", "AUC-ROC",
                      "Dice Similarity Coefficient", "Intersection over Union")

PROFICIENCY_LEVELS = {
    "I consider myself a novice": 1,
    "I have basic knowledge": 2,
    "I have moderate proficiency": 3,
    "I am highly proficient": 4,
    "I am an expert": 5,
}

CHANGE_LEVELS = {
    "Significantly decreased": -2,
    "Slightly decreased": -1,
    "No change": 0,
    "Slightly increased": 1,
    "Significantly increased": 2,
}


def parse_selection(cell, options: tuple[str, ...]) -> frozenset[str]:
    """Split a multi-select cell whose options may themselves contain commas."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return frozenset()
    text = str(cell).strip()
    if not text:
        return frozenset()
    found = set()
    rest = text
    for opt in sorted(options, key=len, reverse=True):
        if opt in rest:
            found.add(opt)
            rest = rest.replace(opt, "", 1)
    if rest.replace(",", "").strip():
        raise ValueError(f"unparsed text {rest!r} in {text!r}")
    return frozenset(found)


def _find_col(columns, prefix: str, suffix: str | None = None) -> str:
    hits = [c for c in columns if str(c).startswith(prefix) and (suffix is None or str(c).endswith(suffix))]
    if len(hits) != 1:
        raise KeyError(f"expected one column starting with {prefix!r}, found {len(hits)}")
    return hits[0]


def load_survey(path: str | Path) -> pd.DataFrame:
    """Read the Zenodo spreadsheet into one row per participant with parsed answers."""
    raw = pd.read_excel(path, sheet_name=0, dtype=object)
    cols = list(raw.columns)
    out = pd.DataFrame({"participant": raw[_find_col(cols, "Participant number")].astype(int)})
    for it in ITEMS:
        col = _find_col(cols, it.header_prefix)
        out[it.id] = [parse_selection(v, it.options) for v in raw[col]]
    conf_prefix = "How confident are you in interpreting each metric"
    for m in CONFIDENCE_METRICS:
        col = _find_col(cols, conf_prefix, f"- {m}")
        out[f"conf_{m}"] = [int(str(v).strip()[0]) if pd.notna(v) and str(v).strip() else np.nan for v in raw[col]]
    prof = raw[_find_col(cols, "Overall, how would you describe your proficiency")]
    out["proficiency"] = [next((s for k, s in PROFICIENCY_LEVELS.items() if str(v).startswith(k)), np.nan) for v in prof]
    chg = raw[_find_col(cols, "Now that you have considered various AI metrics")]
    out["confidence_change"] = [CHANGE_LEVELS.get(str(v).strip(), np.nan) for v in chg]
    exp = raw[_find_col(cols, "Have you engaged with AI in any capacity", "Selected Choice")]
    out["no_ai_experience"] = [str(v).strip() == "I have no experience or strong familiarity with AI." for v in exp]
    for name, prefix in [("age", "Indicate your age group"), ("region", "Which region best represents your location"),
                         ("profession", "Which of the following best describes your profession"),
                         ("workplace", "What is your primary workplace setting")]:
        col = _find_col(cols, prefix, "Selected Choice") if name in ("region", "profession", "workplace") else _find_col(cols, prefix)
        out[name] = raw[col].astype(str)
    return out


def classify(selected: frozenset[str], key: frozenset[str]) -> str:
    """'correct' (exactly the key), 'partial' (non-empty strict subset of the key) or 'incorrect'."""
    if selected == key:
        return "correct"
    if selected and selected < key:
        return "partial"
    return "incorrect"


def score(df: pd.DataFrame, partial_rule: str = "subset") -> pd.DataFrame:
    """Per-participant item scores.

    ``strict_<id>`` is 1 for a fully correct answer. ``partial_<id>`` gives fractional credit
    |selected ∩ key| / |key|: with ``partial_rule="subset"`` only when no wrong option was chosen
    (the rule described in the article); with ``"any"`` also when wrong options were chosen.
    """
    if partial_rule not in ("subset", "any"):
        raise ValueError("partial_rule must be 'subset' or 'any'")
    out = pd.DataFrame({"participant": df["participant"]})
    for it in ITEMS:
        sel = df[it.id]
        out[f"cat_{it.id}"] = [classify(s, it.key) for s in sel]
        out[f"strict_{it.id}"] = [int(s == it.key) for s in sel]
        if partial_rule == "subset":
            out[f"partial_{it.id}"] = [len(s & it.key) / len(it.key) if (s and s <= it.key) else 0.0 for s in sel]
        else:
            out[f"partial_{it.id}"] = [len(s & it.key) / len(it.key) for s in sel]
    th = [i.id for i in ITEMS if i.kind == "theory"]
    ap = [i.id for i in ITEMS if i.kind == "applied"]
    out["theory_partial"] = out[[f"partial_{i}" for i in th]].sum(axis=1)
    out["theory_strict"] = out[[f"strict_{i}" for i in th]].sum(axis=1)
    out["applied"] = out[[f"strict_{i}" for i in ap]].sum(axis=1)
    out["overall_partial"] = out["theory_partial"] + out["applied"]
    out["overall_strict"] = out["theory_strict"] + out["applied"]
    return out


def _describe(x: pd.Series, maximum: float) -> dict:
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {
        "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "median": float(med), "iqr": float(q3 - q1),
        "mean_pct": float(100 * x.mean() / maximum), "sd_pct": float(100 * x.std(ddof=1) / maximum),
        "median_pct": float(100 * med / maximum), "iqr_pct": float(100 * (q3 - q1) / maximum),
    }


def summarise(scores: pd.DataFrame) -> dict:
    """Item-level percentages and score summaries in the layout of the article's Tables 3-4."""
    n = len(scores)
    items = {}
    for it in ITEMS:
        cats = scores[f"cat_{it.id}"].value_counts()
        items[it.id] = {
            "topic": it.topic, "kind": it.kind, "n": n,
            "correct_pct": 100 * cats.get("correct", 0) / n,
            "partial_pct": 100 * cats.get("partial", 0) / n if len(it.key) > 1 else None,
            "incorrect_pct": 100 * (cats.get("incorrect", 0) + (cats.get("partial", 0) if len(it.key) == 1 else 0)) / n,
        }
    return {
        "n": n,
        "items": items,
        "theory_partial": _describe(scores["theory_partial"], 6),
        "theory_strict": _describe(scores["theory_strict"], 6),
        "applied": _describe(scores["applied"], 6),
        "overall_partial": _describe(scores["overall_partial"], 12),
        "overall_strict": _describe(scores["overall_strict"], 12),
    }
