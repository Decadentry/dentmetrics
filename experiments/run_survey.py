"""Reproduce and extend the analysis of Ramani et al. (Int Dent J 2026) on their open data.

Outputs results/survey_reproduction.json and results/survey_extension.json and
docs/figures/survey_items.png. Requires data/survey.xlsx (scripts/download_survey.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from dentmetrics.intervals import bootstrap_ci, wilson
from dentmetrics.survey import CONFIDENCE_METRICS, ITEMS, load_survey, score, summarise

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
SEED = 20261206

PUBLISHED = {
    "items": {  # Tables 3-4 (% correct, % partial, % incorrect)
        "T1": (6, 48, 46), "T2": (5, 50, 45), "T3": (15, None, 85), "T4": (2, 54, 44), "T5": (1, 30, 69), "T6": (6, 61, 34),
        "A1": (36, None, 64), "A2": (32, None, 68), "A3": (37, None, 63), "A4": (22, None, 78), "A5": (26, None, 74), "A6": (17, None, 83),
    },
    "theory_partial": {"mean": 1.41, "mean_pct": 23.5, "sd": 0.77, "sd_pct": 12.8, "median": 1.3, "median_pct": 22.3, "iqr": 1, "iqr_pct": 16.7},
    "applied": {"mean": 1.7, "mean_pct": 28.3, "sd": 1.4, "sd_pct": 23.0, "median": 1, "median_pct": 16.7, "iqr": 1, "iqr_pct": 16.7},
    "overall_partial": {"mean": 3.1, "mean_pct": 25.9, "sd": 1.8, "sd_pct": 15.2, "median": 2.8, "median_pct": 22.9, "iqr": 1.7, "iqr_pct": 14.2},
    "overall_strict": {"mean_pct": 17.1, "sd_pct": 15.2, "median_pct": 16.7, "iqr_pct": 16.7},
}


def kr20(X: np.ndarray) -> float:
    """Cronbach's alpha (equals KR-20 for 0/1 items)."""
    k = X.shape[1]
    item_var = X.var(axis=0, ddof=1).sum()
    total_var = X.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def spearman_ci(x, y, seed=SEED, n_boot=4000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    rho, p = stats.spearmanr(x, y)
    ci = bootstrap_ci(lambda r: stats.spearmanr(r[:, 0], r[:, 1])[0], np.c_[x, y], n_boot=n_boot, seed=seed)
    return {"rho": float(rho), "ci95": [ci.lower, ci.upper], "p": float(p), "n": int(x.size)}


def main() -> None:
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_survey(ROOT / "data" / "survey.xlsx")
    sc = score(df)
    summ = summarise(sc)

    # ---------------- reproduction ----------------
    comp = {}
    for k, (c, p, i) in PUBLISHED["items"].items():
        ours = summ["items"][k]
        comp[k] = {
            "topic": ours["topic"],
            "published_correct_partial_incorrect_pct": [c, p, i],
            "reproduced_correct_partial_incorrect_pct": [round(ours["correct_pct"], 1),
                                                         None if ours["partial_pct"] is None else round(ours["partial_pct"], 1),
                                                         round(ours["incorrect_pct"], 1)],
        }
        comp[k]["match"] = all(
            (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 0.5)
            for a, b in zip(comp[k]["published_correct_partial_incorrect_pct"], comp[k]["reproduced_correct_partial_incorrect_pct"], strict=True)
        )
    scores_cmp = {}
    for k in ("theory_partial", "applied", "overall_partial", "overall_strict"):
        scores_cmp[k] = {"published": PUBLISHED[k], "reproduced": {a: round(b, 3) for a, b in summ[k].items()}}
    alt = summarise(score(df, partial_rule="any"))
    reproduction = {
        "n": summ["n"],
        "items": comp,
        "n_items_matching_published_within_0.5pt": int(sum(v["match"] for v in comp.values())),
        "scores": scores_cmp,
        "sensitivity_partial_credit_any_rule": {k: round(alt[k]["mean"], 3) for k in ("theory_partial", "overall_partial")},
        "notes": [
            "Item T6 key = the three options carrying 'mean of sensitivity and specificity' and 'adjusts for class imbalance' "
            "(the two-option key gives 0% fully correct; the three-option key gives the published 6%).",
            "Partial credit only when no wrong option was chosen (rule described in the article).",
        ],
    }
    (RES / "survey_reproduction.json").write_text(json.dumps(reproduction, indent=2))

    # ---------------- extension ----------------
    n = len(sc)
    item_ci = {}
    for it in ITEMS:
        k = int(sc[f"strict_{it.id}"].sum())
        ci = wilson(k, n)
        entry = {"topic": it.topic, "kind": it.kind, "correct": k, "n": n, "pct": 100 * k / n,
                 "wilson95_pct": [100 * ci.lower, 100 * ci.upper]}
        if it.kind == "applied":
            bt = stats.binomtest(k, n, 0.2)
            entry["chance_pct"] = 20.0
            entry["binomial_p_vs_chance"] = float(bt.pvalue)
        else:
            n_sub = 2 ** len(it.options) - 1
            entry["chance_pct_uniform_nonempty_subset"] = 100 / n_sub
        # option choice shares (distractor analysis)
        shares = {o: 100 * float(np.mean([o in s for s in df[it.id]])) for o in it.options}
        entry["option_selected_pct"] = dict(sorted(shares.items(), key=lambda t: -t[1]))
        entry["most_chosen_wrong_option"] = max((o for o in it.options if o not in it.key), key=lambda o: shares[o])
        item_ci[it.id] = entry

    strict_cols = [f"strict_{i.id}" for i in ITEMS]
    partial_cols = [f"partial_{i.id}" if i.kind == "theory" else f"strict_{i.id}" for i in ITEMS]
    Xs = sc[strict_cols].to_numpy(float)
    Xp = sc[partial_cols].to_numpy(float)
    total = Xs.sum(axis=1)
    item_rest = {}
    for j, it in enumerate(ITEMS):
        rest = total - Xs[:, j]
        item_rest[it.id] = float(np.corrcoef(Xs[:, j], rest)[0, 1]) if Xs[:, j].std() > 0 else None
    reliability = {
        "kr20_strict_12_items": kr20(Xs),
        "alpha_partial_credit_12_items": kr20(Xp),
        "kr20_applied_6_items": kr20(Xs[:, 6:]),
        "item_rest_correlation_strict": item_rest,
    }

    means = {}
    for col, mx in (("overall_strict", 12), ("overall_partial", 12), ("theory_partial", 6), ("applied", 6)):
        ci = bootstrap_ci(np.mean, sc[col].to_numpy(float) / mx * 100, n_boot=4000, seed=SEED)
        means[col] = {"mean_pct": ci.estimate, "ci95_pct": [ci.lower, ci.upper]}

    conf = df[[f"conf_{m}" for m in CONFIDENCE_METRICS]].to_numpy(float)
    mean_conf = conf.mean(axis=1)
    links = {
        "Recall": ["T1", "A1"], "Precision": ["A3"], "F1 Score": ["T4", "A5"], "AUC-ROC": ["T2", "A6"],
        "Dice Similarity Coefficient": ["T5", "A2"], "Intersection over Union": ["T5"],
    }
    per_metric = {}
    for m, ids in links.items():
        c = df[f"conf_{m}"].to_numpy(float)
        right = sc[[f"strict_{i}" for i in ids]].to_numpy().sum(axis=1)
        confident = c >= 4
        per_metric[m] = {
            "linked_items": ids,
            "n_very_or_extremely_confident": int(confident.sum()),
            "pct_of_those_with_no_linked_item_fully_correct": float(100 * np.mean(right[confident] == 0)) if confident.any() else None,
            "pct_of_others_with_no_linked_item_fully_correct": float(100 * np.mean(right[~confident] == 0)) if (~confident).any() else None,
            "spearman_conf_vs_linked_items_correct": spearman_ci(c, right) if right.sum() >= 5 else None,
        }
    confidence = {
        "mean_confidence_vs_overall_partial": spearman_ci(mean_conf, sc["overall_partial"]),
        "mean_confidence_vs_overall_strict": spearman_ci(mean_conf, sc["overall_strict"]),
        "self_rated_proficiency_vs_overall_partial": spearman_ci(df["proficiency"], sc["overall_partial"]),
        "confidence_change_vs_overall_partial": spearman_ci(df["confidence_change"], sc["overall_partial"]),
        "pct_confidence_decreased": float(100 * np.mean(df["confidence_change"] < 0)),
        "per_metric": per_metric,
    }

    noexp = df["no_ai_experience"].to_numpy(bool)
    s = sc["overall_partial"].to_numpy(float) / 12 * 100
    diff = bootstrap_ci(lambda r: r[r[:, 1] == 0, 0].mean() - r[r[:, 1] == 1, 0].mean(), np.c_[s, noexp.astype(float)], n_boot=4000, seed=SEED)
    mw = stats.mannwhitneyu(s[~noexp], s[noexp])
    experience = {
        "n_no_experience": int(noexp.sum()), "n_some_experience": int((~noexp).sum()),
        "mean_overall_partial_pct_some": float(s[~noexp].mean()), "mean_overall_partial_pct_none": float(s[noexp].mean()),
        "difference_some_minus_none_pct": diff.estimate, "difference_ci95": [diff.lower, diff.upper],
        "mann_whitney_p": float(mw.pvalue),
        "note": ("Exploratory; the article did not analyse subgroups. "
                 "'No experience' = selected only 'I have no experience or strong familiarity with AI.'"),
    }

    # alternative key for A3: specificity also measures avoidance of false positives among healthy teeth
    a3 = df["A3"]
    acc_spec = [s_ in (frozenset({"Precision"}), frozenset({"Specificity"})) for s_ in a3]
    alt_applied = sc["applied"].to_numpy(float) - sc["strict_A3"].to_numpy(float) + np.array(acc_spec, float)
    key_sensitivity = {
        "A3_published_key_precision_pct": float(100 * sc["strict_A3"].mean()),
        "A3_if_specificity_also_accepted_pct": float(100 * np.mean(acc_spec)),
        "applied_mean_pct_published_key": float(100 * sc["applied"].mean() / 6),
        "applied_mean_pct_if_specificity_also_accepted": float(100 * alt_applied.mean() / 6),
        "rationale": "The A3 stem asks to avoid labelling healthy teeth as decayed; specificity (TN/(TN+FP)) measures exactly that "
                     "among healthy teeth, precision measures it among teeth called decayed. Sensitivity analysis only.",
    }

    extension = {
        "n": n, "seed": SEED,
        "items": item_ci,
        "score_means_bootstrap": means,
        "reliability": reliability,
        "confidence": confidence,
        "ai_experience": experience,
        "key_sensitivity": key_sensitivity,
    }
    (RES / "survey_extension.json").write_text(json.dumps(extension, indent=2))

    # ---------------- figure ----------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = [it.id for it in ITEMS]
    pct = [item_ci[i]["pct"] for i in ids]
    lo = [item_ci[i]["pct"] - item_ci[i]["wilson95_pct"][0] for i in ids]
    hi = [item_ci[i]["wilson95_pct"][1] - item_ci[i]["pct"] for i in ids]
    colors = ["#4C72B0" if i.startswith("T") else "#DD8452" for i in ids]
    labels = [f"{i}  {item_ci[i]['topic']}" for i in ids]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    y = np.arange(len(ids))[::-1]
    ax.barh(y, pct, xerr=[lo, hi], color=colors, alpha=0.85, capsize=3)
    ax.axvline(20, ls="--", color="#555", lw=1)
    ax.text(20.5, len(ids) - 0.4, "chance for single-answer items (20%)", fontsize=7.5, color="#555", va="top")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Fully correct responses, % (95% Wilson CI), n = 100")
    ax.set_xlim(0, 60)
    ax.set_title("Survey items: theory (blue, select all) and applied (orange, single answer)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "survey_items.png", dpi=200)
    print(json.dumps({"reproduction_items_matching": reproduction["n_items_matching_published_within_0.5pt"],
                      "kr20": reliability["kr20_strict_12_items"],
                      "conf_vs_score": confidence["mean_confidence_vs_overall_partial"]}, indent=1))


if __name__ == "__main__":
    main()
