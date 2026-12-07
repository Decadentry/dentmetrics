"""Simulation studies of metric behaviour (all synthetic; no patient data).

1. prevalence: how accuracy, PPV, NPV, F1, MCC, AUROC and AUPRC change with prevalence for a fixed model.
2. dice_iou_ranking: how often mean DSC and mean IoU disagree on which of two methods is better.
3. proportion_ci_coverage: exact coverage of Wald / Wilson / Clopper-Pearson / Jeffreys intervals for sensitivity.
4. cluster_coverage: coverage of tooth-level Wilson vs patient-level cluster bootstrap CIs when teeth are clustered.
5. consistency: validation of the reported-metric consistency checker (recovery, uniqueness, typo detection).
6. detection_threshold: how mAP depends on IoU threshold and interpolation for one set of detections.

Outputs results/sim_*.json and docs/figures/{prevalence,cluster_coverage}.png.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from dentmetrics import ConfusionMatrix
from dentmetrics.consistency import check
from dentmetrics.detection import COCO_THRESHOLDS, Box, mean_average_precision
from dentmetrics.intervals import proportion_ci
from dentmetrics.ranking import auroc, average_precision

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
SEED = 20261206


def save(name: str, obj: dict) -> None:
    (RES / name).write_text(json.dumps(obj, indent=2, default=float))


# ---------------------------------------------------------------- 1
def sim_prevalence() -> dict:
    """One binormal score model (equal variance) at one fixed threshold, applied at several prevalences.

    d' = 2 * Phi^-1(0.90) and threshold d'/2 give sensitivity = specificity = 0.90 in expectation; all
    threshold metrics below are computed from the simulated, thresholded scores.
    """
    rng = np.random.default_rng(SEED)
    prevalences = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
    target = 0.90
    d_prime = float(2 * stats.norm.ppf(target))
    thr = d_prime / 2
    n = 200_000
    rows = []
    for prev in prevalences:
        n_pos = int(round(prev * n))
        y = np.r_[np.ones(n_pos), np.zeros(n - n_pos)].astype(int)
        s = rng.normal(d_prime * y, 1.0)
        cm = ConfusionMatrix.from_labels(y, s >= thr)
        rows.append({
            "prevalence": prev,
            "fixed_threshold_model": {"sensitivity": cm.sensitivity, "specificity": cm.specificity, "accuracy": cm.accuracy,
                                      "balanced_accuracy": cm.balanced_accuracy, "ppv": cm.ppv, "npv": cm.npv,
                                      "f1": cm.f1, "mcc": cm.mcc},
            "all_negative_accuracy": 1 - prev,
            "score_model": {"auroc": auroc(y, s), "auprc": average_precision(y, s), "auprc_random_baseline": prev},
        })
    return {"seed": SEED, "target_sensitivity_specificity": target, "binormal_d_prime": d_prime, "threshold": thr,
            "theoretical_auroc": float(stats.norm.cdf(d_prime / np.sqrt(2))), "n_per_prevalence": n,
            "design": "same simulated scores give the threshold metrics (score >= d'/2) and the threshold-free metrics",
            "rows": rows}


# ---------------------------------------------------------------- 2
def sim_dice_iou(n_scen: int = 20000, n_img: int = 40) -> dict:
    rng = np.random.default_rng(SEED + 2)

    def draw(mean, kappa, fail):
        a, b = mean * kappa, (1 - mean) * kappa
        d = rng.beta(a, b, n_img)
        f = rng.random(n_img) < fail
        d[f] = rng.uniform(0, 0.3, f.sum())
        return d

    disagree = 0
    close = close_dis = 0
    for _ in range(n_scen):
        da = draw(rng.uniform(0.6, 0.95), rng.uniform(5, 100), rng.uniform(0, 0.2))
        db = draw(rng.uniform(0.6, 0.95), rng.uniform(5, 100), rng.uniform(0, 0.2))
        md = da.mean() - db.mean()
        mj = (da / (2 - da)).mean() - (db / (2 - db)).mean()
        dis = np.sign(md) != np.sign(mj)
        disagree += dis
        if abs(md) < 0.02:
            close += 1
            close_dis += dis
    # per-image: monotonic transform, never disagrees
    x = rng.uniform(0, 1, 100000)
    y = rng.uniform(0, 1, 100000)
    per_image_dis = int(np.sum(np.sign(x - y) != np.sign(x / (2 - x) - y / (2 - y))))
    return {"seed": SEED + 2, "n_scenarios": n_scen, "images_per_method": n_img,
            "pct_mean_dsc_vs_mean_iou_rank_disagree": 100 * disagree / n_scen,
            "n_close_pairs_abs_mean_dsc_diff_lt_0.02": close,
            "pct_disagree_among_close_pairs": 100 * close_dis / close if close else None,
            "per_image_disagreements_in_100000_pairs": per_image_dis,
            "design": "per-image DSC ~ Beta(mean*kappa, (1-mean)*kappa), mean U(0.6,0.95), kappa U(5,100), "
                      "failure share U(0,0.2) with DSC U(0,0.3)"}


# ---------------------------------------------------------------- 3
def exact_coverage() -> dict:
    out = []
    for n in (10, 20, 50, 100, 200):
        for p in (0.5, 0.8, 0.9, 0.95, 0.99):
            pmf = stats.binom.pmf(np.arange(n + 1), n, p)
            row = {"n_positive": n, "true_sensitivity": p}
            for m in ("wald", "wilson", "clopper-pearson", "jeffreys"):
                cov = 0.0
                for k in range(n + 1):
                    ci = proportion_ci(k, n, 0.95, m)
                    if ci.lower <= p <= ci.upper:
                        cov += pmf[k]
                row[m] = float(cov)
            out.append(row)
    summary = {m: {"mean": float(np.mean([r[m] for r in out])), "min": float(np.min([r[m] for r in out]))}
               for m in ("wald", "wilson", "clopper-pearson", "jeffreys")}
    return {"nominal": 0.95, "rows": out, "summary": summary, "method": "exact binomial enumeration"}


# ---------------------------------------------------------------- 4
def sim_cluster(reps: int = 1000, n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(SEED + 4)
    mu = np.log(0.8 / 0.2)
    rows = []
    for sigma in (0.0, 1.0, 2.0):
        # marginal sensitivity
        u = rng.normal(0, sigma, 2_000_000)
        true_sens = float(np.mean(1 / (1 + np.exp(-(mu + u)))))
        for n_pat in (30, 100):
            for teeth in (4, 12):
                cov_w = cov_b = 0
                width_w, width_b = [], []
                for _ in range(reps):
                    ui = rng.normal(0, sigma, n_pat)
                    pos = rng.binomial(teeth, 0.3, n_pat)  # positive teeth per patient
                    pdet = 1 / (1 + np.exp(-(mu + ui)))
                    tp = rng.binomial(pos, pdet)
                    k, n = int(tp.sum()), int(pos.sum())
                    if n == 0:
                        continue
                    ci = proportion_ci(k, n, 0.95, "wilson")
                    cov_w += ci.lower <= true_sens <= ci.upper
                    width_w.append(ci.upper - ci.lower)
                    idx = rng.integers(0, n_pat, (n_boot, n_pat))
                    num, den = tp[idx].sum(1), pos[idx].sum(1)
                    est = num[den > 0] / den[den > 0]
                    lo, hi = np.quantile(est, [0.025, 0.975])
                    cov_b += lo <= true_sens <= hi
                    width_b.append(hi - lo)
                rows.append({"sigma_patient_logit": sigma, "true_sensitivity": true_sens, "patients": n_pat,
                             "teeth_per_patient": teeth, "reps": reps,
                             "coverage_wilson_tooth_level": cov_w / reps, "coverage_cluster_bootstrap": cov_b / reps,
                             "mean_width_wilson": float(np.mean(width_w)), "mean_width_cluster_bootstrap": float(np.mean(width_b)),
                             "monte_carlo_se_at_0.95": float(np.sqrt(0.95 * 0.05 / reps))})
    return {"seed": SEED + 4, "nominal": 0.95, "n_boot": n_boot,
            "design": "each tooth positive w.p. 0.3; detection logit = logit(0.8) + u_patient, u ~ N(0, sigma^2); "
                      "the patient-level percentile bootstrap is vectorised here (same algorithm as "
                      "dentmetrics.intervals.cluster_bootstrap_ci, checked in tests/test_intervals.py)", "rows": rows}


# ---------------------------------------------------------------- 5
def sim_consistency(n_mat: int = 1000) -> dict:
    rng = np.random.default_rng(SEED + 5)
    sets = {
        "A_sens_spec_acc_pct1": (("sensitivity", "specificity", "accuracy"), 1, True),
        "B_sens_spec_ppv_acc_pct1": (("sensitivity", "specificity", "ppv", "accuracy"), 1, True),
        "C_six_metrics_frac2": (("sensitivity", "specificity", "ppv", "npv", "accuracy", "f1"), 2, False),
    }
    out = {}
    mats = []
    while len(mats) < n_mat:
        n = int(rng.integers(50, 1001))
        prev = rng.uniform(0.05, 0.6)
        pos = int(round(prev * n))
        if pos < 3 or n - pos < 3:
            continue
        tp = rng.binomial(pos, rng.uniform(0.5, 0.99))
        tn = rng.binomial(n - pos, rng.uniform(0.5, 0.99))
        cm = ConfusionMatrix(int(tp), int(n - pos - tn), int(pos - tp), int(tn))
        if not np.isfinite(cm.ppv) or not np.isfinite(cm.npv):
            continue
        mats.append(cm)

    def fmt(v, d, pct):
        return f"{100 * v:.{d}f}%" if pct else f"{v:.{d}f}"

    for name, (keys, dec, pct) in sets.items():
        t0 = time.time()
        found = unique = 0
        nsol = []
        for cm in mats:
            rep = {k: fmt(getattr(cm, k), dec, pct) for k in keys}
            r = check(cm.n, rep, limit=10**7, leave_one_out=False)
            found += (cm.tp, cm.fp, cm.fn, cm.tn) in r.solutions
            unique += r.n_solutions == 1
            nsol.append(r.n_solutions)
        out[name] = {"metrics": list(keys), "decimals": dec, "percent": pct, "n_matrices": len(mats),
                     "sanity_pct_true_matrix_among_solutions": 100 * found / len(mats), "pct_unique_solution": 100 * unique / len(mats),
                     "median_solutions": float(np.median(nsol)), "p90_solutions": float(np.percentile(nsol, 90)),
                     "seconds": round(time.time() - t0, 1)}
    # typo detection: accuracy shifted by delta percentage points (set B)
    typo = {}
    keys = ("sensitivity", "specificity", "ppv", "accuracy")
    sub = mats[:500]
    for delta in (0.2, 0.5, 1.0, 2.0, 5.0):
        det = tot = 0
        for cm in sub:
            acc = 100 * cm.accuracy + delta
            if acc > 100:
                acc = 100 * cm.accuracy - delta
            rep = {k: fmt(getattr(cm, k), 1, True) for k in keys}
            rep["accuracy"] = f"{acc:.1f}%"
            r = check(cm.n, rep, limit=1, leave_one_out=False)
            det += not r.consistent
            tot += 1
        typo[str(delta)] = 100 * det / tot
    out["typo_detection_set_B_accuracy_shift_pct_detected"] = typo
    out["seed"] = SEED + 5
    out["design"] = "n U{50..1000}, prevalence U(0.05,0.6), sensitivity and specificity U(0.5,0.99) (binomial draws)"
    return out


# ---------------------------------------------------------------- 6
def sim_detection() -> dict:
    rng = np.random.default_rng(SEED + 6)
    classes = ["radicular_cyst", "keratocyst", "ameloblastoma"]
    refs, preds = [], []
    for i in range(200):
        img = f"scan{i:03d}"
        for _ in range(rng.integers(1, 4)):
            lab = classes[rng.integers(0, 3)]
            c = rng.uniform(20, 80, 3)
            size = rng.uniform(5, 20, 3)
            box = tuple(np.r_[c - size / 2, c + size / 2])
            refs.append(Box(img, lab, box))
            if rng.random() < 0.85:  # detected
                jit = rng.normal(0, 0.05, 6) * np.r_[size, size]
                pb = np.r_[c - size / 2, c + size / 2] + jit
                pb[3:] = np.maximum(pb[3:], pb[:3] + 0.5)
                plab = lab if rng.random() > 0.1 else classes[rng.integers(0, 3)]
                preds.append(Box(img, plab, tuple(pb), float(rng.beta(5, 2))))
        for _ in range(rng.poisson(0.5)):  # false positives
            c = rng.uniform(20, 80, 3)
            size = rng.uniform(5, 15, 3)
            preds.append(Box(img, classes[rng.integers(0, 3)], tuple(np.r_[c - size / 2, c + size / 2]), float(rng.beta(2, 5))))
    out = {"n_images": 200, "n_reference_boxes": len(refs), "n_predicted_boxes": len(preds), "seed": SEED + 6}
    for method in ("all", "coco"):
        for name, th in (("mAP@0.50", (0.5,)), ("mAP@0.75", (0.75,)), ("mAP@0.50:0.95", COCO_THRESHOLDS)):
            out[f"{name} ({method}-point)"] = mean_average_precision(preds, refs, th, method)["map"]
    return out


def main() -> None:
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    t = time.time()
    prev = sim_prevalence()
    save("sim_prevalence.json", prev)
    save("sim_dice_iou_ranking.json", sim_dice_iou())
    save("sim_proportion_ci_coverage.json", exact_coverage())
    clus = sim_cluster()
    save("sim_cluster_coverage.json", clus)
    save("sim_consistency.json", sim_consistency())
    save("sim_detection_threshold.json", sim_detection())

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pv = [r["prevalence"] for r in prev["rows"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    series = [("accuracy", "fixed_threshold_model", "Accuracy", "-"), ("ppv", "fixed_threshold_model", "PPV (precision)", "-"),
              ("f1", "fixed_threshold_model", "F1", "-"), ("mcc", "fixed_threshold_model", "MCC", "-"),
              ("auroc", "score_model", "AUROC", "--"), ("auprc", "score_model", "AUPRC", "--")]
    for key, grp, lab, ls in series:
        ax.plot(pv, [r[grp][key] for r in prev["rows"]], ls, marker="o", ms=3, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("Prevalence (log scale)")
    ax.set_ylabel("Metric value")
    ax.set_title(f"Same model and threshold, different prevalence (sens = spec = 0.90; binormal d' = {prev['binormal_d_prime']:.2f})", fontsize=8.5)
    ax.legend(fontsize=7.5, ncol=2)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(FIG / "prevalence.png", dpi=200)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rows = clus["rows"]
    labels = [f"σ={r['sigma_patient_logit']:.0f}\n{r['patients']}p×{r['teeth_per_patient']}t" for r in rows]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["coverage_wilson_tooth_level"] for r in rows], 0.4, label="Wilson, teeth as independent")
    ax.bar(x + 0.2, [r["coverage_cluster_bootstrap"] for r in rows], 0.4, label="Patient-level cluster bootstrap")
    ax.axhline(0.95, color="k", lw=1, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Coverage of 95% CI")
    ax.set_title("Tooth-level sensitivity CIs with clustered teeth", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "cluster_coverage.png", dpi=200)
    print(f"done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
