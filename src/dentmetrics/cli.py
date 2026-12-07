"""Command-line interface: ``dentmetrics <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .confusion import ConfusionMatrix, ppv_at_prevalence
from .consistency import SUPPORTED, check
from .guide import METRICS, TASKS, explain, suggest
from .overlap import aggregate, dice, hausdorff, iou
from .ranking import auprc_ci, auroc_delong, brier, expected_calibration_error

DISCLAIMER = "Research and education use only; not a medical device."


def _clean(obj):
    """Replace NaN/inf by None so that --json output is strict JSON."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _json(obj) -> str:
    return json.dumps(_clean(obj), indent=2, allow_nan=False)


def _dump(obj, as_json: bool) -> None:
    if as_json:
        print(_json(obj))
        return
    _pretty(obj)


def _pretty(obj, indent: int = 0) -> None:
    pad = " " * indent
    for k, v in obj.items():
        if isinstance(v, dict) and {"estimate", "lower", "upper"} <= set(v):
            print(f"{pad}{k:<18} {v['estimate']:.4f}  ({v['lower']:.4f} to {v['upper']:.4f}, {v['method']})")
        elif isinstance(v, dict) and "estimate" in v:
            print(f"{pad}{k:<18} {v['estimate']:.4f}")
        elif isinstance(v, dict):
            print(f"{pad}{k}:")
            _pretty(v, indent + 2)
        else:
            print(f"{pad}{k:<18} {v}")


def cmd_cm(a) -> int:
    if a.n_boot < 1:
        raise ValueError("--n-boot must be at least 1")
    cm = ConfusionMatrix(a.tp, a.fp, a.fn, a.tn)
    rep = cm.report(level=a.level, method=a.ci, n_boot=a.n_boot, seed=a.seed)
    if a.prevalence is not None:
        if not 0 < a.prevalence < 1:
            raise ValueError("--prevalence must be in (0, 1)")
        rep["at_target_prevalence"] = {
            "prevalence": a.prevalence,
            "ppv": ppv_at_prevalence(cm.sensitivity, cm.specificity, a.prevalence),
        }
    rep["note"] = "sensitivity = recall; ppv = precision. " + DISCLAIMER
    _dump(rep, a.json)
    return 0


def _parse_pairs(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        if "=" not in it:
            raise ValueError(f"expected metric=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def cmd_check(a) -> int:
    res = check(a.n, _parse_pairs(a.metrics), n_pos=a.n_pos, mode=a.rounding, limit=a.limit)
    d = res.as_dict()
    if a.json:
        print(_json(d))
    else:
        status = "CONSISTENT" if res.consistent else "INCONSISTENT"
        print(f"{status}: {res.n_solutions} confusion matrices with n={res.n} match all reported values ({res.mode} rounding)")
        for s in res.solutions:
            print(f"  TP={s[0]} FP={s[1]} FN={s[2]} TN={s[3]}")
        if res.truncated:
            print(f"  ... (showing {len(res.solutions)})")
        for k, v in res.leave_one_out.items():
            print(f"  without {k}: {v} matching matrices")
    return 0 if res.consistent else 3


def _read_scores(path: str) -> tuple[np.ndarray, np.ndarray]:
    arr = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    names = arr.dtype.names or ()
    if "y" not in names or "score" not in names:
        raise ValueError("CSV needs a comma-separated header with columns 'y' and 'score'")
    y, s = arr["y"].astype(float), arr["score"].astype(float)
    if y.size == 0:
        raise ValueError("CSV has no data rows")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("column 'y' must contain only 0 and 1 (no missing values)")
    if not np.all(np.isfinite(s)):
        raise ValueError("column 'score' has missing or non-finite values")
    if y.min() == y.max():
        raise ValueError("both classes (y = 0 and y = 1) are needed for AUROC/AUPRC")
    return y.astype(int), s


def cmd_scores(a) -> int:
    if a.n_boot < 1:
        raise ValueError("--n-boot must be at least 1")
    y, s = _read_scores(a.csv)
    out = {"n": int(y.size), "prevalence": float(y.mean()),
           "auroc": auroc_delong(y, s, a.level).as_dict(),
           "auprc": auprc_ci(y, s, a.level, n_boot=a.n_boot, seed=a.seed).as_dict()}
    if np.all((s >= 0) & (s <= 1)):
        out["brier"] = {"estimate": brier(y, s)}
        out["ece_10bins"] = {"estimate": expected_calibration_error(y, s)}
    if a.threshold is not None:
        cm = ConfusionMatrix.from_labels(y, s >= a.threshold)
        out["at_threshold"] = {"threshold": a.threshold, **{k: round(v, 6) for k, v in cm.metrics().items()}}
    _dump(out, a.json)
    return 0


def _load_mask(path: str) -> np.ndarray:
    if not str(path).endswith(".npy"):
        raise ValueError(f"{path}: masks must be .npy files")
    m = np.load(path, allow_pickle=False)
    if m.dtype != bool:
        if not np.all(np.isfinite(m)) or not np.all(np.isin(m, (0, 1))):
            raise ValueError(f"{Path(path).name}: mask must be binary (0/1 or bool); threshold probability maps first")
        m = m.astype(bool)
    return m


def cmd_overlap(a) -> int:
    if len(a.pred) != len(a.ref):
        raise ValueError("give the same number of --pred and --ref files")
    preds = [_load_mask(p) for p in a.pred]
    refs = [_load_mask(r) for r in a.ref]
    per = []
    for p, r, name in zip(preds, refs, a.pred, strict=True):
        if p.shape != r.shape:
            raise ValueError(f"{Path(name).name}: shape mismatch {p.shape} vs {r.shape}")
        row = {"file": Path(name).name, "dice": dice(p, r), "iou": iou(p, r)}
        row["hd95_px"] = hausdorff(p, r, 95) if (p.any() and r.any()) else "undefined (empty mask)"
        per.append(row)
    out = {"per_case": per, "summary": aggregate(preds, refs),
           "note": "HD95 = max of the two directed 95th-percentile surface distances (MONAI convention), in pixels; "
                   "undefined when either mask is empty."}
    if a.json:
        print(_json(out))
    else:
        for row in per:
            print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        _pretty(out["summary"])
    return 0


def cmd_explain(a) -> int:
    if a.metric is None:
        for k, m in METRICS.items():
            print(f"{k:<18} {m.name}")
        return 0
    m = explain(a.metric)
    print(f"{m.name}" + (f"  (also: {', '.join(m.synonyms)})" if m.synonyms else ""))
    print(f"  formula : {m.formula}")
    print(f"  meaning : {m.plain}")
    print(f"  use for : {m.use_for}")
    print(f"  pitfall : {m.pitfalls}")
    return 0


def cmd_guide(a) -> int:
    if a.task is None:
        for k, t in TASKS.items():
            print(f"{k:<15} {t.name}")
        return 0
    t = suggest(a.task)
    print(t.name)
    print(f"  unit of analysis : {t.unit}")
    print(f"  report           : {', '.join(METRICS[m].name for m in t.core)}")
    print(f"  also consider    : {', '.join(METRICS[m].name for m in t.add)}")
    print(f"  avoid            : {t.avoid}")
    print(f"  note             : {t.note}")
    return 0


def cmd_survey(a) -> int:
    from .survey import load_survey, score, summarise

    if not str(a.xlsx).lower().endswith(".xlsx"):
        raise ValueError("survey needs the .xlsx file from Zenodo (python scripts/download_survey.py)")
    s = summarise(score(load_survey(a.xlsx)))
    if a.json:
        print(_json(s))
    else:
        print(f"n = {s['n']}")
        for k, v in s["items"].items():
            part = "" if v["partial_pct"] is None else f"  partial {v['partial_pct']:.0f}%"
            print(f"  {k} {v['topic']:<62} correct {v['correct_pct']:.0f}%{part}  incorrect {v['incorrect_pct']:.0f}%")
        for k in ("theory_partial", "applied", "overall_partial", "overall_strict"):
            d = s[k]
            print(f"  {k:<16} mean {d['mean_pct']:.1f}%  SD {d['sd_pct']:.1f}%  median {d['median_pct']:.1f}%  IQR {d['iqr_pct']:.1f}%")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dentmetrics", description="Task-aware performance metrics for dental AI. " + DISCLAIMER)
    p.add_argument("--version", action="version", version=f"dentmetrics {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("cm", help="metrics with CIs from a 2x2 confusion matrix")
    for k in ("tp", "fp", "fn", "tn"):
        c.add_argument(f"--{k}", type=int, required=True)
    c.add_argument("--ci", default="wilson", choices=["wilson", "clopper-pearson", "jeffreys", "wald"])
    c.add_argument("--level", type=float, default=0.95)
    c.add_argument("--prevalence", type=float, help="also give PPV at this target prevalence")
    c.add_argument("--n-boot", type=int, default=2000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_cm)

    k = sub.add_parser("check", help="are reported (rounded) metrics consistent with an integer confusion matrix?")
    k.add_argument("--n", type=int, required=True, help="total number of cases")
    k.add_argument("--n-pos", type=int, help="number of reference-positive cases, if reported")
    k.add_argument("metrics", nargs="+", help=f"metric=value pairs, e.g. sensitivity=85.3%% ppv=0.71; metrics: {', '.join(SUPPORTED)}")
    k.add_argument("--rounding", default="round", choices=["round", "truncate", "either"])
    k.add_argument("--limit", type=int, default=20)
    k.add_argument("--json", action="store_true")
    k.set_defaults(func=cmd_check)

    s = sub.add_parser("scores", help="AUROC (DeLong), AUPRC, Brier, ECE from a CSV with columns y,score")
    s.add_argument("csv")
    s.add_argument("--threshold", type=float)
    s.add_argument("--level", type=float, default=0.95)
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_scores)

    o = sub.add_parser("overlap", help="Dice, IoU, HD95 for .npy masks (mean-of-cases and pooled)")
    o.add_argument("--pred", nargs="+", required=True)
    o.add_argument("--ref", nargs="+", required=True)
    o.add_argument("--json", action="store_true")
    o.set_defaults(func=cmd_overlap)

    e = sub.add_parser("explain", help="plain-language explanation of a metric (no argument: list)")
    e.add_argument("metric", nargs="?")
    e.set_defaults(func=cmd_explain)

    g = sub.add_parser("guide", help="metric set for a task (no argument: list tasks)")
    g.add_argument("task", nargs="?")
    g.set_defaults(func=cmd_guide)

    v = sub.add_parser("survey", help="score the open survey data of Ramani et al. (Int Dent J 2026)")
    v.add_argument("xlsx")
    v.add_argument("--json", action="store_true")
    v.set_defaults(func=cmd_survey)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        return int(a.func(a))
    except (ValueError, KeyError, OSError) as exc:
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"dentmetrics: error: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
