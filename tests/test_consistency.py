import numpy as np
import pytest

from dentmetrics import ConfusionMatrix
from dentmetrics.consistency import Reported, check


def _fmt(v, d, pct):
    return f"{100 * v:.{d}f}%" if pct else f"{v:.{d}f}"


def test_parse():
    r = Reported.parse("85.3%")
    assert r.percent and r.decimals == 1
    r = Reported.parse("0.85")
    assert not r.percent and r.decimals == 2
    assert Reported.parse("85").percent


def test_true_matrix_always_recovered():
    rng = np.random.default_rng(0)
    for _ in range(40):
        n = int(rng.integers(30, 400))
        pos = int(rng.integers(1, n))
        tp = int(rng.integers(0, pos + 1))
        tn = int(rng.integers(0, n - pos + 1))
        cm = ConfusionMatrix(tp, n - pos - tn, pos - tp, tn)
        rep = {k: _fmt(getattr(cm, k), 1, True) for k in ("sensitivity", "specificity", "accuracy")
               if np.isfinite(getattr(cm, k))}
        res = check(n, rep, limit=100000)
        assert res.consistent
        assert (cm.tp, cm.fp, cm.fn, cm.tn) in res.solutions


def test_unique_reconstruction():
    cm = ConfusionMatrix(85, 12, 15, 288)
    rep = {"sensitivity": "85.0%", "specificity": "96.0%", "ppv": "87.6%", "accuracy": "93.3%"}
    res = check(400, rep)
    assert res.n_solutions == 1
    assert res.solutions[0] == (cm.tp, cm.fp, cm.fn, cm.tn)


def test_inconsistent_and_leave_one_out():
    rep = {"sensitivity": "85.0%", "specificity": "96.0%", "ppv": "87.6%", "accuracy": "95.3%"}
    res = check(400, rep)
    assert not res.consistent
    assert res.leave_one_out["accuracy"] > 0
    assert res.leave_one_out["ppv"] == 0


def test_synonyms_and_errors():
    res = check(100, {"recall": "0.80", "precision": "0.80"}, n_pos=50)
    assert res.consistent
    with pytest.raises(ValueError):
        check(100, {"recall": "0.8", "sensitivity": "0.8"})
    with pytest.raises(ValueError):
        check(100, {"auroc": "0.8"})
    with pytest.raises(ValueError):
        check(0, {"sensitivity": "0.8"})
    with pytest.raises(ValueError):
        check(10, {"sensitivity": "0.8"}, n_pos=11)
    with pytest.raises(ValueError):
        Reported(0.8, 1).bounds("ceil")


def test_rounding_modes():
    # 2/3 = 0.6667: truncated to 66.6% is not a rounded value
    assert not check(3, {"sensitivity": "66.6%"}, n_pos=3).consistent
    assert check(3, {"sensitivity": "66.6%"}, n_pos=3, mode="truncate").consistent
    assert check(3, {"sensitivity": "66.6%"}, n_pos=3, mode="either").consistent
