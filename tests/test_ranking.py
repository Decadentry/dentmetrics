import numpy as np
import pytest
from sklearn import metrics as skm

from dentmetrics.ranking import (
    auprc_ci,
    auroc,
    auroc_delong,
    average_precision,
    brier,
    calibration_intercept_slope,
    expected_calibration_error,
    pr_curve,
    roc_curve,
)


def _data(seed=0, n=300, ties=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = rng.normal(y * 1.0, 1.0)
    if ties:
        s = np.round(s, 1)
    return y, s


@pytest.mark.parametrize("ties", [False, True])
def test_auroc_and_ap_match_sklearn(ties):
    y, s = _data(ties=ties)
    assert auroc(y, s) == pytest.approx(skm.roc_auc_score(y, s))
    assert average_precision(y, s) == pytest.approx(skm.average_precision_score(y, s))


def test_curves_match_sklearn():
    y, s = _data(2)
    fpr, tpr, _ = roc_curve(y, s)
    f2, t2, _ = skm.roc_curve(y, s, drop_intermediate=False)
    assert np.allclose(fpr, f2) and np.allclose(tpr, t2)
    p, r, _ = pr_curve(y, s)
    assert p.shape == r.shape and r[-1] == 1.0


def test_delong_ci_contains_estimate_and_known_se():
    y, s = _data(3, n=400)
    ci = auroc_delong(y, s)
    assert ci.lower < ci.estimate < ci.upper
    assert ci.estimate == pytest.approx(skm.roc_auc_score(y, s))
    # DeLong SE should be close to the bootstrap SE
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(400):
        i = rng.integers(0, y.size, y.size)
        boots.append(skm.roc_auc_score(y[i], s[i]))
    width_boot = np.quantile(boots, 0.975) - np.quantile(boots, 0.025)
    assert (ci.upper - ci.lower) == pytest.approx(width_boot, rel=0.25)


def test_perfect_and_degenerate():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert np.isnan(auroc([1, 1], [0.1, 0.2]))
    assert np.isnan(average_precision([0, 0], [0.1, 0.2]))
    with pytest.raises(ValueError):
        auroc([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        auroc([0, 1], [0.1, np.nan])


def test_auprc_ci():
    y, s = _data(4)
    ci = auprc_ci(y, s, n_boot=300)
    assert ci.lower < ci.estimate < ci.upper


def test_brier_ece_calibration():
    rng = np.random.default_rng(5)
    p = rng.uniform(0, 1, 20000)
    y = rng.uniform(0, 1, p.size) < p
    assert brier(y, p) == pytest.approx(skm.brier_score_loss(y, p))
    assert expected_calibration_error(y, p) < 0.02
    cal = calibration_intercept_slope(y, p)
    assert cal["slope"] == pytest.approx(1.0, abs=0.08)
    assert cal["intercept_in_the_large"] == pytest.approx(0.0, abs=0.05)
    # overconfident predictions -> slope < 1
    q = np.clip(0.5 + 1.6 * (p - 0.5), 0.001, 0.999)
    assert calibration_intercept_slope(y, q)["slope"] < 0.8
    with pytest.raises(ValueError):
        brier([0, 1], [0.5, 1.5])
