import numpy as np
import pytest
from scipy import stats

from dentmetrics.intervals import bootstrap_ci, clopper_pearson, cluster_bootstrap_ci, jeffreys, proportion_ci, wald, wilson


def test_wilson_known_value():
    # Wilson 95% for 81/263 (Newcombe 1998 example): 0.2553 to 0.3662
    ci = wilson(81, 263)
    assert ci.lower == pytest.approx(0.2553, abs=1e-4)
    assert ci.upper == pytest.approx(0.3662, abs=1e-4)


def test_clopper_pearson_matches_scipy():
    r = stats.binomtest(7, 20).proportion_ci(confidence_level=0.95, method="exact")
    ci = clopper_pearson(7, 20)
    assert ci.lower == pytest.approx(r.low)
    assert ci.upper == pytest.approx(r.high)


def test_wilson_matches_scipy():
    r = stats.binomtest(7, 20).proportion_ci(confidence_level=0.9, method="wilson")
    ci = wilson(7, 20, 0.9)
    assert ci.lower == pytest.approx(r.low)
    assert ci.upper == pytest.approx(r.high)


@pytest.mark.parametrize("fn", [wilson, clopper_pearson, jeffreys, wald])
def test_edges(fn):
    lo = fn(0, 10)
    hi = fn(10, 10)
    assert lo.lower == 0.0 and lo.estimate == 0.0
    assert hi.upper == 1.0 and hi.estimate == 1.0
    assert np.isnan(fn(0, 0).estimate)


def test_bad_inputs():
    with pytest.raises(ValueError):
        wilson(5, 3)
    with pytest.raises(ValueError):
        wilson(1, 3, level=1.5)
    with pytest.raises(ValueError):
        proportion_ci(1, 3, method="magic")


def test_bootstrap_deterministic():
    x = np.arange(50.0)
    a = bootstrap_ci(np.mean, x, n_boot=200, seed=5)
    b = bootstrap_ci(np.mean, x, n_boot=200, seed=5)
    assert a == b
    assert a.lower < 24.5 < a.upper


def test_cluster_bootstrap_validates():
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(np.mean, np.arange(5.0), [1, 2])


def test_cluster_bootstrap_matches_vectorised_patient_resampling():
    # the simulation in experiments/run_simulations.py resamples patients in one vectorised draw
    rng = np.random.default_rng(3)
    pos = rng.integers(1, 5, 30)
    tp = rng.binomial(pos, 0.7)
    rows = np.concatenate([[1] * t + [0] * (p - t) for t, p in zip(tp, pos, strict=True)]).astype(float)
    clusters = np.repeat(np.arange(30), pos)
    ci = cluster_bootstrap_ci(np.mean, rows, clusters, n_boot=500, seed=11)
    idx = np.random.default_rng(11).integers(0, 30, (500, 30))
    est = tp[idx].sum(1) / pos[idx].sum(1)
    lo, hi = np.quantile(est, [0.025, 0.975])
    assert abs(ci.lower - lo) < 1e-12 and abs(ci.upper - hi) < 1e-12


def test_bootstrap_reports_dropped_replicates():
    data = np.array([0, 0, 0, 0, 1.0])
    ci = bootstrap_ci(lambda a: a.sum() / a.sum() if a.sum() else float("nan"), data, n_boot=200, seed=0)
    assert "dropped" in ci.method
    with pytest.raises(ValueError):
        bootstrap_ci(np.mean, data, n_boot=0)
