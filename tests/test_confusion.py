import math

import numpy as np
import pytest
from sklearn import metrics as skm

from dentmetrics import ConfusionMatrix, npv_at_prevalence, ppv_at_prevalence
from dentmetrics.confusion import clustered_interval


def test_basic_values():
    cm = ConfusionMatrix(tp=40, fp=10, fn=10, tn=40)
    assert cm.n == 100
    assert cm.sensitivity == pytest.approx(0.8)
    assert cm.recall == cm.sensitivity
    assert cm.precision == cm.ppv == pytest.approx(0.8)
    assert cm.specificity == pytest.approx(0.8)
    assert cm.accuracy == pytest.approx(0.8)
    assert cm.balanced_accuracy == pytest.approx(0.8)
    assert cm.f1 == pytest.approx(0.8)
    assert cm.mcc == pytest.approx(0.6)
    assert cm.youden == pytest.approx(0.6)
    assert cm.lr_pos == pytest.approx(4.0)
    assert cm.dor == pytest.approx(16.0)
    assert cm.jaccard == pytest.approx(cm.f1 / (2 - cm.f1))


def test_against_sklearn():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.integers(0, 2, 200)
        p = rng.integers(0, 2, 200)
        cm = ConfusionMatrix.from_labels(y, p)
        assert cm.f1 == pytest.approx(skm.f1_score(y, p))
        assert cm.mcc == pytest.approx(skm.matthews_corrcoef(y, p))
        assert cm.balanced_accuracy == pytest.approx(skm.balanced_accuracy_score(y, p))
        assert cm.precision == pytest.approx(skm.precision_score(y, p))
        assert cm.recall == pytest.approx(skm.recall_score(y, p))
        assert cm.jaccard == pytest.approx(skm.jaccard_score(y, p))


def test_zero_denominators_are_nan():
    cm = ConfusionMatrix(0, 0, 0, 10)
    assert math.isnan(cm.sensitivity)
    assert math.isnan(cm.ppv)
    assert math.isnan(cm.mcc)
    assert cm.specificity == 1.0


def test_invalid_counts():
    with pytest.raises(ValueError):
        ConfusionMatrix(-1, 0, 0, 0)
    with pytest.raises(ValueError):
        ConfusionMatrix(1.5, 0, 0, 0)
    with pytest.raises(ValueError):
        ConfusionMatrix.from_labels([1, 0], [1])


def test_report_structure_and_ci_contains_estimate():
    rep = ConfusionMatrix(45, 5, 15, 135).report(n_boot=300)
    for k, v in rep["metrics"].items():
        if "lower" in v:
            assert v["lower"] <= v["estimate"] <= v["upper"], k
    assert rep["counts"]["n"] == 200
    assert rep["metrics"]["sensitivity"]["method"] == "wilson"
    assert rep["metrics"]["f1"]["method"] == "percentile bootstrap"


def test_bayes_ppv_matches_counts():
    cm = ConfusionMatrix(90, 90, 10, 810)  # prevalence 0.1, sens 0.9, spec 0.9
    assert ppv_at_prevalence(0.9, 0.9, 0.1) == pytest.approx(cm.ppv)
    assert npv_at_prevalence(0.9, 0.9, 0.1) == pytest.approx(cm.npv)
    assert ppv_at_prevalence(0.9, 0.9, 0.01) < 0.1


def test_from_rates_roundtrip():
    cm = ConfusionMatrix.from_rates(0.85, 0.9, 100, 300)
    assert (cm.tp, cm.fn, cm.tn, cm.fp) == (85, 15, 270, 30)


def test_clustered_interval_wider_with_correlated_clusters():
    rng = np.random.default_rng(3)
    clusters = np.repeat(np.arange(60), 8)
    patient_effect = rng.normal(0, 2.0, 60)[clusters]
    y = np.ones(clusters.size)
    pred = (patient_effect + rng.normal(0, 0.5, clusters.size)) > -1
    ci_c = clustered_interval(y, pred, clusters, "sensitivity", n_boot=500)
    ci_naive = ConfusionMatrix.from_labels(y, pred).interval("sensitivity")
    assert (ci_c.upper - ci_c.lower) > (ci_naive.upper - ci_naive.lower)
