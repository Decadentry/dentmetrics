import numpy as np
import pytest

from dentmetrics.overlap import aggregate, dice, dice_to_iou, hausdorff, iou, iou_to_dice


def square(n, a, b):
    m = np.zeros((n, n), bool)
    m[a:b, a:b] = True
    return m


def test_dice_iou_known():
    a = np.array([1, 1, 1, 1, 0, 0], bool)
    b = np.array([0, 0, 1, 1, 1, 1], bool)
    assert dice(a, b) == pytest.approx(0.5)
    assert iou(a, b) == pytest.approx(1 / 3)
    assert dice_to_iou(0.5) == pytest.approx(1 / 3)
    assert iou_to_dice(1 / 3) == pytest.approx(0.5)


def test_relation_holds_for_random_masks():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = rng.random((20, 20)) > 0.6
        b = rng.random((20, 20)) > 0.6
        assert iou(a, b) == pytest.approx(dice_to_iou(dice(a, b)))


def test_empty_masks():
    z = np.zeros((5, 5), bool)
    assert dice(z, z) == 1.0
    assert np.isnan(dice(z, z, empty=np.nan))
    assert dice(z, square(5, 1, 3)) == 0.0
    with pytest.raises(ValueError):
        hausdorff(z, square(5, 1, 3))
    with pytest.raises(ValueError):
        dice(z, np.zeros((4, 4)))
    with pytest.raises(ValueError):
        dice_to_iou(1.2)


def test_hausdorff_shift():
    a = square(30, 5, 15)
    b = np.roll(a, 3, axis=0)
    assert hausdorff(a, b, 100) == pytest.approx(3.0)
    assert hausdorff(a, a, 95) == 0.0
    assert hausdorff(a, b, 100, spacing=(0.5, 0.5)) == pytest.approx(1.5)


def test_aggregate_mean_vs_pooled():
    big = square(40, 0, 30)
    small = square(40, 0, 2)
    miss = np.zeros((40, 40), bool)
    miss[10, 10] = True
    res = aggregate([big, miss], [big, small])
    assert res["mean_dice"] == pytest.approx(0.5)
    assert res["pooled_dice"] > 0.95
    assert res["n_cases"] == 2
