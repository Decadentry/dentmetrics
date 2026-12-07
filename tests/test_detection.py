import numpy as np
import pytest

from dentmetrics.detection import COCO_THRESHOLDS, Box, average_precision_det, box_iou, match, mean_average_precision


def test_box_iou():
    assert box_iou((0, 0, 2, 2), (1, 1, 3, 3)) == pytest.approx(1 / 7)
    assert box_iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    assert box_iou((0, 0, 0, 2, 2, 2), (0, 0, 0, 2, 2, 1)) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        box_iou((0, 0, 1, 1), (0, 0, 0, 1, 1, 1))
    with pytest.raises(ValueError):
        Box("a", "x", (0, 0, 0, 1))


def test_perfect_detection_ap_one():
    refs = [Box("i1", "cyst", (0, 0, 10, 10)), Box("i2", "cyst", (5, 5, 20, 20))]
    preds = [Box("i1", "cyst", (0, 0, 10, 10), 0.9), Box("i2", "cyst", (5, 5, 20, 20), 0.8)]
    res = mean_average_precision(preds, refs, COCO_THRESHOLDS)
    assert res["map"] == pytest.approx(1.0)


def test_duplicate_is_false_positive_and_ap_known():
    refs = [Box("i1", "a", (0, 0, 10, 10)), Box("i2", "a", (0, 0, 10, 10))]
    preds = [
        Box("i1", "a", (0, 0, 10, 10), 0.9),  # TP
        Box("i1", "a", (0, 0, 10, 10), 0.8),  # duplicate -> FP
        Box("i2", "a", (0, 0, 10, 10), 0.7),  # TP
    ]
    m = match(preds, refs, 0.5)
    assert [t for _, t in m["detections"]["a"]] == [True, False, True]
    # precision at recall 0.5 = 1, at recall 1.0 = 2/3 -> all-point AP = 0.5*1 + 0.5*2/3
    ap = average_precision_det(preds, refs, 0.5, "all")["a"]
    assert ap == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_wrong_class_and_missing_class():
    refs = [Box("i1", "a", (0, 0, 10, 10)), Box("i1", "b", (20, 20, 30, 30))]
    preds = [Box("i1", "b", (0, 0, 10, 10), 0.9)]
    aps = average_precision_det(preds, refs, 0.5)
    assert aps["a"] == 0.0 and aps["b"] == 0.0
    res = mean_average_precision(preds + [Box("i1", "c", (0, 0, 1, 1), 0.5)], refs)
    assert np.isnan(average_precision_det(preds + [Box("i1", "c", (0, 0, 1, 1), 0.5)], refs)["c"])
    assert res["map"] == 0.0


def test_threshold_dependence_and_coco_interp():
    refs = [Box(f"i{k}", "a", (0, 0, 10, 10)) for k in range(10)]
    preds = [Box(f"i{k}", "a", (0, 0, 10, 10 - k * 0.5), 1 - k / 20) for k in range(10)]
    lo = mean_average_precision(preds, refs, (0.5,))["map"]
    hi = mean_average_precision(preds, refs, (0.75,))["map"]
    assert lo > hi
    c = mean_average_precision(preds, refs, (0.75,), method="coco")["map"]
    assert 0 <= c <= 1
    with pytest.raises(ValueError):
        match(preds, refs, 0.0)
