import pytest

from dentmetrics.guide import METRICS, TASKS, explain, suggest


def test_synonym_lookup():
    assert explain("recall").name == "Sensitivity"
    assert explain("Precision").name == "Positive predictive value"
    assert explain("DSC").name == "Dice similarity coefficient"
    assert explain("Jaccard index").name == "Intersection over union"
    with pytest.raises(KeyError):
        explain("banana")


def test_tasks_reference_known_metrics():
    for t in TASKS.values():
        for m in t.core + t.add:
            assert m in METRICS
    assert "map" in suggest("detection").core
    with pytest.raises(KeyError):
        suggest("dancing")
