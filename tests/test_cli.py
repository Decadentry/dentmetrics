import json

import numpy as np

from dentmetrics.cli import main


def test_cm(capsys):
    assert main(["cm", "--tp", "40", "--fp", "10", "--fn", "10", "--tn", "40", "--json", "--n-boot", "100"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["metrics"]["sensitivity"]["estimate"] == 0.8


def test_cm_prevalence_error(capsys):
    assert main(["cm", "--tp", "1", "--fp", "1", "--fn", "1", "--tn", "1", "--prevalence", "2"]) == 2
    assert "prevalence" in capsys.readouterr().err


def test_check_codes(capsys):
    assert main(["check", "--n", "400", "sensitivity=85.0%", "specificity=96.0%", "ppv=87.6%", "accuracy=93.3%"]) == 0
    assert "CONSISTENT" in capsys.readouterr().out
    assert main(["check", "--n", "400", "sensitivity=85.0%", "specificity=96.0%", "accuracy=99.9%"]) == 3
    assert main(["check", "--n", "400", "sensitivity"]) == 2


def test_scores_and_overlap(tmp_path, capsys):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 100)
    s = np.clip(rng.normal(0.35 + 0.3 * y, 0.15), 0, 1)
    f = tmp_path / "s.csv"
    np.savetxt(f, np.c_[y, s], delimiter=",", header="y,score", comments="")
    assert main(["scores", str(f), "--threshold", "0.5", "--json", "--n-boot", "100"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert 0.5 < out["auroc"]["estimate"] <= 1
    bad = tmp_path / "b.csv"
    bad.write_text("a,b\n1,2\n")
    assert main(["scores", str(bad)]) == 2
    a = np.zeros((10, 10), bool)
    a[2:6, 2:6] = True
    b = np.roll(a, 1, 0)
    np.save(tmp_path / "a.npy", a)
    np.save(tmp_path / "b.npy", b)
    assert main(["overlap", "--pred", str(tmp_path / "a.npy"), "--ref", str(tmp_path / "b.npy"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["per_case"][0]["dice"] == 0.75
    assert main(["overlap", "--pred", str(tmp_path / "missing.npy"), "--ref", str(tmp_path / "b.npy")]) == 2


def test_explain_guide(capsys):
    assert main(["explain", "recall"]) == 0
    assert "Sensitivity" in capsys.readouterr().out
    assert main(["explain"]) == 0
    assert main(["guide", "segmentation"]) == 0
    assert main(["guide"]) == 0
    assert main(["explain", "nonsense"]) == 2
