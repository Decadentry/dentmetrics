import json

import numpy as np
import pytest

from dentmetrics import ConfusionMatrix, auroc, auroc_delong, check
from dentmetrics.cli import main


def test_non_binary_labels_rejected():
    with pytest.raises(ValueError):
        auroc([0, 0.9, 1, 1], [0.1, 0.2, 0.3, 0.4])
    with pytest.raises(ValueError):
        ConfusionMatrix.from_labels([0, 0.5, 1], [0, 1, 1])


def test_delong_complete_separation_not_estimable():
    ci = auroc_delong([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert ci.estimate == 1.0 and np.isnan(ci.lower) and "not estimable" in ci.method


@pytest.mark.parametrize("val", ["1e-1", "150", "-0.5", "nan", "inf", "abc"])
def test_check_rejects_bad_values(val):
    with pytest.raises(ValueError):
        check(100, {"sensitivity": val})


def test_check_mcc_may_be_negative():
    assert check(100, {"mcc": "-0.10"}).consistent


def test_check_large_n_counts_without_listing_all():
    r = check(1500, {"accuracy": "0.9"}, limit=5)
    assert r.consistent and len(r.solutions) == 5 and r.n_solutions > 5 and r.truncated


def test_check_large_n_needs_constraints():
    with pytest.raises(ValueError):
        check(8000, {"accuracy": "0.9"})
    assert check(8000, {"sensitivity": "0.90", "specificity": "0.80"}, n_pos=800).consistent


def test_cli_json_is_strict(capsys):
    assert main(["cm", "--tp", "0", "--fp", "0", "--fn", "0", "--tn", "0", "--json", "--n-boot", "10"]) == 0
    json.loads(capsys.readouterr().out, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_cli_scores_rejects_bad_labels(tmp_path, capsys):
    f = tmp_path / "s.csv"
    f.write_text("y,score\n0,0.1\n0.5,0.4\n1,0.9\n")
    assert main(["scores", str(f)]) == 2
    f.write_text("y,score\n1,0.1\n1,0.9\n")
    assert main(["scores", str(f)]) == 2


def test_cli_overlap_rejects_soft_masks_and_reports_empty(tmp_path, capsys):
    p, r = tmp_path / "p.npy", tmp_path / "r.npy"
    np.save(p, np.full((5, 5), 0.3))
    np.save(r, np.ones((5, 5), bool))
    assert main(["overlap", "--pred", str(p), "--ref", str(r)]) == 2
    np.save(p, np.zeros((5, 5), bool))
    assert main(["overlap", "--pred", str(p), "--ref", str(r), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["per_case"][0]["hd95_px"].startswith("undefined")


def test_cli_n_boot_must_be_positive():
    assert main(["cm", "--tp", "5", "--fp", "1", "--fn", "1", "--tn", "5", "--n-boot", "0"]) == 2
