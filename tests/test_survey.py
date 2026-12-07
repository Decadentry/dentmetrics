from pathlib import Path

import pandas as pd
import pytest

from dentmetrics.survey import CONFIDENCE_METRICS, ITEMS, classify, load_survey, parse_selection, score, summarise

DATA = Path(__file__).resolve().parents[1] / "data" / "survey.xlsx"


def test_parse_selection_with_commas_in_options():
    t4 = next(i for i in ITEMS if i.id == "T4")
    cell = ("F1 score is calculated as the harmonic mean of precision and recall.,"
            "Unlike specificity and precision, F1 score takes into account both false positives and false negatives.")
    sel = parse_selection(cell, t4.options)
    assert len(sel) == 2
    assert parse_selection(None, t4.options) == frozenset()
    with pytest.raises(ValueError):
        parse_selection("Something else", t4.options)


def test_classify():
    key = frozenset({"a", "b"})
    assert classify(frozenset({"a", "b"}), key) == "correct"
    assert classify(frozenset({"a"}), key) == "partial"
    assert classify(frozenset({"a", "c"}), key) == "incorrect"
    assert classify(frozenset(), key) == "incorrect"


def _synthetic(tmp_path):
    hdr = ["Participant number"]
    rows = [[1], [2]]
    for it in ITEMS:
        hdr.append(it.header_prefix + "? (question)")
        rows[0].append(",".join(sorted(it.key)))
        rows[1].append(it.options[-1] if it.options[-1] not in it.key else it.options[0])
    for m in CONFIDENCE_METRICS:
        hdr.append(f"How confident are you in interpreting each metric and judging ... - {m}")
        rows[0].append("5 = Extremely confident")
        rows[1].append("1 = Not at all confident")
    extra = {
        "Overall, how would you describe your proficiency in understanding": ["I am an expert (x)", "I consider myself a novice (y)"],
        "Now that you have considered various AI metrics and their applications": ["No change", "Slightly decreased"],
        "Have you engaged with AI in any capacity - Selected Choice": [
            "Yes, I have experience developing AI.", "I have no experience or strong familiarity with AI."],
        "Indicate your age group": ["25-34", "Under 25"],
        "Which region best represents your location? - Selected Choice": ["Europe", "Asia"],
        "Which of the following best describes your profession? - Selected Choice": ["General Dentist", "Dental Specialist"],
        "What is your primary workplace setting? - Selected Choice": ["Academic institution", "Private practice"],
    }
    for h, v in extra.items():
        hdr.append(h)
        rows[0].append(v[0])
        rows[1].append(v[1])
    f = tmp_path / "s.xlsx"
    pd.DataFrame(rows, columns=hdr).to_excel(f, index=False)
    return f


def test_synthetic_roundtrip(tmp_path):
    df = load_survey(_synthetic(tmp_path))
    sc = score(df)
    assert sc.loc[0, "overall_strict"] == 12
    assert sc.loc[1, "overall_strict"] == 0
    assert df.loc[0, "proficiency"] == 5 and df.loc[1, "no_ai_experience"]
    s = summarise(sc)
    assert s["items"]["A1"]["correct_pct"] == 50
    with pytest.raises(ValueError):
        score(df, partial_rule="x")


@pytest.mark.skipif(not DATA.exists(), reason="survey data not downloaded (scripts/download_survey.py)")
def test_reproduces_published_summary():
    s = summarise(score(load_survey(DATA)))
    assert s["n"] == 100
    assert s["overall_strict"]["mean_pct"] == pytest.approx(17.1, abs=0.05)
    assert s["theory_partial"]["mean"] == pytest.approx(1.41, abs=0.005)
    assert s["applied"]["mean"] == pytest.approx(1.7, abs=0.005)
    assert s["overall_partial"]["mean_pct"] == pytest.approx(25.9, abs=0.05)
    published = {"T1": 6, "T2": 5, "T3": 15, "T4": 2, "T5": 1, "T6": 6, "A1": 36, "A2": 32, "A3": 37, "A4": 22, "A5": 26, "A6": 17}
    for k, v in published.items():
        assert s["items"][k]["correct_pct"] == pytest.approx(v)
