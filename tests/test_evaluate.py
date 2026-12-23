import json

import pytest
from conftest import write_split

from smsspam import analyse, evaluate


def test_wilson_interval_matches_a_known_value():
    low, high = evaluate.wilson_interval(60, 67)
    assert (low, high) == (pytest.approx(0.8, abs=0.005), pytest.approx(0.949, abs=0.005))


def test_evaluation_and_analysis_write_their_reports(tmp_path, model_path):
    for name, repeats in (("train", 6), ("test", 2)):
        write_split(tmp_path, name, repeats)
    reports = tmp_path / "reports"

    evaluate.run(tmp_path, reports, model_path)
    analyse.run(tmp_path, reports, model_path)

    results = json.loads((reports / "test_results.json").read_text("utf-8"))
    assert set(results["models"]) == {"majority_class", "keyword_rule", "final_model"}
    analysis = json.loads((reports / "analysis_results.json").read_text("utf-8"))
    assert set(analysis) == {"top_words", "top_ngrams", "evasion", "error_counts"}
    assert (reports / "figures" / "top_words.png").exists()
    assert (reports / "errors_test.csv").exists()
    assert (reports / "errors_train_oof.csv").exists()
