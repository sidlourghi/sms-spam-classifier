import json
from dataclasses import replace

import joblib
import pytest
from conftest import write_split

from smsspam import train
from smsspam.languages import ENGLISH


def test_training_never_reads_the_test_split_and_saves_a_usable_model(tmp_path, monkeypatch):
    write_split(tmp_path, "train", 10)
    write_split(tmp_path, "val", 2)
    opened = []
    real_load = train.load_split
    monkeypatch.setattr(train, "load_split", lambda p: opened.append(p.name) or real_load(p))

    train.run(
        tmp_path,
        tmp_path / "reports",
        tmp_path / "models" / "final.joblib",
        replace(ENGLISH, representations=("word",), feature_sets=((),)),
        n_jobs=1,
    )

    assert sorted(opened) == ["train.csv", "val.csv"]
    saved = joblib.load(tmp_path / "models" / "final.joblib")
    assert len(saved["pipeline"].predict(["free prize"])) == 1
    assert saved["threshold"] is not None
    assert saved["config"]["model"] == "linear_svm"
    results = json.loads((tmp_path / "reports" / "validation_results.json").read_text("utf-8"))
    assert results["chosen"]["model"] == "linear_svm"
    assert results["rule_choice"]["model"] in {"naive_bayes", "logistic_regression", "linear_svm"}


def test_too_little_data_for_a_threshold_is_reported_instead_of_saving_a_broken_model(tmp_path):
    with pytest.raises(ValueError, match="more labelled messages"):
        train.check_usable({"threshold": None})
    train.check_usable({"threshold": 0.1})
