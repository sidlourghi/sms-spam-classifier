import json

import joblib
import pandas as pd

from smsspam import train


def write_split(directory, name, size):
    texts = ["win a prize now £100", "claim your free prize", "see you at lunch", "are you home"]
    frame = pd.DataFrame(
        {"id": range(size), "label": ["spam", "spam", "ham", "ham"] * (size // 4),
         "text": texts * (size // 4)}
    )
    frame.to_csv(directory / f"{name}.csv", index=False)


def test_training_never_reads_the_test_split_and_saves_a_usable_model(tmp_path, monkeypatch):
    write_split(tmp_path, "train", 40)
    write_split(tmp_path, "val", 8)
    opened = []
    real_load = train.load_split
    monkeypatch.setattr(train, "load_split", lambda p: opened.append(p.name) or real_load(p))

    train.run(
        tmp_path, tmp_path / "reports", tmp_path / "models",
        representations=("word",), feature_sets=((),), n_jobs=1,
    )

    assert sorted(opened) == ["train.csv", "val.csv"]
    saved = joblib.load(tmp_path / "models" / "final.joblib")
    assert len(saved["pipeline"].predict(["free prize"])) == 1
    assert saved["threshold"] is not None
    assert saved["config"]["model"] == "linear_svm"
    results = json.loads((tmp_path / "reports" / "validation_results.json").read_text("utf-8"))
    assert results["chosen"]["model"] == "linear_svm"
    assert results["rule_choice"]["model"] in {"naive_bayes", "logistic_regression", "linear_svm"}
