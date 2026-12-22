import joblib
import pytest

from smsspam.pipelines import build_pipeline

SPAM = ["win a free prize now £100", "claim your free prize call 08001234567"]
HAM = ["see you at lunch today", "are you home now"]


def write_split(directory, name, repeats):
    """Small synthetic split, so that tests do not need the downloaded data."""
    rows = [(label, text) for label, texts in (("spam", SPAM), ("ham", HAM)) for text in texts]
    lines = ["id,label,text"]
    lines += [f"{i},{label},{text}" for i, (label, text) in enumerate(rows * repeats)]
    (directory / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="session")
def artifact():
    pipeline = build_pipeline("char", (), "linear_svm")
    pipeline.fit((SPAM + HAM) * 3, [1, 1, 0, 0] * 3)
    return {"pipeline": pipeline, "threshold": 0.0, "config": {"model": "linear_svm"}}


@pytest.fixture
def model_path(tmp_path, artifact):
    path = tmp_path / "final.joblib"
    joblib.dump(artifact, path)
    return path
