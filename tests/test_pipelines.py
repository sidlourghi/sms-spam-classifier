import numpy as np
import pytest

from smsspam.baselines import KeywordRule
from smsspam.pipelines import build_pipeline, spam_scores

TEXTS = ["win a prize now", "claim your prize", "see you at lunch", "are you home"] * 3
LABELS = np.array([1, 1, 0, 0] * 3)


@pytest.mark.parametrize("model", ["naive_bayes", "logistic_regression", "linear_svm"])
def test_pipeline_learns_from_raw_text(model):
    pipeline = build_pipeline("both", ("length", "url"), model).fit(TEXTS, LABELS)
    spam, ham = spam_scores(pipeline, ["claim a prize", "see you home"])
    assert spam > ham


def test_vocabulary_comes_from_fitted_texts_only():
    pipeline = build_pipeline("word", (), "naive_bayes").fit(TEXTS, LABELS)
    pipeline.predict(["zebra zebra"])
    vocabulary = pipeline.named_steps["features"].transformer_list[0][1].vocabulary_
    assert "zebra" not in vocabulary
    assert "prize" in vocabulary


def test_keyword_rule_counts_distinct_words():
    scores = KeywordRule().decision_function(["TXT to claim, txt now", "twin windows"])
    assert scores.tolist() == [2, 0]
