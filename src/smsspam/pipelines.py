"""Scikit-learn pipelines that take raw message text."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler
from sklearn.svm import LinearSVC

from smsspam.config import SEED
from smsspam.features import model_texts, simple_feature_matrix

MODELS = ("naive_bayes", "logistic_regression", "linear_svm")
REPRESENTATIONS = ("word", "char", "both")

_MODEL_GRIDS = {
    "naive_bayes": {"model__alpha": [0.01, 0.05, 0.1, 0.5, 1.0]},
    "logistic_regression": {
        "model__alpha": [1 / 300, 1 / 100, 1 / 30, 0.1, 1 / 3, 1.0, 3.0], "model__class_weight": [None, "balanced"]
    },
    "linear_svm": {"model__C": [0.1, 0.3, 1, 3, 10], "model__class_weight": [None, "balanced"]},
}
_NGRAM_GRIDS = {"word": [(1, 1), (1, 2)], "char": [(2, 4), (3, 5)]}


def build_pipeline(representation: str, features: tuple[str, ...], model: str) -> Pipeline:
    blocks = []
    if representation in ("word", "both"):
        # Keep one-character tokens ("u", "2") and currency symbols.
        blocks.append(("word", TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b|[£$€]", ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )))
    if representation in ("char", "both"):
        blocks.append(("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True
        )))
    if features:
        blocks.append(("simple", Pipeline([
            ("extract", FunctionTransformer(simple_feature_matrix, kw_args={"names": features})),
            ("scale", MinMaxScaler(clip=True)),
        ])))
    return Pipeline([
        ("clean", FunctionTransformer(model_texts)),
        ("features", FeatureUnion(blocks)),
        ("model", _build_model(model)),
    ])


def _build_model(name: str):
    if name == "naive_bayes":
        return MultinomialNB()
    if name == "logistic_regression":
        return LogisticRegression(max_iter=5000)
    return LinearSVC(random_state=SEED)


def param_grid(representation: str, model: str) -> dict:
    grid = dict(_MODEL_GRIDS[model])
    for name, ranges in _NGRAM_GRIDS.items():
        if representation in (name, "both"):
            grid[f"features__{name}__ngram_range"] = ranges
    return grid


def spam_scores(pipeline, texts) -> np.ndarray:
    """Probability of spam, or the signed margin for models without probabilities."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(texts)[:, 1]
    return pipeline.decision_function(texts)
