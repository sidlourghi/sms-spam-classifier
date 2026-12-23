"""Scikit-learn pipelines that take raw message text."""

from collections.abc import Callable, Iterable, Sequence

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler
from sklearn.svm import LinearSVC

from smsspam.config import SEED
from smsspam.features import model_texts, simple_feature_matrix
from smsspam.load import Messages

MODELS = ("naive_bayes", "logistic_regression", "linear_svm")
REPRESENTATIONS = ("word", "char", "both")
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

_MODEL_GRIDS: dict[str, dict[str, list]] = {
    "naive_bayes": {"model__alpha": [0.01, 0.05, 0.1, 0.5, 1.0]},
    "logistic_regression": {
        "model__alpha": [1 / 300, 1 / 100, 1 / 30, 0.1, 1 / 3, 1.0, 3.0],
        "model__class_weight": [None, "balanced"],
    },
    "linear_svm": {"model__C": [0.1, 0.3, 1, 3, 10], "model__class_weight": [None, "balanced"]},
}
_NGRAM_GRIDS = {"word": [(1, 1), (1, 2)], "char": [(2, 4), (3, 5)]}


def build_pipeline(
    representation: str,
    features: tuple[str, ...],
    model: str,
    clean: Callable[[Iterable[str]], list[str]] = model_texts,
) -> Pipeline:
    blocks = []
    if representation in ("word", "both"):
        # Keep one-character tokens ("u", "2") and currency symbols.
        blocks.append(
            (
                "word",
                TfidfVectorizer(
                    token_pattern=r"(?u)\b\w+\b|[£$€]",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            )
        )
    if representation in ("char", "both"):
        blocks.append(
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True
                ),
            )
        )
    if features:
        blocks.append(
            (
                "simple",
                Pipeline(
                    [
                        (
                            "extract",
                            FunctionTransformer(simple_feature_matrix, kw_args={"names": features}),
                        ),
                        ("scale", MinMaxScaler(clip=True)),
                    ]
                ),
            )
        )
    return Pipeline(
        [
            ("clean", FunctionTransformer(clean)),
            ("features", FeatureUnion(blocks)),
            ("model", _build_model(model)),
        ]
    )


def _build_model(name: str) -> ClassifierMixin:
    if name == "naive_bayes":
        return MultinomialNB()
    if name == "logistic_regression":
        return LogisticRegression(max_iter=5000)
    return LinearSVC(random_state=SEED)


def param_grid(representation: str, model: str) -> dict:
    grid = _MODEL_GRIDS[model].copy()
    for name, ranges in _NGRAM_GRIDS.items():
        if representation in (name, "both"):
            grid[f"features__{name}__ngram_range"] = ranges
    return grid


def spam_scores(pipeline: Pipeline, texts: Sequence[str]) -> np.ndarray:
    """Probability of spam, or the signed margin for models without probabilities."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(texts)[:, 1]
    return pipeline.decision_function(texts)


def out_of_fold_scores(pipeline: Pipeline, data: Messages, n_jobs: int = -1) -> np.ndarray:
    """Score each message with a copy of the pipeline that was not fitted on it."""
    method = "predict_proba" if hasattr(pipeline, "predict_proba") else "decision_function"
    scores = cross_val_predict(
        pipeline, data.texts, data.labels, cv=FOLDS, method=method, n_jobs=n_jobs
    )
    return scores[:, 1] if scores.ndim == 2 else scores
