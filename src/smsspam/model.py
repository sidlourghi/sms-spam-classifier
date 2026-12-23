"""Load a saved model and score messages with it."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from smsspam.explain import word_contributions
from smsspam.pipelines import spam_scores


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float
    threshold: float
    words: list[tuple[str, float]]


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(path: Path) -> dict:
    """Load a model written by training. Only load files you created: joblib uses pickle."""
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run: python -m smsspam.train")
    return joblib.load(path)


def scores_or_nan(pipeline: Pipeline, texts: list[str]) -> np.ndarray:
    """Spam scores, or NaN where the model recognises nothing in the message.

    Without this check such a message would get the model's intercept as its score.
    """
    features = pipeline[:-1].transform(texts)
    scores = spam_scores(pipeline.named_steps["model"], features)
    return np.where(features.getnnz(axis=1) > 0, scores, np.nan)


def predict(model: dict, text: str) -> Prediction:
    if not text.strip():
        raise ValueError("The message is empty")
    pipeline, threshold = model["pipeline"], model["threshold"]
    score = float(scores_or_nan(pipeline, [text])[0])
    if np.isnan(score):
        return Prediction("unreadable", score, threshold, [])
    label = "spam" if score >= threshold else "ham"
    if abs(score - threshold) <= model.get("margin", 0.0):
        label = "unsure"
    return Prediction(label, score, threshold, word_contributions(pipeline, text))
