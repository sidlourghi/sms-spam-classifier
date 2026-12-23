"""Exact share of a linear model's score that comes from each word."""

from collections import Counter

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.pipeline import Pipeline


def _weights(model: ClassifierMixin) -> np.ndarray:
    if hasattr(model, "coef_"):
        return model.coef_[0]
    # Naive Bayes is linear in the log-odds of spam.
    return model.feature_log_prob_[1] - model.feature_log_prob_[0]


def word_contributions(pipeline: Pipeline, text: str) -> list[tuple[str, float]]:
    """Return (word, contribution) pairs, strongest first.

    Character n-grams of the "char_wb" analyser never cross a space, so each
    n-gram's coefficient x TF-IDF value can be shared between the words that
    contain it. The contributions plus the intercept equal the SVM's score, or the
    log-odds of spam for models that give a probability.
    """
    cleaned = pipeline.named_steps["clean"].transform([text])[0]
    vectoriser = pipeline.named_steps["features"].transformer_list[0][1]
    row = vectoriser.transform([cleaned])
    weights = _weights(pipeline.named_steps["model"])
    values = dict(zip(row.indices, row.data * weights[row.indices], strict=True))

    analyse = vectoriser.build_analyzer()
    tokens = cleaned.split()
    per_token = [
        Counter(vectoriser.vocabulary_[g] for g in analyse(t) if g in vectoriser.vocabulary_)
        for t in tokens
    ]
    occurrences = sum(per_token, Counter())
    totals: dict[str, float] = {}
    for token, counts in zip(tokens, per_token, strict=True):
        share = sum(values[i] * n / occurrences[i] for i, n in counts.items())
        totals[token.lower()] = totals.get(token.lower(), 0.0) + float(share)
    return sorted(totals.items(), key=lambda item: -np.abs(item[1]))
