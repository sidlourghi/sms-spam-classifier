"""Metrics with spam as the positive class (1)."""

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score

from smsspam.config import MIN_PRECISION


def choose_threshold(
    labels: ArrayLike, scores: ArrayLike, min_precision: float = MIN_PRECISION
) -> float | None:
    """Threshold with the highest recall among those meeting the precision limit.

    A message is spam if score >= threshold. The value returned lies halfway to
    the next lower score, to leave some margin on both sides.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    cuts = np.unique(scores)[::-1]
    best_recall, best = 0, None
    for position, cut in enumerate(cuts):
        flagged = scores >= cut
        caught = int(labels[flagged].sum())
        if caught / flagged.sum() >= min_precision and caught > best_recall:
            lower = cuts[position + 1] if position + 1 < len(cuts) else cut
            best_recall, best = caught, float((cut + lower) / 2)
    return best


def evaluate(labels: ArrayLike, scores: ArrayLike, threshold: float | None) -> dict:
    """A threshold of None means that nothing is flagged as spam."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    flagged = np.zeros(len(labels), bool) if threshold is None else scores >= threshold
    spam = labels == 1
    tp, fp = int((flagged & spam).sum()), int((flagged & ~spam).sum())
    fn, tn = int((~flagged & spam).sum()), int((~flagged & ~spam).sum())
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "pr_auc": float(average_precision_score(labels, scores)),
        "false_positive_rate": fp / (fp + tn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "threshold": threshold,
    }


def recall_at_min_precision(labels: ArrayLike, scores: ArrayLike) -> float:
    return evaluate(labels, scores, choose_threshold(labels, scores))["recall"]
