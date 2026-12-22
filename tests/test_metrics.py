import numpy as np

from smsspam.metrics import choose_threshold, evaluate

LABELS = np.array([1, 1, 1, 0, 0])


def test_threshold_maximises_recall_within_the_precision_limit():
    scores = np.array([0.9, 0.8, 0.4, 0.5, 0.1])
    threshold = choose_threshold(LABELS, scores, min_precision=0.98)
    assert threshold == 0.65


def test_no_threshold_when_the_precision_limit_cannot_be_met():
    scores = np.array([0.5, 0.4, 0.3, 0.9, 0.1])
    assert choose_threshold(LABELS, scores, min_precision=0.98) is None


def test_evaluate_counts_and_rates():
    result = evaluate(LABELS, np.array([0.9, 0.8, 0.4, 0.7, 0.1]), threshold=0.6)
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (2, 1, 1, 1)
    assert result["precision"] == result["recall"] == 2 / 3
    assert result["false_positive_rate"] == 0.5


def test_predicting_no_spam_reports_undefined_precision():
    result = evaluate(LABELS, np.zeros(5), threshold=None)
    assert result["precision"] is None
    assert result["recall"] == 0.0
