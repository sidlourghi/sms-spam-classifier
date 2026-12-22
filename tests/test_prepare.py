import pandas as pd
import pytest

from smsspam.prepare import (
    check_no_leakage,
    max_cross_split_similarity,
    train_neighbour_counts,
)


def test_identical_messages_in_two_splits_are_detected():
    splits = {
        "train": pd.DataFrame({"text": ["see you at lunch"]}),
        "val": pd.DataFrame({"text": ["See you at lunch!"]}),
        "test": pd.DataFrame({"text": ["win a free prize"]}),
    }
    assert max_cross_split_similarity(splits) > 0.99


def test_leaking_splits_stop_the_pipeline():
    with pytest.raises(ValueError, match="leakage"):
        check_no_leakage(0.9, threshold=0.85)


def test_held_out_messages_with_a_similar_training_message_are_counted():
    splits = {
        "train": pd.DataFrame({"label": ["ham"], "text": ["see you at lunch"]}),
        "val": pd.DataFrame({"label": ["ham", "spam"], "text": ["see you at lunch!", "win cash"]}),
        "test": pd.DataFrame({"label": ["spam"], "text": ["free prize"]}),
    }
    counts = train_neighbour_counts(splits, level=0.7)
    assert counts == {"val": {"ham": 1, "spam": 0}, "test": {"ham": 0, "spam": 0}}
