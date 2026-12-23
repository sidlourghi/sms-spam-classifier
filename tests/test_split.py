import pandas as pd

from smsspam.split import split_data


def sample() -> pd.DataFrame:
    labels = ["ham"] * 160 + ["spam"] * 40
    return pd.DataFrame({"id": range(200), "label": labels, "text": [f"m{i}" for i in range(200)]})


def test_split_sizes_and_class_ratios():
    splits = split_data(sample(), seed=42)
    assert {name: len(part) for name, part in splits.items()} == {
        "train": 140,
        "val": 30,
        "test": 30,
    }
    for part in splits.values():
        assert (part["label"] == "spam").mean() == 0.2


def test_no_message_appears_in_two_splits():
    splits = split_data(sample(), seed=42)
    ids = [i for part in splits.values() for i in part["id"]]
    assert sorted(ids) == list(range(200))


def test_same_seed_gives_same_split():
    first, second = split_data(sample(), seed=42), split_data(sample(), seed=42)
    for name in first:
        assert first[name]["id"].tolist() == second[name]["id"].tolist()
