import pandas as pd

from smsspam.dedup import deduplicate


def frame(*texts: str) -> pd.DataFrame:
    return pd.DataFrame({"id": range(len(texts)), "label": "ham", "text": list(texts)})


def test_each_stage_removes_its_own_kind_of_duplicate():
    data = frame(
        "Are you coming to the library this evening?",
        "Are you coming to the library this evening?",
        "are you coming to the library this evening",
        "Are you coming to the library this evening pls?",
        "Lunch was great, thanks",
    )
    kept, removed = deduplicate(data, threshold=0.8)
    assert kept["id"].tolist() == [0, 4]
    assert removed["stage"].tolist() == ["exact", "normalised", "fuzzy"]
    assert removed["kept_id"].tolist() == [0, 0, 0]


def test_chain_is_not_merged_through_a_removed_message():
    first = "abcdefghij klmnopqrst"
    middle = "abcdefghij klmnopqrst uvwxyzabcd"
    last = "klmnopqrst uvwxyzabcd"
    kept, _ = deduplicate(frame(first, middle, last), threshold=0.6)
    assert kept["id"].tolist() == [0, 2]
