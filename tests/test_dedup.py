import pandas as pd

from smsspam import dedup
from smsspam.dedup import best_similarity, deduplicate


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


def test_best_similarity_finds_the_closest_reference_message():
    best = best_similarity(["see you at lunch", "win cash"], ["See you at lunch!", "zzz qqq"])
    assert best[0] > 0.99
    assert best[1] == 0.0


def test_blocks_give_the_same_result_as_one_pass(monkeypatch):
    texts = [f"{word} library this evening {n % 4}" for n, word in enumerate("abcdefghij" * 3)]
    data = frame(*texts)
    whole = deduplicate(data, threshold=0.7)
    monkeypatch.setattr(dedup, "BLOCK_ROWS", 4)
    blocks = deduplicate(data, threshold=0.7)
    pd.testing.assert_frame_equal(whole[0], blocks[0])
    pd.testing.assert_frame_equal(whole[1], blocks[1])


def test_a_language_can_use_its_own_matching_key():
    data = frame("خدمة", "خدمه")
    kept, _ = deduplicate(data, threshold=0.9, key=lambda text: text.replace("ة", "ه"))
    assert len(kept) == 1
