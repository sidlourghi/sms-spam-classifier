import pandas as pd
import pytest

from smsspam.corrections import count_votes, load_votes, replace_votes, save_label
from smsspam.load import load_split


def test_labels_are_added_to_one_file_with_the_text_unchanged(tmp_path):
    path = tmp_path / "own" / "labelled.csv"
    save_label(path, 'مرحبا, "hello"\nNA', "ham", "spam", "Arabic")
    assert save_label(path, "NA", "spam", "ham", "English") == 2
    saved = load_split(path)
    assert saved.columns.tolist() == ["text", "label", "model_result", "language"]
    assert saved["text"].tolist() == ['مرحبا, "hello"\nNA', "NA"]
    assert saved["label"].tolist() == ["ham", "spam"]


def test_labelling_a_message_again_replaces_its_label(tmp_path):
    path = tmp_path / "labelled.csv"
    save_label(path, "hello", "spam", "spam", "English")
    assert save_label(path, "hello", "ham", "spam", "English") == 1
    assert load_split(path)["label"].tolist() == ["ham"]


def test_unknown_label_is_refused(tmp_path):
    with pytest.raises(ValueError, match="ham or spam"):
        save_label(tmp_path / "labelled.csv", "hello", "maybe", "spam", "English")


def test_votes_can_be_changed_and_deleted(tmp_path):
    path = tmp_path / "labelled.csv"
    for text in ("one", "two", "three"):
        save_label(path, text, "spam", "ham", "English")
    votes = load_votes(path)
    votes.loc[0, "label"] = "ham"
    replace_votes(path, votes.drop(index=1))
    saved = load_votes(path)
    assert saved["text"].tolist() == ["one", "three"]
    assert saved["label"].tolist() == ["ham", "spam"]


def test_no_votes_yet_is_an_empty_table(tmp_path):
    assert load_votes(tmp_path / "absent.csv").empty


def test_votes_are_counted_by_language_with_darija_together():
    votes = pd.DataFrame(
        {
            "language": ["Darija (French model)", "Darija (Arabic model)", "French"],
            "label": ["spam", "ham", "ham"],
        }
    )
    assert count_votes(votes).to_dict("records") == [
        {"language": "Darija", "spam": 1, "not spam": 1},
        {"language": "French", "spam": 0, "not spam": 1},
    ]
