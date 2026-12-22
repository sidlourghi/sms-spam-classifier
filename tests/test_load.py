import pandas as pd
import pytest

from smsspam.load import load_messages, load_split


def write(tmp_path, content: str):
    path = tmp_path / "messages.tsv"
    path.write_bytes(content.encode("utf-8"))
    return path


def test_unbalanced_quote_does_not_merge_rows(tmp_path):
    path = write(tmp_path, 'ham\t"hello\nspam\twin £100\n')
    frame = load_messages(path)
    assert frame["text"].tolist() == ['"hello', "win £100"]
    assert frame["label"].tolist() == ["ham", "spam"]


def test_unicode_line_separator_stays_inside_message(tmp_path):
    path = write(tmp_path, "ham\tone\u0085two\r\n")
    assert load_messages(path)["text"].tolist() == ["one\u0085two"]


def test_unknown_label_is_rejected(tmp_path):
    path = write(tmp_path, "maybe\thello\n")
    with pytest.raises(ValueError, match="line 1"):
        load_messages(path)


def test_saved_split_keeps_texts_that_look_like_missing_values(tmp_path):
    path = tmp_path / "train.csv"
    pd.DataFrame({"id": [0, 1], "label": "ham", "text": ["NA", "null"]}).to_csv(path, index=False)
    assert load_split(path)["text"].tolist() == ["NA", "null"]
