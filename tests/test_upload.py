import csv
import io

import pytest

from smsspam.upload import MAX_MESSAGES, decode, read_table, results_csv, suggest_column


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1256"])
def test_arabic_and_french_files_are_decoded(encoding):
    text = "مبروك ربحت هدية\nVotre colis est bloqué"
    assert decode(text.encode(encoding)) == text


def test_text_file_has_one_message_per_line_and_keeps_empty_lines():
    table = read_table("sms.txt", b"first, with; commas\r\n\r\nNA\r\n")
    assert table["message"].tolist() == ["first, with; commas", "", "NA"]


@pytest.mark.parametrize("separator", [",", ";", "\t"])
def test_csv_separator_is_detected(separator):
    data = separator.join(["date", "message"]) + "\n" + separator.join(["1/2", "bonjour"]) + "\n"
    table = read_table("sms.csv", data.encode())
    assert table.to_dict("list") == {"date": ["1/2"], "message": ["bonjour"]}


def test_quoted_messages_may_contain_separators_and_line_breaks():
    table = read_table("sms.csv", b'id,text\n1,"hello, you\nthere"\n')
    assert table["text"].tolist() == ["hello, you\nthere"]


def test_one_column_csv_keeps_commas_in_messages():
    assert read_table("sms.csv", b"message\nhi, there\n")["message"].tolist() == ["hi, there"]


def test_rows_longer_than_the_header_lose_nothing():
    table = read_table("sms.csv", b"id,text\n1,hi,there\n2,ok\n")
    assert table.iloc[0].tolist() == ["1", "hi", "there"]
    assert table.iloc[1].tolist() == ["2", "ok", ""]


def test_csv_without_a_header_keeps_its_first_message():
    table = read_table("sms.csv", b"1,hello\n2,bye\n", has_header=False)
    assert table["column 2"].tolist() == ["hello", "bye"]


def test_repeated_column_names_stay_separate():
    assert read_table("sms.csv", b"text,text\na,b\n").columns.tolist() == ["text", "text (2)"]


@pytest.mark.parametrize("content", [b"", b"\n \n"])
def test_file_without_messages_is_refused(content):
    with pytest.raises(ValueError, match="no messages"):
        read_table("sms.txt", content)


def test_too_many_messages_are_refused():
    with pytest.raises(ValueError, match="at most"):
        read_table("sms.txt", b"hi\n" * (MAX_MESSAGES + 1))


def test_message_column_is_suggested_by_name_then_by_length():
    named = read_table("a.csv", b"sender,SMS\na very long sender name,hi\n")
    unnamed = read_table("a.csv", b"a,b\n1,a much longer cell\n")
    assert (suggest_column(named), suggest_column(unnamed)) == ("SMS", "b")


def test_downloaded_results_cannot_run_as_spreadsheet_formulas():
    table = read_table("sms.txt", b"=HYPERLINK(1)\nhello\n")
    content = results_csv(table)
    assert content.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(io.StringIO(content.decode("utf-8-sig"))))
    assert rows == [["message"], ["'=HYPERLINK(1)"], ["hello"]]
