import pandas as pd
import pytest

from smsspam.sources import (
    ARABIC_FILE,
    HAM_FILE,
    SPAM_FILE,
    load_arabic,
    load_darija,
    load_french,
    read_88milsms,
)

NS = 'xmlns="http://www.tei-c.org/ns/1.0"'
MASK = (
    '<fs type="anonymisation"><f name="n"><numeric value="4"/></f>'
    '<f name="s"><string>[_forename_]</string></f></fs>'
)


def write_french(directory, ham_posts, spam_rows):
    posts = "".join(f'<post who="{who}"><p>{body}</p></post>' for who, body in ham_posts)
    (directory / HAM_FILE).write_text(f"<TEI {NS}>{posts}</TEI>", encoding="utf-8")
    frame = pd.DataFrame(spam_rows, columns=["language", "text"])
    frame.to_csv(directory / SPAM_FILE, index=False, encoding="utf-8")


def test_arabic_labels_and_texts_are_read_as_text(tmp_path):
    path = tmp_path / ARABIC_FILE
    path.write_text("Message,Label\nمرحبا,ham\nNA,spam\n", encoding="utf-8-sig")
    data = load_arabic(tmp_path)
    assert data.to_dict("list") == {
        "id": [0, 1],
        "label": ["ham", "spam"],
        "text": ["مرحبا", "NA"],
    }


def test_french_ham_drops_annotations_but_keeps_the_words_around_them(tmp_path):
    write_french(tmp_path, [("a", f"Salut {MASK},\n      ca va ?")], [])
    assert read_88milsms(tmp_path / HAM_FILE)["text"].tolist() == ["Salut , ca va ?"]


def test_french_ham_is_limited_per_donor(tmp_path):
    posts = [("a", f"message {n}") for n in range(200)] + [("b", "bonjour")]
    write_french(tmp_path, posts, [])
    texts = load_french(tmp_path)["text"].tolist()
    assert "bonjour" in texts and len(texts) < 200


def test_french_spam_keeps_french_rows_and_drops_replies_from_the_report_service(tmp_path):
    rows = [
        ("French", "Votre colis est bloque"),
        ("English", "Your parcel"),
        ("french", "Merci signalement bien enregistre"),
        ("French", "Colis livre / Service 33700. Merci de votre aide"),
    ]
    write_french(tmp_path, [("a", "salut")], rows)
    data = load_french(tmp_path)
    assert data.loc[data["label"] == "spam", "text"].tolist() == ["Votre colis est bloque"]


def test_darija_file_is_read_and_checked(tmp_path):
    path = tmp_path / "darija.csv"
    path.write_text("text,label\nwach rak,ham\nrba7t,spam\n", encoding="utf-8")
    assert load_darija(tmp_path)["label"].tolist() == ["ham", "spam"]
    path.write_text("text,label\nwach rak,normal\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ham or spam"):
        load_darija(tmp_path)


def test_missing_darija_file_explains_what_to_provide(tmp_path):
    with pytest.raises(FileNotFoundError, match="text,label"):
        load_darija(tmp_path)


def test_darija_file_with_wrong_columns_is_explained(tmp_path):
    (tmp_path / "darija.csv").write_text("sms,type\nwach rak,ham\n", encoding="utf-8")
    with pytest.raises(ValueError, match="text and label"):
        load_darija(tmp_path)
