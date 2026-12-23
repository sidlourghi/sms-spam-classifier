import pytest

from smsspam.normalise import arabic_texts, darija_texts, french_texts


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("مُحَمَّد", "محمد"),
        ("مبـــروك", "مبروك"),
        ("أحمد إلى آخر", "احمد الي اخر"),
        ("خدمة", "خدمه"),
        ("اطلب #012# الآن ٣٠٠ جنيه!", "اطلب الان جنيه"),
        ("خصم 50% من Show Room / bit.ly/49FkKAr 🎁", "خصم من"),
    ],
)
def test_arabic_keeps_only_normalised_arabic_words(raw, expected):
    assert arabic_texts([raw]) == [expected]


def test_arabic_keeps_the_maghrebi_and_persian_letters():
    assert arabic_texts(["ڨهوة چديد ڤيديو"]) == ["ڨهوه چديد ڤيديو"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Votre colis a été livré !", "votre colis a ete livre"),
        ("<NAMED_ENTITY> : voir <URL>", "voir"),
        ("[_forename_] t'es où ?", "t es ou"),
        ("Payez 3500€ via https://faux.example/ab ou colis-suivi.info/x", "payez via ou"),
        ("Rappel 12h30 dossier 24XXXX 3500e", "rappel dossier"),
    ],
)
def test_french_keeps_only_unaccented_words(raw, expected):
    assert french_texts([raw]) == [expected]


def test_french_keeps_digits_used_as_letters_in_arabizi():
    assert french_texts(["ma3andouch 7ta dinar"]) == ["ma3andouch 7ta dinar"]


def test_french_does_not_mistake_a_missing_space_for_a_link():
    assert french_texts(["a demain.Bisous"]) == ["a demain bisous"]


def test_darija_keeps_both_scripts():
    assert darija_texts(["ربحت cadeau 100% ma3ana"]) == ["ربحت cadeau ma3ana"]


@pytest.mark.parametrize("clean", [arabic_texts, french_texts, darija_texts])
def test_text_without_words_becomes_empty(clean):
    assert clean(["123 !!! 😀"]) == [""]
