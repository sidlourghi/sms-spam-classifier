"""Model-side text preparation for Arabic, French and Darija. Nothing is fitted here.

Only words are kept. In the Arabic and French data, digits, links and Latin
letters almost only occur in one class because of how the messages were
collected, so a model that saw them would learn the source, not spam.
"""

import re
import unicodedata
from collections.abc import Iterable

from smsspam.clean import clean_text

LINK = re.compile(
    r"(?i)\b(?:https?://|www\.)\S+|\S+\.[a-z]{2,}/\S*"
    r"|\b[\w-]+\.(?:com|net|org|info|fr|dz|eg|ly|me|io|be|ch|eu|xyz|top|site|online|app)\b"
)
# Anonymisation tokens such as <URL> and [_forename_].
_MASK = re.compile(r"<[^<>]{1,30}>|\[_[^\[\]]{1,30}_\]")
_REDACTED = re.compile(r"\b\d*[xX]{2,}\d*\b")
_ARABIC_MARKS = re.compile(r"[\u0610-\u061a\u0640\u064b-\u065f\u0670\u06d6-\u06ed]")
_ARABIC_VARIANTS = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ؤ": "و", "ئ": "ي", "ة": "ه"}
)
_ARABIC_WORD = re.compile(r"[\u0621-\u064a\u066e-\u06d3]+")
_LATIN_WORD = re.compile(r"[a-z0-9]+")


def _prepare(text: str) -> str:
    for pattern in (_MASK, LINK, _REDACTED):
        text = pattern.sub(" ", text)
    return text


def _is_word(token: str) -> bool:
    """Digits may stand for letters in Arabizi ("7ta"), but not dominate ("3500e")."""
    letters = sum(char.isalpha() for char in token)
    return letters > 0 and letters >= len(token) - letters


def _arabic(text: str) -> list[str]:
    marked = unicodedata.normalize("NFKC", _prepare(clean_text(text)))
    plain = _ARABIC_MARKS.sub("", marked).translate(_ARABIC_VARIANTS)
    return _ARABIC_WORD.findall(plain)


def _latin(text: str) -> list[str]:
    split = unicodedata.normalize("NFKD", _prepare(clean_text(text)).casefold())
    plain = "".join(char for char in split if not unicodedata.combining(char))
    return [token for token in _LATIN_WORD.findall(plain) if _is_word(token)]


def arabic_texts(texts: Iterable[str]) -> list[str]:
    return [" ".join(_arabic(text)) for text in texts]


def french_texts(texts: Iterable[str]) -> list[str]:
    return [" ".join(_latin(text)) for text in texts]


def darija_texts(texts: Iterable[str]) -> list[str]:
    """Darija is written in both scripts, so keep the words of both."""
    return [" ".join(_arabic(text) + _latin(text)) for text in texts]
