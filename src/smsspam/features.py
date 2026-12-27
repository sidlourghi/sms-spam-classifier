"""Model-side text preparation and hand-made features. Nothing is fitted here."""

import math
import re
from collections.abc import Callable, Iterable

import numpy as np

from smsspam.clean import clean_text

# Anonymisation tokens of the NUS corpus; they occur only in ham, so they are removed.
_PLACEHOLDERS = re.compile(r"<(?:#|DECIMAL|TIME|URL|EMAIL)>")
_SPACES = re.compile(r" {2,}")
_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|co\.uk|net|org|uk|biz|info)\b")
_PHONE = re.compile(r"(?<!\d)\+?\d(?:[\s-]?\d){6,}")
_CURRENCY = re.compile(r"[£$€¥]")


def model_texts(texts: Iterable[str]) -> list[str]:
    """Clean raw messages the same way for training and prediction."""
    stripped = (_PLACEHOLDERS.sub(" ", clean_text(text)) for text in texts)
    return [_SPACES.sub(" ", text).strip() for text in stripped]


def _capital_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    return sum(char.isupper() for char in letters) / len(letters) if letters else 0.0


SIMPLE_FEATURES: dict[str, Callable[[str], float]] = {
    "length": lambda text: math.log1p(len(text)),
    "digits": lambda text: math.log1p(sum(char.isdigit() for char in text)),
    "url": lambda text: float(bool(_URL.search(text))),
    "phone": lambda text: float(bool(_PHONE.search(text))),
    "currency": lambda text: float(bool(_CURRENCY.search(text))),
    "capital_ratio": _capital_ratio,
}


def simple_feature_matrix(texts: Iterable[str], names: tuple[str, ...]) -> np.ndarray:
    return np.array([[SIMPLE_FEATURES[name](text) for name in names] for text in texts])


def digits_as_zero(texts: Iterable[str]) -> list[str]:
    """Like model_texts, but keeps only where the digits are, not which digits."""
    return [re.sub(r"\d", "0", text) for text in model_texts(texts)]
