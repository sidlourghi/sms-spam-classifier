"""Stateless text cleaning. Nothing here is fitted on data."""

import html
import re

_WHITESPACE = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")
_NON_WORD = re.compile(r"[^\w\s]|_")
# Windows-1252 punctuation that survives in the file as C1 control characters.
_CP1252 = {
    code: bytes([code]).decode("cp1252", errors="ignore") or " " for code in range(0x80, 0xA0)
}


def clean_text(text: str) -> str:
    """Decode HTML entities and tidy whitespace; keep case, digits, punctuation."""
    repaired = html.unescape(text).translate(_CP1252)
    return _WHITESPACE.sub(" ", repaired).strip()


def dedup_key(text: str) -> str:
    """Aggressively normalised form, used only to match duplicates."""
    base = clean_text(text).casefold()
    words = _NON_WORD.sub(" ", _DIGITS.sub("0", base))
    key = _WHITESPACE.sub(" ", words).strip()
    return key or base
