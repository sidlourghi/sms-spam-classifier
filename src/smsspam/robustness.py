"""Simple, deterministic ways a spammer might disguise words."""

import re
from collections.abc import Callable

TRIGGER_WORDS = frozenset(
    {"free", "win", "won", "claim", "prize", "cash", "call", "txt", "text", "urgent"}
    | {"reply", "stop", "mobile", "service"}
)
_LEET = str.maketrans("aeiosAEIOS", "4310543105")
_WORD = re.compile(r"[A-Za-z]{3,}")

PERTURBATIONS: dict[str, Callable[[str], str]] = {
    "leetspeak": lambda word: word.translate(_LEET),
    "spaced_letters": " ".join,
    "added_punctuation": ".".join,
}


def perturb(text: str, change: Callable[[str], str], words: frozenset[str] | None) -> str:
    """Apply change to the listed words, or to every word of 3+ letters if words is None."""

    def replace(match: re.Match) -> str:
        word = match.group()
        return change(word) if words is None or word.lower() in words else word

    return _WORD.sub(replace, text)
