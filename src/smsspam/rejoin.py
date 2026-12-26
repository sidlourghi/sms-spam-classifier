"""Put back together words that were split to hide them, such as "F R E E" or "F.R.E.E".

The trained model is not involved: this changes what the English model is given to
read. Messages without a split word reach it exactly as before.
"""

import re

_LETTER = r"[^\W\d_]"
# At least three single letters with the same separator between them. Two would also
# match "e.g." and "p.m.".
_SPLIT_WORD = re.compile(rf"(?<!\w){_LETTER}(\s+|[.\-_*/]){_LETTER}(?:\1{_LETTER})+(?!\w)")


def _join(match: re.Match) -> str:
    joined = match.group().replace(match.group(1), "")
    # "x x x" is a row of kisses, not a word.
    return match.group() if len(set(joined.lower())) == 1 else joined


def rejoin(text: str) -> str:
    return _SPLIT_WORD.sub(_join, text)
