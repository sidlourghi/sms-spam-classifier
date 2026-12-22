"""Read the raw tab-separated SMS file without silently altering rows."""

from pathlib import Path

import pandas as pd

LABELS = ("ham", "spam")


def load_messages(path: Path) -> pd.DataFrame:
    """Return one row per line with columns id, label and text.

    Lines are split on "\\n" only: CSV quoting rules and str.splitlines()
    would merge or break messages that contain quotes or unusual characters.
    """
    lines = path.read_bytes().decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    rows = [_parse_line(line.removesuffix("\r"), number) for number, line in enumerate(lines, 1)]
    frame = pd.DataFrame(rows, columns=["label", "text"])
    frame.insert(0, "id", range(len(frame)))
    return frame


def load_split(path: Path) -> pd.DataFrame:
    """Read a saved split; texts such as "NA" must stay text."""
    return pd.read_csv(path, encoding="utf-8", keep_default_na=False)


def _parse_line(line: str, number: int) -> tuple[str, str]:
    label, separator, text = line.partition("\t")
    if label not in LABELS or not separator:
        raise ValueError(f"Malformed line {number}: expected 'ham|spam<TAB>message'")
    return label, text
