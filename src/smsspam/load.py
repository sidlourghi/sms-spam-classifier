"""Read and write project files without silently altering messages."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ("ham", "spam")


@dataclass(frozen=True)
class Messages:
    """Texts with numeric labels: 1 for spam, 0 for ham."""

    texts: list[str]
    labels: np.ndarray

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> "Messages":
        return cls(frame["text"].tolist(), (frame["label"] == "spam").astype(int).to_numpy())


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


def write_json(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def write_csv(frame: pd.DataFrame, path: Path, float_format: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path, index=False, encoding="utf-8", lineterminator="\n", float_format=float_format
    )
