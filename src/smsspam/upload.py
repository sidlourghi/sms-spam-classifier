"""Read an uploaded .txt or .csv file of messages, and write the results."""

import codecs
import csv
import io

import pandas as pd

MAX_MESSAGES = 50_000
_SEPARATORS = ",;\t"
# Stands for "no separator" in a CSV file with a single column.
_NONE = "\x1f"
_MESSAGE_COLUMNS = ("message", "text", "sms", "body", "content", "texte", "contenu")
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def decode(content: bytes) -> str:
    """UTF-16 with a mark, then UTF-8, then the Windows encoding for Arabic and French."""
    if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return content.decode("utf-16")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1256")


def _csv_rows(text: str) -> list[list[str]]:
    first_line = text.lstrip("\r\n").split("\n", 1)[0]
    separator = max(_SEPARATORS, key=first_line.count)
    if separator not in first_line:
        separator = _NONE
    return [row for row in csv.reader(io.StringIO(text, newline=""), delimiter=separator) if row]


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    unique = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        unique.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return unique


def _csv_table(text: str, has_header: bool) -> pd.DataFrame:
    try:
        rows = _csv_rows(text)
    except csv.Error as error:
        raise ValueError(f"The file is not a readable CSV: {error}") from error
    width = max((len(row) for row in rows), default=0)
    names = rows.pop(0) if has_header and rows else []
    names = [name.strip() for name in names] + [""] * (width - len(names))
    columns = _unique([name or f"column {n}" for n, name in enumerate(names, 1)])
    return pd.DataFrame([row + [""] * (width - len(row)) for row in rows], columns=columns)


def read_table(name: str, content: bytes, has_header: bool = True) -> pd.DataFrame:
    """One row per message. Every cell stays text, so "NA" or "007" are not altered."""
    text = decode(content)
    if name.lower().endswith(".csv"):
        table = _csv_table(text, has_header)
    else:
        lines = text.replace("\r\n", "\n").removesuffix("\n").split("\n")
        table = pd.DataFrame({"message": lines})
    if not any(cell.strip() for column in table for cell in table[column]):
        raise ValueError("The file has no messages")
    if len(table) > MAX_MESSAGES:
        raise ValueError(f"The file has {len(table):,} messages; at most {MAX_MESSAGES:,} fit")
    return table


def suggest_column(table: pd.DataFrame) -> str:
    """A column with a usual name, or else the one with the longest cells."""
    for column in table.columns:
        if column.lower() in _MESSAGE_COLUMNS:
            return column
    return max(table.columns, key=lambda column: table[column].str.len().mean())


def results_csv(results: pd.DataFrame) -> bytes:
    """CSV that Excel opens correctly and that cannot run a message as a formula."""
    safe = results.copy()
    for column in safe.select_dtypes(exclude="number"):
        cells = safe[column].astype(str)
        safe[column] = cells.where(~cells.str.startswith(_FORMULA_STARTS), "'" + cells)
    return safe.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")
