"""Read the two collections used only for the test on newer messages (docs/new_data_test.md)."""

import csv
import re
from pathlib import Path

import pandas as pd

INBOX_FILE = "text-messages.csv"
COMPILATION_FILE = "mixed-smishing.csv"
_REDACTED = "<REDACTED>"
_INBOX_LABELS = {"spam": "spam", "ads": "ads", "gov": "ham"}
# A phone number, also when a spreadsheet has shortened it to "2.35E+12".
_PHONE_NUMBER = re.compile(r"[\d.]+E\+\d+|\+?\d(?:[\s-]*\d){7,}")


def _read(path: Path) -> pd.DataFrame:
    """Rows with the expected number of fields. The two others hold only redacted text."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        header, *rows = csv.reader(file)
    return pd.DataFrame([row for row in rows if len(row) == len(header)], columns=header)


def _frame(texts: pd.Series, labels: pd.Series, sources: pd.Series, name: str) -> pd.DataFrame:
    data = pd.DataFrame({"text": texts, "label": labels, "source": sources, "collection": name})
    return data.reset_index(drop=True)


def load_inbox(raw_dir: Path) -> pd.DataFrame:
    """One person's messages. A few private notices were left unredacted; they are not used."""
    data = _read(raw_dir / INBOX_FILE)
    data = data[
        data["category"].isin(list(_INBOX_LABELS)) & (data["text"].str.strip() != _REDACTED)
    ]
    labels = data["category"].map(_INBOX_LABELS)
    return _frame(data["text"], labels, "inbox_" + data["category"], "inbox")


def exais_source(sender: str) -> str:
    """People write from phone numbers; banks and operators from names or short numbers."""
    is_person = _PHONE_NUMBER.fullmatch(sender.strip())
    return "exais_people" if is_person else "exais_services"


def _source(row: pd.Series) -> str | None:
    """None for the UCI messages and their copy, which this project already uses."""
    if row["label"] == "scam":
        return "gateway"
    if row["objectID"].startswith("exais"):
        return exais_source(row["src"])
    return "authors_services" if row["objectID"].startswith("audr") else None


def load_compilation(raw_dir: Path) -> pd.DataFrame:
    data = _read(raw_dir / COMPILATION_FILE)
    sources = data.apply(_source, axis=1)
    data, sources = data[sources.notna()], sources[sources.notna()]
    labels = data["label"].replace({"scam": "spam"})
    return _frame(data["message"], labels, sources, "compilation")
