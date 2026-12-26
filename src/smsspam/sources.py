"""Read the Arabic, French and Darija raw files into id, label and text columns."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from smsspam.config import SEED
from smsspam.load import LABELS
from smsspam.upload import read_table

# 88milSMS has 88,522 messages, many from a few heavy texters. A small quota per
# donor gives varied ham and keeps the classes within reach of each other.
HAM_PER_DONOR = 20
ARABIC_FILE = "ARA_SMS_Dataset_Final.csv"
HAM_FILE = "cmr-88milsms-tei-v1.xml"
SPAM_FILE = "final_dataset_output.csv"
_TEI = "{http://www.tei-c.org/ns/1.0}"
_SPACES = re.compile(r"\s+")
# Rows that are not scams: replies from, or warnings by, reporting services.
_NOT_A_SCAM = re.compile(r"(?i)33700|signalement|smishing")


def _frame(labels: pd.Series, texts: pd.Series) -> pd.DataFrame:
    data = pd.DataFrame({"label": labels.to_list(), "text": texts.to_list()})
    if not data["label"].isin(LABELS).all():
        raise ValueError("Every label must be ham or spam")
    data.insert(0, "id", range(len(data)))
    return data


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)


def load_arabic(raw_dir: Path) -> pd.DataFrame:
    data = _read_csv(raw_dir / ARABIC_FILE)
    return _frame(data["Label"], data["Message"])


def _visible_text(element: ET.Element) -> str:
    """Text of a message without the anonymisation and emoji annotations (<fs>)."""
    parts = [element.text or ""]
    for child in element:
        if child.tag != f"{_TEI}fs":
            parts.append(_visible_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def read_88milsms(path: Path) -> pd.DataFrame:
    """Return the donor and text of each message in the TEI corpus file."""
    posts = ET.parse(path).getroot().iter(f"{_TEI}post")
    rows = [(post.get("who"), _SPACES.sub(" ", _visible_text(post)).strip()) for post in posts]
    return pd.DataFrame(rows, columns=["donor", "text"])


def load_french(raw_dir: Path) -> pd.DataFrame:
    ham = read_88milsms(raw_dir / HAM_FILE)
    ham = ham.sample(frac=1, random_state=SEED).groupby("donor").head(HAM_PER_DONOR).sort_index()
    reports = _read_csv(raw_dir / SPAM_FILE)
    is_french = reports["language"].str.strip().str.lower() == "french"
    spam = reports.loc[is_french & ~reports["text"].str.contains(_NOT_A_SCAM), ["text"]]
    data = pd.concat([ham.assign(label="ham"), spam.assign(label="spam")], ignore_index=True)
    return _frame(data["label"], data["text"])


def load_darija(raw_dir: Path) -> pd.DataFrame:
    """Read the user's own file; no public labelled Darija SMS set was found."""
    path = raw_dir / "darija.csv"
    if not path.exists():
        raise FileNotFoundError(f"Put your own labelled messages in {path} (columns: text,label)")
    return read_labelled(path)


def read_labelled(path: Path) -> pd.DataFrame:
    """Read a CSV file with the columns text and label (ham or spam)."""
    data = read_table(path.name, path.read_bytes())
    if not {"text", "label"} <= set(data.columns):
        raise ValueError(f"{path.name} needs columns named text and label")
    return _frame(data["label"].str.strip().str.lower(), data["text"])
