"""Newer English messages for training (plan: docs/retraining.md).

The old train, validation and test files are not changed. The newer messages are
prepared from the downloaded files each time, and are never written to reports/.
"""

import re

import pandas as pd
from sklearn.model_selection import train_test_split

from smsspam import config
from smsspam.external import language_group, without_known_messages
from smsspam.external_sources import load_compilation, load_inbox
from smsspam.load import load_messages

VALIDATION_SHARE = 0.15
# Left by whoever published the messages. In training they would give away the source.
SOURCE_MARKS = re.compile(r"\[email\s+protected\]|\*{3,}|X{4,}")


def origin(source: str) -> str:
    """Where a source comes from: "exais_people" and "exais_services" are both "exais"."""
    return source.split("_")[0]


def training_messages(data: pd.DataFrame) -> pd.DataFrame:
    """English spam and ham without marks of their source. Adverts are neither."""
    usable = (data["group"] == "english") & data["label"].isin(["spam", "ham"])
    kept = data[usable & ~data["text"].str.contains(SOURCE_MARKS)]
    return kept.assign(origin=kept["source"].map(origin)).reset_index(drop=True)


def load_newer() -> pd.DataFrame:
    """Distinct newer messages, none of them close to one of the old messages."""
    known = load_messages(config.RAW_FILE)["text"].tolist()
    collections = [load(config.EXTERNAL_DIR) for load in (load_inbox, load_compilation)]
    data = without_known_messages(pd.concat(collections, ignore_index=True), known)
    return data.assign(group=data["text"].map(language_group))


def split_newer(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, val = train_test_split(
        data, test_size=VALIDATION_SHARE, stratify=data["source"], random_state=config.SEED
    )
    return train, val
