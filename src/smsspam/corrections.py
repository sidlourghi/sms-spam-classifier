"""Keep messages that the user has labelled, as future training or test data."""

from pathlib import Path

import pandas as pd

from smsspam.load import LABELS, load_split, write_csv

COLUMNS = ["text", "label", "model_result", "language"]


def load_votes(path: Path) -> pd.DataFrame:
    return load_split(path) if path.exists() else pd.DataFrame(columns=COLUMNS, dtype=object)


def replace_votes(path: Path, votes: pd.DataFrame) -> None:
    if not votes["label"].isin(LABELS).all():
        raise ValueError("The label must be ham or spam")
    # Write aside first, so that a failure cannot damage the messages already saved.
    temporary = path.with_name(path.name + ".tmp")
    write_csv(votes[COLUMNS], temporary)
    temporary.replace(path)


def save_label(path: Path, text: str, label: str, model_result: str, language: str) -> int:
    """Add one message, or replace its earlier label. Return how many are saved."""
    votes = load_votes(path)
    row = pd.DataFrame([[text, label, model_result, language]], columns=COLUMNS)
    votes = pd.concat([votes[votes["text"] != text], row], ignore_index=True)
    replace_votes(path, votes)
    return len(votes)


def count_votes(votes: pd.DataFrame) -> pd.DataFrame:
    """Votes per language; Darija counts as one language whichever model read it."""
    languages = votes["language"].str.replace(r" \(.*\)$", "", regex=True)
    counts = pd.crosstab(languages, votes["label"]).reindex(columns=["spam", "ham"], fill_value=0)
    counts.columns = ["spam", "not spam"]
    return counts.rename_axis("language").reset_index()
