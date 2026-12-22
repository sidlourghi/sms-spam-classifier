"""Check, deduplicate and split the raw data.

Usage: python -m smsspam.prepare
"""

import json

import pandas as pd

from smsspam.clean import clean_text, dedup_key
from smsspam.config import (
    NEAR_DUPLICATE_THRESHOLD,
    PROCESSED_DIR,
    RAW_FILE,
    REPORTS_DIR,
    RESIDUAL_LEVELS,
    SEED,
)
from smsspam.dedup import deduplicate, vectorise
from smsspam.load import load_messages, load_split
from smsspam.split import split_data

ENCODING_PATTERNS = {
    "html_entity": r"&(?:amp|lt|gt|quot|#\d+);",
    "mojibake": r"Ã.|â€|Â[^\s\w]",
    "replacement_character": "\ufffd",
    "control_character": r"[\x00-\x08\x0b-\x1f\x7f-\x9f]",
    "non_ascii": r"[^\x00-\x7f]",
}


def class_counts(data: pd.DataFrame) -> dict[str, int]:
    return {label: int((data["label"] == label).sum()) for label in ("ham", "spam")}


def length_summary(data: pd.DataFrame) -> dict[str, dict[str, float]]:
    lengths = data["text"].map(clean_text).str.len()
    summary = lengths.groupby(data["label"]).agg(["min", "median", "mean", "max"])
    return {label: row.round(1).to_dict() for label, row in summary.iterrows()}


def encoding_checks(data: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Count the messages of each class that show each problem."""
    checks = {
        name: class_counts(data[data["text"].str.contains(pattern, regex=True)])
        for name, pattern in ENCODING_PATTERNS.items()
    }
    checks["empty_after_cleaning"] = class_counts(data[data["text"].map(clean_text) == ""])
    return checks


def removal_counts(data: pd.DataFrame, removed: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {
        stage: class_counts(data[data["id"].isin(removed.loc[removed["stage"] == stage, "id"])])
        for stage in ("exact", "normalised", "fuzzy")
    }


def label_conflicts(data: pd.DataFrame, removed: pd.DataFrame) -> int:
    """Removed messages whose label differs from the copy that was kept."""
    labels = data.set_index("id")["label"]
    return int((labels[removed["id"]].to_numpy() != labels[removed["kept_id"]].to_numpy()).sum())


def max_cross_split_similarity(splits: dict[str, pd.DataFrame]) -> float:
    """Highest similarity between any two messages from different splits."""
    keys = [dedup_key(text) for part in splits.values() for text in part["text"]]
    names = pd.Series([name for name, part in splits.items() for _ in range(len(part))])
    vectors = vectorise(keys)
    highest = 0.0
    for name in splits:
        inside = (names == name).to_numpy()
        highest = max(highest, float((vectors[inside] @ vectors[~inside].T).max()))
    return highest


def train_neighbour_counts(splits: dict[str, pd.DataFrame], level: float) -> dict:
    """Held-out messages that still have a training message at least this similar."""
    train = [dedup_key(text) for text in splits["train"]["text"]]
    counts = {}
    for name in ("val", "test"):
        part = splits[name]
        vectors = vectorise(train + [dedup_key(text) for text in part["text"]])
        best = (vectors[len(train):] @ vectors[: len(train)].T).max(axis=1).toarray().ravel()
        counts[name] = class_counts(part[best >= level])
    return counts


def save_split(part: pd.DataFrame, name: str) -> None:
    path = PROCESSED_DIR / f"{name}.csv"
    part.to_csv(path, index=False, encoding="utf-8")
    if load_split(path)["text"].tolist() != part["text"].tolist():
        raise ValueError(f"{path.name} did not survive the CSV round trip")


def check_no_leakage(similarity: float, threshold: float) -> None:
    if similarity >= threshold:
        raise ValueError(f"Split leakage: messages with similarity {similarity} across splits")


def build_report(data, kept, removed, splits) -> dict:
    similarity = max_cross_split_similarity(splits)
    check_no_leakage(similarity, NEAR_DUPLICATE_THRESHOLD)
    return {
        "raw": {"total": len(data), **class_counts(data)},
        "raw_length_characters": length_summary(data),
        "encoding": encoding_checks(data),
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "removed": removal_counts(data, removed),
        "removed_total": len(removed),
        "label_conflicts": label_conflicts(data, removed),
        "after_dedup": {"total": len(kept), **class_counts(kept)},
        "splits": {n: {"total": len(p), **class_counts(p)} for n, p in splits.items()},
        "seed": SEED,
        "max_cross_split_similarity": similarity,
        "train_neighbours_of_held_out": {
            str(level): train_neighbour_counts(splits, level) for level in RESIDUAL_LEVELS
        },
    }


def main() -> None:
    data = load_messages(RAW_FILE)
    kept, removed = deduplicate(data, NEAR_DUPLICATE_THRESHOLD)
    splits = split_data(kept, SEED)
    report = json.dumps(build_report(data, kept, removed, splits), indent=2)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        save_split(part, name)
    removed.to_csv(PROCESSED_DIR / "removed_duplicates.csv", index=False, encoding="utf-8")
    (REPORTS_DIR / "data_report.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
