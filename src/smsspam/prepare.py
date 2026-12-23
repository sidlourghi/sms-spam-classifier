"""Check, deduplicate and split the raw data.

Usage: python -m smsspam.prepare [--language en|ar|fr|darija]
"""

import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from smsspam.clean import clean_text, dedup_key
from smsspam.config import SEED
from smsspam.dedup import best_similarity, closest, deduplicate, vectorise
from smsspam.languages import Language, language_from_command_line
from smsspam.load import load_split, write_csv, write_json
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


def max_cross_split_similarity(
    splits: dict[str, pd.DataFrame], key: Callable[[str], str] = dedup_key
) -> float:
    """Highest similarity between any two messages from different splits."""
    keys = [key(text) for part in splits.values() for text in part["text"]]
    names = pd.Series([name for name, part in splits.items() for _ in range(len(part))])
    vectors = vectorise(keys)
    highest = 0.0
    for name in splits:
        inside = (names == name).to_numpy()
        highest = max(highest, float(closest(vectors[inside], vectors[~inside]).max()))
    return highest


def train_neighbour_counts(
    splits: dict[str, pd.DataFrame], level: float, key: Callable[[str], str] = dedup_key
) -> dict:
    """Held-out messages that still have a training message at least this similar."""
    train = splits["train"]["text"]
    return {
        name: class_counts(splits[name][best_similarity(splits[name]["text"], train, key) >= level])
        for name in ("val", "test")
    }


def save_split(part: pd.DataFrame, path: Path) -> None:
    write_csv(part, path)
    if load_split(path)["text"].tolist() != part["text"].tolist():
        raise ValueError(f"{path.name} did not survive the CSV round trip")


def check_no_leakage(similarity: float, threshold: float) -> None:
    if similarity >= threshold:
        raise ValueError(f"Split leakage: messages with similarity {similarity} across splits")


def split_off_wordless(data: pd.DataFrame, language: Language) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate messages in which cleaning leaves nothing for the model to read."""
    has_words = pd.Series([bool(text) for text in language.clean(data["text"])], index=data.index)
    return data[has_words], data[~has_words]


def build_report(
    language: Language,
    data: pd.DataFrame,
    kept: pd.DataFrame,
    removed: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
) -> dict:
    similarity = max_cross_split_similarity(splits, language.key)
    check_no_leakage(similarity, language.near_duplicate_threshold)
    return {
        "raw": {"total": len(data), **class_counts(data)},
        "raw_length_characters": length_summary(data),
        "encoding": encoding_checks(data),
        "near_duplicate_threshold": language.near_duplicate_threshold,
        "removed": removal_counts(data, removed),
        "removed_total": len(removed),
        "label_conflicts": label_conflicts(data, removed),
        "after_dedup": {"total": len(kept), **class_counts(kept)},
        "splits": {n: {"total": len(p), **class_counts(p)} for n, p in splits.items()},
        "seed": SEED,
        "max_cross_split_similarity": similarity,
        "train_neighbours_of_held_out": {
            str(level): train_neighbour_counts(splits, level, language.key)
            for level in language.residual_levels
        },
    }


def run(language: Language, raw_dir: Path, processed_dir: Path, reports_dir: Path) -> dict:
    data = language.load(raw_dir)
    usable, wordless = split_off_wordless(data, language)
    kept, removed = deduplicate(usable, language.near_duplicate_threshold, language.key)
    splits = split_data(kept, SEED)
    report = build_report(language, data, kept, removed, splits)
    if len(wordless):
        report["removed_without_words"] = class_counts(wordless)
    for name, part in splits.items():
        save_split(part, processed_dir / f"{name}.csv")
    write_csv(removed, processed_dir / "removed_duplicates.csv")
    write_json(report, reports_dir / "data_report.json")
    return report


def main(arguments: Sequence[str] | None = None) -> None:
    language = language_from_command_line("Prepare the data of one language.", arguments)
    try:
        report = run(language, language.raw_dir, language.processed_dir, language.reports_dir)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
