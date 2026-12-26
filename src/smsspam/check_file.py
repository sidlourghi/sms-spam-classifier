"""Test the app's models on your own labelled messages, without teaching them anything.

Usage: python -m smsspam.check_file my_messages.csv [--language auto|en|fr|ar|darija]

The file needs the columns text and label (ham or spam).
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from smsspam import config
from smsspam.evaluate import wilson_interval
from smsspam.languages import LANGUAGES
from smsspam.review import AUTO, Reviewer, load_reviewer, notices
from smsspam.sources import read_labelled


def share_flagged(flags: Sequence[bool] | np.ndarray) -> dict:
    """Share of messages marked as spam, with its 95% confidence interval."""
    total, flagged = len(flags), int(sum(flags))
    return {
        "messages": total,
        "flagged": flagged,
        "share": flagged / total if total else None,
        "ci95": wilson_interval(flagged, total) if total else None,
    }


def check(reviewer: Reviewer, data: pd.DataFrame, choice: str) -> dict:
    """Spam caught and ham wrongly flagged. "Unsure" counts as the side it leans to."""
    results = reviewer.review(data["text"].tolist(), choice)
    scored = results["score"].notna().to_numpy()
    flagged = (results["score"] >= results["threshold"]).to_numpy()
    labels = data["label"].to_numpy()
    report: dict = {
        label: share_flagged(flagged[scored & (labels == label)]) for label in ("spam", "ham")
    }
    report["unsure"] = int((results["result"] == "unsure").sum())
    report["not_scored"] = int((~scored).sum())
    report["languages"] = sorted(set(results["language"]) - {""})
    return report


def _line(text: str, result: dict) -> str:
    if not result["messages"]:
        return f"{text}: no messages"
    low, high = result["ci95"]
    return (
        f"{text}: {result['flagged']} of {result['messages']} = {result['share']:.1%} "
        f"(95% interval {low:.1%} to {high:.1%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the models on your own messages.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--language", choices=[AUTO, *LANGUAGES], default=AUTO)
    arguments = parser.parse_args()
    try:
        data = read_labelled(arguments.file)
        report = check(load_reviewer(config.MODELS_DIR), data, arguments.language)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    print(_line("Spam caught", report["spam"]))
    print(_line("Normal messages wrongly marked as spam", report["ham"]))
    print(f"Marked unsure: {report['unsure']}. Empty or unreadable: {report['not_scored']}.")
    print(f"Models used: {', '.join(report['languages'])}")
    for notice in notices(set(report["languages"])):
        print(f"note: {notice}")


if __name__ == "__main__":
    main()
