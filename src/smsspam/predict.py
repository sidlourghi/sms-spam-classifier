"""Classify one message with the saved model.

Usage: python -m smsspam.predict "your message"
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib

from smsspam import config
from smsspam.explain import word_contributions
from smsspam.pipelines import spam_scores


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float
    threshold: float
    words: list[tuple[str, float]]


def load_model(path: Path) -> dict:
    """Load a model written by training. Only load files you created: joblib uses pickle."""
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run: python -m smsspam.train")
    return joblib.load(path)


def predict(model: dict, text: str) -> Prediction:
    if not text.strip():
        raise ValueError("The message is empty")
    pipeline, threshold = model["pipeline"], model["threshold"]
    score = float(spam_scores(pipeline, [text])[0])
    label = "spam" if score >= threshold else "ham"
    return Prediction(label, score, threshold, word_contributions(pipeline, text))


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an SMS message.")
    parser.add_argument("message")
    arguments = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    try:
        result = predict(load_model(config.MODEL_PATH), arguments.message)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    print(f"label: {result.label}")
    print(f"spam score: {result.score:.3f} (spam if at least {result.threshold:.3f})")
    print("strongest words (+ towards spam, - towards ham):")
    for word, value in result.words[:8]:
        print(f"  {value:+.3f}  {word}")


if __name__ == "__main__":
    main()
