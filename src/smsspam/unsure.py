"""Choose how close to the threshold a score must be to count as "unsure".

Usage: python -m smsspam.unsure   (after training the models)

The range covers the 2% of validation messages nearest the threshold, on both
sides. It changes what the app says, not the models or their test results.
"""

import json
from pathlib import Path

import numpy as np

from smsspam import config
from smsspam.languages import LANGUAGES, Language
from smsspam.load import Messages, load_split, write_json
from smsspam.model import fingerprint, load_model
from smsspam.pipelines import out_of_fold_scores, spam_scores

UNSURE_SHARE = 0.02
MARGINS_FILE = "unsure.json"


def choose_margin(scores: np.ndarray, threshold: float, share: float = UNSURE_SHARE) -> float:
    return float(np.quantile(np.abs(scores - threshold), share))


def range_check(labels: np.ndarray, scores: np.ndarray, threshold: float, margin: float) -> dict:
    """How many messages fall in the range, and how many of the mistakes."""
    unsure = np.abs(scores - threshold) <= margin
    wrong = (scores >= threshold) != (labels == 1)
    return {
        "messages": len(scores),
        "unsure": int(unsure.sum()),
        "mistakes": int(wrong.sum()),
        "mistakes_unsure": int((unsure & wrong).sum()),
    }


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_margin(models_dir: Path, code: str, margin: float) -> None:
    model_path = models_dir / LANGUAGES[code].model_path.name
    entry = {"margin": margin, "model": fingerprint(model_path)}
    write_json({**_read(models_dir / MARGINS_FILE), code: entry}, models_dir / MARGINS_FILE)


def load_margins(models_dir: Path) -> dict[str, float]:
    """Only the margins that were chosen for the current models."""
    margins = {}
    for code, entry in _read(models_dir / MARGINS_FILE).items():
        path = models_dir / LANGUAGES[code].model_path.name
        if path.exists() and fingerprint(path) == entry["model"]:
            margins[code] = entry["margin"]
    return margins


def run(language: Language) -> dict:
    model = load_model(language.model_path)
    threshold = model["threshold"]
    train, val = (
        Messages.from_frame(load_split(language.processed_dir / f"{name}.csv"))
        for name in ("train", "val")
    )
    val_scores = spam_scores(model["pipeline"], val.texts)
    margin = choose_margin(val_scores, threshold)
    train_scores = out_of_fold_scores(model["pipeline"], train)
    save_margin(config.MODELS_DIR, language.code, margin)
    return {
        "share": UNSURE_SHARE,
        "margin": margin,
        "validation": range_check(val.labels, val_scores, threshold, margin),
        "training_out_of_fold": range_check(train.labels, train_scores, threshold, margin),
    }


def main() -> None:
    report = {code: run(la) for code, la in LANGUAGES.items() if la.model_path.exists()}
    write_json(report, config.REPORTS_DIR / "unsure_results.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
