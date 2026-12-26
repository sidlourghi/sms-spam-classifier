"""Turn the English model's score into a chance of spam (Platt scaling).

Usage: python -m smsspam.calibrate   (after training the English model)

A one-variable logistic regression maps scores to chances. It is fitted on
out-of-fold training scores and checked on the validation messages. The model, its
threshold and its results stay the same. French and Arabic keep their raw score:
they wrongly flag many genuine notices, so a confident percentage would mislead.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from smsspam import config
from smsspam.extras import save_extra
from smsspam.load import Messages, load_split, write_json
from smsspam.model import CHANCE_LIMITS, load_model, spam_chance
from smsspam.pipelines import out_of_fold_scores, spam_scores

CALIBRATION_FILE = "calibration.json"
GROUPS = (0.0, 0.1, 0.5, 0.9, 1.0)


def fit_calibration(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    fitted = LogisticRegression().fit(scores.reshape(-1, 1), labels)
    return {"slope": float(fitted.coef_[0, 0]), "intercept": float(fitted.intercept_[0])}


def calibration_check(labels: np.ndarray, chances: np.ndarray, spam_share: float) -> dict:
    """Compare chances with outcomes. The Brier score is the mean squared error."""
    groups = []
    for low, high in pairwise(GROUPS):
        inside = (chances >= low) & ((chances < high) | (high == GROUPS[-1]))
        mean = float(chances[inside].mean()) if inside.any() else None
        groups.append(
            {
                "from": low,
                "to": high,
                "messages": int(inside.sum()),
                "mean_chance": mean,
                "spam": int(labels[inside].sum()),
            }
        )
    return {
        "brier_score": float(brier_score_loss(labels, chances)),
        "brier_score_if_always_the_average": float(
            brier_score_loss(labels, np.full(len(labels), spam_share))
        ),
        "groups": groups,
    }


def save_calibration(models_dir: Path, calibration: dict[str, float]) -> None:
    save_extra(models_dir, CALIBRATION_FILE, "en", calibration)


def describe_cutoffs(model: dict) -> str:
    """Where the results change, as chances. The threshold is rarely at 50%."""
    threshold, margin = model["threshold"], model.get("margin", 0.0)
    points = np.array([threshold - margin, threshold, threshold + margin])
    low, middle, high = spam_chance(points, model["calibration"])
    if margin == 0:
        return f"Spam from {middle:.0%}."
    return f"Spam from {middle:.0%}, but unsure between {low:.0%} and {high:.0%}."


def main() -> None:
    model = load_model(config.MODEL_PATH)
    train, val = (
        Messages.from_frame(load_split(config.PROCESSED_DIR / f"{name}.csv"))
        for name in ("train", "val")
    )
    calibration = fit_calibration(train.labels, out_of_fold_scores(model["pipeline"], train))
    save_calibration(config.MODELS_DIR, calibration)
    chances = spam_chance(spam_scores(model["pipeline"], val.texts), calibration)
    spam_share = float(train.labels.mean())
    report = {
        **calibration,
        "limits": CHANCE_LIMITS,
        "training_spam_share": spam_share,
        "chance_at_threshold": float(spam_chance(np.array([model["threshold"]]), calibration)[0]),
        "validation": calibration_check(val.labels, chances, spam_share),
    }
    write_json(report, config.REPORTS_DIR / "calibration_results.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
