"""Score the frozen model on the test split. Nothing is chosen or tuned here.

Usage: python -m smsspam.evaluate [--language en|ar|fr|darija]
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from smsspam.charts import plot_confusion
from smsspam.dedup import best_similarity
from smsspam.languages import ENGLISH, Language, language_from_command_line
from smsspam.load import Messages, load_split, write_csv, write_json
from smsspam.metrics import evaluate
from smsspam.model import load_model
from smsspam.pipelines import spam_scores
from smsspam.train import baseline_results


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion; sensible for small counts."""
    if total == 0:
        return (0.0, 1.0)
    share = successes / total
    denominator = 1 + z**2 / total
    centre = (share + z**2 / (2 * total)) / denominator
    half = z * math.sqrt(share * (1 - share) / total + z**2 / (4 * total**2)) / denominator
    return (centre - half, centre + half)


def with_intervals(result: dict) -> dict:
    tp, fp, fn = result["tp"], result["fp"], result["fn"]
    return {
        **result,
        "recall_95ci": wilson_interval(tp, tp + fn),
        "precision_95ci": wilson_interval(tp, tp + fp) if tp + fp else None,
    }


def recall_by_similarity(
    train: Messages, test: Messages, flagged: np.ndarray, language: Language
) -> dict:
    """Spam caught among test messages with and without a similar training message."""
    level = min(language.residual_levels)
    similar = best_similarity(test.texts, train.texts, language.key) >= level
    spam = test.labels == 1
    groups = {"with_similar_train_message": similar, "without_similar_train_message": ~similar}
    counts = {
        name: {"spam": int((mask & spam).sum()), "caught": int((mask & spam & flagged).sum())}
        for name, mask in groups.items()
    }
    return {"level": level, **counts}


def build_report(
    train: Messages, test: Messages, scores: np.ndarray, model: dict, language: Language
) -> dict:
    results = {
        **baseline_results(train, test, language),
        "final_model": evaluate(test.labels, scores, model["threshold"]),
    }
    flagged = scores >= model["threshold"]
    return {
        "test_size": len(test.texts),
        "test_spam": int(test.labels.sum()),
        "model": model["config"],
        "models": {name: with_intervals(result) for name, result in results.items()},
        "spam_recall_by_train_similarity": recall_by_similarity(train, test, flagged, language),
    }


def run(
    processed_dir: Path, reports_dir: Path, model_path: Path, language: Language = ENGLISH
) -> dict:
    model = load_model(model_path)
    train = Messages.from_frame(load_split(processed_dir / "train.csv"))
    test_frame = load_split(processed_dir / "test.csv")
    test = Messages.from_frame(test_frame)
    scores = spam_scores(model["pipeline"], test.texts)
    report = build_report(train, test, scores, model, language)

    wrong = (scores >= model["threshold"]) != (test.labels == 1)
    errors = test_frame.assign(score=scores.round(4))[wrong]
    write_csv(errors, reports_dir / "errors_test.csv")
    write_json(report, reports_dir / "test_results.json")
    figure = reports_dir / "figures" / "test_confusion.png"
    plot_confusion(report["models"]["final_model"], figure)
    return report


def main(arguments: Sequence[str] | None = None) -> None:
    language = language_from_command_line("Test the model of one language.", arguments)
    report = run(language.processed_dir, language.reports_dir, language.model_path, language)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
