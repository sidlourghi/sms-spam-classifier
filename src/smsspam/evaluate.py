"""Score the frozen model on the test split. Nothing is chosen or tuned here.

Usage: python -m smsspam.evaluate
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from smsspam import config
from smsspam.baselines import KeywordRule
from smsspam.clean import dedup_key
from smsspam.dedup import vectorise
from smsspam.load import load_split
from smsspam.metrics import evaluate
from smsspam.pipelines import spam_scores
from smsspam.predict import load_model

NEIGHBOUR_LEVEL = 0.6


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


def has_train_neighbour(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    keys = [dedup_key(text) for text in [*train["text"], *test["text"]]]
    vectors = vectorise(keys)
    similarity = vectors[len(train):] @ vectors[: len(train)].T
    return similarity.max(axis=1).toarray().ravel() >= NEIGHBOUR_LEVEL


def plot_confusion(result: dict, path: Path) -> None:
    counts = np.array([[result["tn"], result["fp"]], [result["fn"], result["tp"]]])
    shares = counts / counts.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(4.5, 4))
    axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for (row, column), count in np.ndenumerate(counts):
        axis.text(column, row, f"{count:,}\n{shares[row, column]:.1%}", ha="center", va="center",
                  color="white" if shares[row, column] > 0.5 else "#191919")
    axis.set_xticks([0, 1], ["ham", "spam"])
    axis.set_yticks([0, 1], ["ham", "spam"])
    axis.set(xlabel="predicted", ylabel="actual", title="Test confusion matrix")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run(processed_dir: Path, reports_dir: Path, model_path: Path) -> dict:
    model = load_model(model_path)
    train = load_split(processed_dir / "train.csv")
    test = load_split(processed_dir / "test.csv")
    texts, labels = test["text"].tolist(), (test["label"] == "spam").astype(int).to_numpy()

    scores = spam_scores(model["pipeline"], texts)
    majority = DummyClassifier(strategy="most_frequent").fit(train["text"], train["label"] == "spam")
    rule = KeywordRule()
    results = {
        "majority_class": evaluate(labels, majority.predict_proba(texts)[:, 1], None),
        "keyword_rule": evaluate(labels, rule.decision_function(texts), rule.threshold),
        "final_model": evaluate(labels, scores, model["threshold"]),
    }
    flagged = scores >= model["threshold"]
    similar = has_train_neighbour(train, test)
    subgroups = {
        name: {"spam": int((mask & (labels == 1)).sum()),
               "caught": int((mask & (labels == 1) & flagged).sum())}
        for name, mask in (("with_similar_train_message", similar),
                           ("without_similar_train_message", ~similar))
    }
    report = {
        "test_size": len(test),
        "test_spam": int(labels.sum()),
        "model": model["config"],
        "models": {name: with_intervals(result) for name, result in results.items()},
        "spam_recall_by_train_similarity": {"level": NEIGHBOUR_LEVEL, **subgroups},
    }

    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)
    (reports_dir / "test_results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    errors = test.assign(score=scores.round(4))[flagged != (labels == 1)]
    errors.to_csv(reports_dir / "errors_test.csv", index=False, encoding="utf-8")
    plot_confusion(results["final_model"], reports_dir / "figures" / "test_confusion.png")
    return report


def main() -> None:
    report = run(config.PROCESSED_DIR, config.REPORTS_DIR, config.MODEL_PATH)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
