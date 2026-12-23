"""Influential words, evasion robustness and errors. Reports only; changes no model.

Usage: python -m smsspam.analyse   (after smsspam.evaluate)
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from smsspam import config
from smsspam.charts import plot_evasion, plot_top_words
from smsspam.explain import word_contributions
from smsspam.load import Messages, load_split, write_csv, write_json
from smsspam.model import load_model
from smsspam.pipelines import out_of_fold_scores, spam_scores
from smsspam.robustness import PERTURBATIONS, TRIGGER_WORDS, perturb

TOP = 15
MIN_MESSAGES = 5


def top_words(pipeline: Pipeline, texts: list[str]) -> dict:
    """Mean contribution of each word over the training messages that contain it."""
    values = defaultdict(list)
    for text in texts:
        for word, value in word_contributions(pipeline, text):
            values[word].append(value)
    means = sorted(
        (float(np.mean(v)), word, len(v)) for word, v in values.items() if len(v) >= MIN_MESSAGES
    )
    rows = [{"word": w, "mean_contribution": m, "messages": n} for m, w, n in means]
    return {"spam": rows[::-1][:TOP], "ham": rows[:TOP]}


def top_ngrams(pipeline: Pipeline) -> dict:
    names = pipeline.named_steps["features"].transformer_list[0][1].get_feature_names_out()
    weights = pipeline.named_steps["model"].coef_[0]
    order = np.argsort(weights)

    def pairs(indices: np.ndarray) -> list[list]:
        return [[str(names[i]), float(weights[i])] for i in indices]

    return {"spam": pairs(order[::-1][:TOP]), "ham": pairs(order[:TOP])}


def evasion(model: dict, spam: list[str]) -> dict:
    """Spam recall on test messages before and after disguising words."""

    def caught(texts: list[str]) -> int:
        return int((spam_scores(model["pipeline"], texts) >= model["threshold"]).sum())

    results: dict = {"spam_messages": len(spam), "original": caught(spam)}
    for scope, words in (("trigger_words", TRIGGER_WORDS), ("all_words", None)):
        results[scope] = {
            name: caught([perturb(text, change, words) for text in spam])
            for name, change in PERTURBATIONS.items()
        }
    return results


def out_of_fold_errors(model: dict, train: pd.DataFrame) -> pd.DataFrame:
    data = Messages.from_frame(train)
    scores = out_of_fold_scores(model["pipeline"], data)
    wrong = (scores >= model["threshold"]) != (data.labels == 1)
    return train.assign(score=scores.round(4))[wrong]


def error_counts(reports_dir: Path) -> dict:
    """Join errors with the causes assigned by hand in error_causes.csv."""
    path = reports_dir / "error_causes.csv"
    causes = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["set", "id", "cause"])
    counts = {}
    for name in ("test", "train_oof"):
        errors = pd.read_csv(reports_dir / f"errors_{name}.csv", keep_default_na=False)
        joined = errors.merge(causes[causes["set"] == name], on="id", how="left")
        grouped = joined.fillna({"cause": "not reviewed"}).groupby(["label", "cause"]).size()
        counts[name] = [
            {"label": label, "cause": cause, "count": int(n)}
            for (label, cause), n in grouped.items()
        ]
    return counts


def run(processed_dir: Path, reports_dir: Path, model_path: Path) -> dict:
    model = load_model(model_path)
    train = load_split(processed_dir / "train.csv")
    test = load_split(processed_dir / "test.csv")
    write_csv(out_of_fold_errors(model, train), reports_dir / "errors_train_oof.csv")
    report = {
        "top_words": top_words(model["pipeline"], train["text"].tolist()),
        "top_ngrams": top_ngrams(model["pipeline"]),
        "evasion": evasion(model, test.loc[test["label"] == "spam", "text"].tolist()),
        "error_counts": error_counts(reports_dir),
    }
    write_json(report, reports_dir / "analysis_results.json")
    plot_evasion(report["evasion"], reports_dir / "figures" / "evasion.png")
    plot_top_words(report["top_words"], reports_dir / "figures" / "top_words.png")
    return report


def main() -> None:
    run(config.PROCESSED_DIR, config.REPORTS_DIR, config.MODEL_PATH)
    print(f"Wrote {config.REPORTS_DIR / 'analysis_results.json'}")


if __name__ == "__main__":
    main()
