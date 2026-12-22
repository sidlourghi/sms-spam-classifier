"""Influential words, evasion robustness and errors. Reports only; changes no model.

Usage: python -m smsspam.analyse   (after smsspam.evaluate)
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from smsspam import config
from smsspam.explain import word_contributions
from smsspam.load import load_split
from smsspam.pipelines import spam_scores
from smsspam.predict import load_model
from smsspam.robustness import PERTURBATIONS, TRIGGER_WORDS, perturb

TOP = 15
MIN_MESSAGES = 5


def top_words(pipeline, texts: list[str]) -> dict:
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


def top_ngrams(pipeline) -> dict:
    names = pipeline.named_steps["features"].transformer_list[0][1].get_feature_names_out()
    weights = pipeline.named_steps["model"].coef_[0]
    order = np.argsort(weights)
    pairs = lambda indices: [[str(names[i]), float(weights[i])] for i in indices]
    return {"spam": pairs(order[::-1][:TOP]), "ham": pairs(order[:TOP])}


def evasion(model: dict, spam: list[str]) -> dict:
    """Spam recall on test messages before and after disguising words."""
    def caught(texts: list[str]) -> int:
        return int((spam_scores(model["pipeline"], texts) >= model["threshold"]).sum())

    results = {"spam_messages": len(spam), "original": caught(spam)}
    for scope, words in (("trigger_words", TRIGGER_WORDS), ("all_words", None)):
        results[scope] = {
            name: caught([perturb(text, change, words) for text in spam])
            for name, change in PERTURBATIONS.items()
        }
    return results


def out_of_fold_errors(model: dict, train: pd.DataFrame) -> pd.DataFrame:
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    labels = (train["label"] == "spam").to_numpy()
    scores = cross_val_predict(
        clone(model["pipeline"]), train["text"].tolist(), labels.astype(int),
        cv=folds, method="decision_function",
    )
    wrong = (scores >= model["threshold"]) != labels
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


def plot_evasion(results: dict, path: Path) -> None:
    names = list(PERTURBATIONS)
    total = results["spam_messages"]
    figure, axis = plt.subplots(figsize=(8, 4))
    positions = np.arange(len(names))
    series = (("trigger_words", "trigger words only", "#257de0"),
              ("all_words", "every word", "#f47230"))
    for offset, (scope, label, colour) in zip((-0.2, 0.2), series):
        values = [100 * results[scope][name] / total for name in names]
        bars = axis.bar(positions + offset, values, width=0.38, color=colour, label=label)
        axis.bar_label(bars, fmt="{:.0f}%", padding=2)
    original = 100 * results["original"] / total
    axis.axhline(original, color="#666666", linestyle="--", linewidth=1,
                 label=f"unaltered ({original:.0f}%)")
    axis.set_xticks(positions, [name.replace("_", " ") for name in names])
    axis.set(ylabel="test spam caught (%)", ylim=(0, 115), title="Effect of disguising words")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncols=3, loc="upper center")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run(processed_dir: Path, reports_dir: Path, model_path: Path) -> dict:
    model = load_model(model_path)
    train = load_split(processed_dir / "train.csv")
    test = load_split(processed_dir / "test.csv")
    out_of_fold_errors(model, train).to_csv(
        reports_dir / "errors_train_oof.csv", index=False, encoding="utf-8"
    )
    report = {
        "top_words": top_words(model["pipeline"], train["text"].tolist()),
        "top_ngrams": top_ngrams(model["pipeline"]),
        "evasion": evasion(model, test.loc[test["label"] == "spam", "text"].tolist()),
        "error_counts": error_counts(reports_dir),
    }
    (reports_dir / "analysis_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_evasion(report["evasion"], reports_dir / "figures" / "evasion.png")
    return report


def main() -> None:
    run(config.PROCESSED_DIR, config.REPORTS_DIR, config.MODEL_PATH)
    print(f"Wrote {config.REPORTS_DIR / 'analysis_results.json'}")


if __name__ == "__main__":
    main()
