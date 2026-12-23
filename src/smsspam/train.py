"""Cross-validate on train, then choose model and threshold on validation.

Usage: python -m smsspam.train [--language en|ar|fr|darija]
The test split is never read here.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from smsspam.charts import plot_pr_curves
from smsspam.config import MIN_PRECISION
from smsspam.features import SIMPLE_FEATURES, model_texts
from smsspam.languages import ENGLISH, Language, TextCleaner, language_from_command_line
from smsspam.load import Messages, load_split, write_csv, write_json
from smsspam.metrics import choose_threshold, evaluate, recall_at_min_precision
from smsspam.pipelines import (
    FOLDS,
    MODELS,
    build_pipeline,
    out_of_fold_scores,
    param_grid,
    spam_scores,
)
from smsspam.selection import pick_cv_config, pick_final

ALL_FEATURES = tuple(SIMPLE_FEATURES)


def load_data(directory: Path, name: str) -> Messages:
    return Messages.from_frame(load_split(directory / f"{name}.csv"))


def _recall_scorer(pipeline: Pipeline, texts: list[str], labels: list[int]) -> float:
    return recall_at_min_precision(labels, spam_scores(pipeline, texts))


SCORING = {"ap": "average_precision", "recall_at_p98": _recall_scorer}


def search(
    train: Messages,
    model: str,
    representation: str,
    features: tuple[str, ...],
    clean: TextCleaner,
    n_jobs: int,
) -> dict:
    """Tune one setup with 5-fold CV and report mean and standard deviation."""
    grid = GridSearchCV(
        build_pipeline(representation, features, model, clean),
        param_grid(representation, model),
        scoring=SCORING,
        refit="ap",
        cv=FOLDS,
        n_jobs=n_jobs,
    ).fit(train.texts, train.labels)
    row = {"model": model, "representation": representation, "features": bool(features)}
    for metric in SCORING:
        for statistic in ("mean", "std"):
            values = grid.cv_results_[f"{statistic}_test_{metric}"]
            row[f"{metric}_{statistic}"] = float(values[grid.best_index_])
    return {**row, "params": grid.best_params_, "pipeline": grid.best_estimator_}


def validate(row: dict, train: Messages, val: Messages, n_jobs: int) -> dict:
    """Choose a threshold on validation, then see how it behaves out of fold on train."""
    scores = spam_scores(row["pipeline"], val.texts)
    threshold = choose_threshold(val.labels, scores)
    held_out = out_of_fold_scores(row["pipeline"], train, n_jobs)
    own_threshold = choose_threshold(train.labels, held_out)
    return {
        **row,
        **evaluate(val.labels, scores, threshold),
        "scores": scores,
        # Reported only; it takes no part in the choice.
        "out_of_fold": {
            "at_validation_threshold": evaluate(train.labels, held_out, threshold),
            "at_own_threshold": evaluate(train.labels, held_out, own_threshold),
        },
    }


def baseline_results(train: Messages, data: Messages, language: Language = ENGLISH) -> dict:
    majority = DummyClassifier(strategy="most_frequent").fit(train.texts, train.labels)
    rule = language.rule()
    return {
        "majority_class": evaluate(data.labels, spam_scores(majority, data.texts), None),
        language.rule_name: evaluate(
            data.labels, rule.decision_function(data.texts), rule.threshold
        ),
    }


def _cv_average_precision(pipeline: Pipeline, train: Messages, n_jobs: int) -> dict:
    scores = cross_validate(
        pipeline, train.texts, train.labels, cv=FOLDS, scoring="average_precision", n_jobs=n_jobs
    )["test_score"]
    return {"ap_mean": float(scores.mean()), "ap_std": float(scores.std())}


def ablation(train: Messages, winner: dict, n_jobs: int) -> dict:
    """CV PR-AUC of the winner's setup with no feature, each alone, and all."""
    sets = {"none": (), **{name: (name,) for name in ALL_FEATURES}, "all": ALL_FEATURES}
    results = {}
    for name, features in sets.items():
        pipeline = build_pipeline(winner["representation"], features, winner["model"])
        pipeline.set_params(**winner["params"])
        results[name] = _cv_average_precision(pipeline, train, n_jobs)
    return results


def cleaning_comparison(train: Messages, winner: dict, clean: TextCleaner, n_jobs: int) -> dict:
    """CV results of the winner's setup with words only and with the text left as it was."""
    results = {}
    for name, cleaner in (("words_only", clean), ("raw_text", model_texts)):
        pipeline = build_pipeline(winner["representation"], (), winner["model"], cleaner)
        pipeline.set_params(**winner["params"])
        scores = out_of_fold_scores(pipeline, train, n_jobs)
        results[name] = evaluate(train.labels, scores, choose_threshold(train.labels, scores))
    return results


def _public(row: dict) -> dict:
    return {key: value for key, value in row.items() if key not in ("pipeline", "scores")}


def save_cv_table(rows: list[dict], path: Path) -> None:
    table = pd.DataFrame([_public(row) for row in rows])
    table["params"] = table["params"].map(str)
    write_csv(table, path, float_format="%.6f")


def save_model(winner: dict, path: Path) -> None:
    """Save the train-only fit: the threshold belongs to it, so there is no refit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = ("model", "representation", "features", "params")
    saved = {
        "pipeline": winner["pipeline"],
        "threshold": winner["threshold"],
        "config": {key: winner[key] for key in settings},
    }
    joblib.dump(saved, path)


def choose(finalists: list[dict], language: Language) -> dict:
    if language.final_model is None:
        return pick_final(finalists, message_slack=0)
    return next(row for row in finalists if row["model"] == language.final_model)


def check_usable(winner: dict) -> None:
    if winner["threshold"] is None:
        raise ValueError(
            f"No threshold reaches precision {MIN_PRECISION} on validation: "
            "add more labelled messages"
        )


def run(
    processed_dir: Path,
    reports_dir: Path,
    model_path: Path,
    language: Language = ENGLISH,
    n_jobs: int = -1,
) -> dict:
    train, val = load_data(processed_dir, "train"), load_data(processed_dir, "val")
    rows = [
        search(train, model, representation, features, language.clean, n_jobs)
        for model in MODELS
        for representation in language.representations
        for features in language.feature_sets
    ]
    chosen = [pick_cv_config([row for row in rows if row["model"] == model]) for model in MODELS]
    finalists = [validate(row, train, val, n_jobs) for row in chosen]
    winner = choose(finalists, language)
    check_usable(winner)
    report = {
        "baselines": baseline_results(train, val, language),
        "finalists": [_public(row) for row in finalists],
        "rule_choice": _public(pick_final(finalists) if language.final_model else winner),
        "chosen": _public(winner),
        "override_reason": language.final_model_reason,
    }
    if language.final_model is None:
        report["cleaning_comparison"] = cleaning_comparison(train, winner, language.clean, n_jobs)
    else:
        report["feature_ablation"] = ablation(train, winner, n_jobs)
    save_cv_table(rows, reports_dir / "cv_results.csv")
    write_json(report, reports_dir / "validation_results.json")
    plot_pr_curves(finalists, val.labels, reports_dir / "figures" / "validation_pr_curves.png")
    save_model(winner, model_path)
    return report


def main(arguments: Sequence[str] | None = None) -> None:
    language = language_from_command_line("Train the model of one language.", arguments)
    report = run(language.processed_dir, language.reports_dir, language.model_path, language)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
