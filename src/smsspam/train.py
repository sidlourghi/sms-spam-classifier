"""Cross-validate on train, then choose model and threshold on validation.

Usage: python -m smsspam.train
The test split is never read here.
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate

from smsspam.baselines import KeywordRule
from smsspam.config import (
    FINAL_MODEL,
    FINAL_MODEL_REASON,
    MIN_PRECISION,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
)
from smsspam.features import SIMPLE_FEATURES
from smsspam.load import load_split
from smsspam.metrics import choose_threshold, evaluate, recall_at_min_precision
from smsspam.pipelines import (
    MODELS,
    REPRESENTATIONS,
    build_pipeline,
    param_grid,
    spam_scores,
)
from smsspam.selection import pick_cv_config, pick_final

ALL_FEATURES = tuple(SIMPLE_FEATURES)
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def load_data(directory: Path, name: str) -> tuple[list[str], pd.Series]:
    frame = load_split(directory / f"{name}.csv")
    return frame["text"].tolist(), (frame["label"] == "spam").astype(int)


def _recall_scorer(pipeline, texts, labels) -> float:
    return recall_at_min_precision(labels, spam_scores(pipeline, texts))


SCORING = {"ap": "average_precision", "recall_at_p98": _recall_scorer}


def search(texts, labels, model, representation, features, n_jobs) -> dict:
    """Tune one setup with 5-fold CV and report mean and standard deviation."""
    grid = GridSearchCV(
        build_pipeline(representation, features, model),
        param_grid(representation, model),
        scoring=SCORING, refit="ap", cv=FOLDS, n_jobs=n_jobs,
    ).fit(texts, labels)
    row = {"model": model, "representation": representation, "features": bool(features)}
    for metric in SCORING:
        for statistic in ("mean", "std"):
            values = grid.cv_results_[f"{statistic}_test_{metric}"]
            row[f"{metric}_{statistic}"] = float(values[grid.best_index_])
    row["params"] = grid.best_params_
    row["pipeline"] = grid.best_estimator_
    return row


def baseline_results(texts, labels, val_texts, val_labels) -> dict:
    majority = DummyClassifier(strategy="most_frequent").fit(texts, labels)
    rule = KeywordRule()
    return {
        "majority_class": evaluate(val_labels, majority.predict_proba(val_texts)[:, 1], None),
        "keyword_rule": evaluate(val_labels, rule.decision_function(val_texts), rule.threshold),
    }


def ablation(texts, labels, winner: dict, n_jobs) -> dict:
    """CV PR-AUC of the winner's setup with no feature, each alone, and all."""
    sets = {"none": (), **{name: (name,) for name in ALL_FEATURES}, "all": ALL_FEATURES}
    results = {}
    for name, features in sets.items():
        pipeline = build_pipeline(winner["representation"], features, winner["model"])
        pipeline.set_params(**winner["params"])
        scores = cross_validate(
            pipeline, texts, labels, cv=FOLDS, scoring="average_precision", n_jobs=n_jobs
        )["test_score"]
        results[name] = {"ap_mean": float(scores.mean()), "ap_std": float(scores.std())}
    return results


def out_of_fold_check(texts, labels, winner: dict, threshold, n_jobs) -> dict:
    """See how the validation threshold behaves on out-of-fold training scores."""
    method = "predict_proba" if hasattr(winner["pipeline"], "predict_proba") else "decision_function"
    scores = cross_val_predict(
        winner["pipeline"], texts, labels, cv=FOLDS, method=method, n_jobs=n_jobs
    )
    if scores.ndim == 2:
        scores = scores[:, 1]
    own = choose_threshold(labels, scores)
    return {
        "at_validation_threshold": evaluate(labels, scores, threshold),
        "at_own_threshold": evaluate(labels, scores, own),
    }


def plot_curves(finalists: list[dict], val_labels, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for row, colour in zip(finalists, ("#257de0", "#f47230", "#00b894")):
        precision, recall, _ = precision_recall_curve(val_labels, row["scores"])
        label = f"{row['model'].replace('_', ' ')} (PR-AUC {row['pr_auc']:.3f})"
        axis.plot(recall, precision, color=colour, linewidth=2, label=label)
    axis.axhline(MIN_PRECISION, color="#666666", linewidth=1, linestyle="--")
    axis.text(0.02, MIN_PRECISION - 0.012, f"precision {MIN_PRECISION}", color="#666666")
    axis.set(xlabel="spam recall", ylabel="spam precision", xlim=(0, 1.01), ylim=(0.7, 1.01),
             title="Validation precision-recall")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower left")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _public(row: dict) -> dict:
    return {key: value for key, value in row.items() if key not in ("pipeline", "scores")}


def run(
    processed_dir: Path,
    reports_dir: Path,
    models_dir: Path,
    representations: tuple[str, ...] = REPRESENTATIONS,
    feature_sets: tuple[tuple[str, ...], ...] = ((), ALL_FEATURES),
    n_jobs: int = -1,
) -> dict:
    texts, labels = load_data(processed_dir, "train")
    val_texts, val_labels = load_data(processed_dir, "val")

    cv_rows = [
        search(texts, labels, model, representation, features, n_jobs)
        for model in MODELS
        for representation in representations
        for features in feature_sets
    ]
    finalists = []
    for model in MODELS:
        chosen = pick_cv_config([row for row in cv_rows if row["model"] == model])
        scores = spam_scores(chosen["pipeline"], val_texts)
        threshold = choose_threshold(val_labels, scores)
        finalists.append({**chosen, **evaluate(val_labels, scores, threshold), "scores": scores})

    for row in finalists:
        row["out_of_fold"] = out_of_fold_check(texts, labels, row, row["threshold"], n_jobs)
    # Out-of-fold results are reported only; they take no part in the choice.
    rule_choice = pick_final(finalists)
    winner = next(row for row in finalists if row["model"] == FINAL_MODEL)
    report = {
        "baselines": baseline_results(texts, labels, val_texts, val_labels),
        "finalists": [_public(row) for row in finalists],
        "rule_choice": _public(rule_choice),
        "chosen": _public(winner),
        "override_reason": FINAL_MODEL_REASON,
        "feature_ablation": ablation(texts, labels, winner, n_jobs),
    }

    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([_public(row) for row in cv_rows])
    table["params"] = table["params"].map(str)
    table.to_csv(reports_dir / "cv_results.csv", index=False, float_format="%.6f")
    (reports_dir / "validation_results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    plot_curves(finalists, val_labels, reports_dir / "figures" / "validation_pr_curves.png")
    # The model is not refitted on train + validation: the threshold belongs to this fit.
    saved = {
        "pipeline": winner["pipeline"],
        "threshold": winner["threshold"],
        "config": {k: winner[k] for k in ("model", "representation", "features", "params")},
    }
    joblib.dump(saved, models_dir / "final.joblib")
    return report


def main() -> None:
    report = run(PROCESSED_DIR, REPORTS_DIR, MODELS_DIR)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
