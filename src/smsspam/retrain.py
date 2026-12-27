"""Compare the English model with ones that also learnt from newer messages.

Usage: python -m smsspam.retrain   (after smsspam.download)

The plan and the rule for adopting a new model are in docs/retraining.md. They were
written before the first of these models was trained. The old test set is not read.
"""

import json

import numpy as np
import pandas as pd

from smsspam import config
from smsspam.check_file import share_flagged
from smsspam.features import digits_as_zero, model_texts
from smsspam.languages import TextCleaner
from smsspam.load import Messages, load_split, write_json
from smsspam.metrics import choose_threshold, evaluate
from smsspam.model import load_model
from smsspam.newer import load_newer, split_newer, training_messages
from smsspam.pipelines import build_pipeline, spam_scores
from smsspam.rejoin import rejoin

CLEANERS: dict[str, TextCleaner] = {"newer": model_texts, "newer_digits": digits_as_zero}
SPAM_SOURCES = ("inbox_spam", "gateway")
SERVICE_SOURCES = ("exais_services", "authors_services")
MAX_PERSONAL_FALSE_ALARMS = 0.05
MIN_OLD_SPAM_CAUGHT = 60
CLEARLY_BETTER = 0.02

Shares = dict[str, float]


def _join(old: Messages, extra: pd.DataFrame) -> Messages:
    added = Messages.from_frame(extra)
    return Messages(old.texts + added.texts, np.concatenate([old.labels, added.labels]))


def fit(
    train: Messages,
    val: Messages,
    extra_train: pd.DataFrame,
    extra_val: pd.DataFrame,
    clean: TextCleaner,
) -> dict:
    """The recipe of the current model on more data, with a threshold chosen the same way."""
    train, val = _join(train, extra_train), _join(val, extra_val)
    pipeline = build_pipeline("char", (), config.FINAL_MODEL, clean)
    pipeline.fit(train.texts, train.labels)
    threshold = choose_threshold(val.labels, spam_scores(pipeline, val.texts))
    if threshold is None:
        raise ValueError(f"No threshold reaches precision {config.MIN_PRECISION}")
    return {"pipeline": pipeline, "threshold": threshold}


def flagged(model: dict, texts: list[str]) -> np.ndarray:
    """Which messages the app would mark as spam, before any "unsure"."""
    return spam_scores(model["pipeline"], [rejoin(t) for t in texts]) >= model["threshold"]


def by_source(model: dict, data: pd.DataFrame) -> dict[str, dict]:
    return {
        str(source): share_flagged(flagged(model, part["text"].tolist()))
        for source, part in data.groupby("source")
    }


def held_out(
    train: Messages,
    val: Messages,
    extra_train: pd.DataFrame,
    extra_val: pd.DataFrame,
    clean: TextCleaner,
) -> dict[str, dict]:
    """Score every origin with a model trained and tuned without it."""
    results: dict[str, dict] = {}
    for name in sorted(set(extra_train["origin"])):
        others = [part[part["origin"] != name] for part in (extra_train, extra_val)]
        model = fit(train, val, *others, clean)
        left_out = pd.concat([p[p["origin"] == name] for p in (extra_train, extra_val)])
        results |= by_source(model, left_out)
    return results


def adoption_checks(new: Shares, current: Shares, old_validation: dict) -> dict[str, bool]:
    """The rule of docs/retraining.md, on the share of each source marked as spam."""
    not_worse = all(new[s] <= current[s] for s in SERVICE_SOURCES)
    fewer = sum(new[s] for s in SERVICE_SOURCES) < sum(current[s] for s in SERVICE_SOURCES)
    return {
        "more_spam_caught_on_both": all(new[s] > current[s] for s in SPAM_SOURCES),
        "fewer_service_false_alarms": not_worse and fewer,
        "personal_messages_safe": new["exais_people"] <= MAX_PERSONAL_FALSE_ALARMS,
        "old_validation_kept": old_validation["precision"] >= config.MIN_PRECISION
        and old_validation["tp"] >= MIN_OLD_SPAM_CAUGHT,
    }


def separation(shares: Shares) -> float:
    """Mean recall on the spam sources minus mean false alarm rate on the service ones."""
    recall = np.mean([shares[s] for s in SPAM_SOURCES])
    return float(recall - np.mean([shares[s] for s in SERVICE_SOURCES]))


def choose_variant(shares: dict[str, Shares], checks: dict[str, dict[str, bool]]) -> str | None:
    """The simplest variant that passes, unless the other is clearly better."""
    passed = [name for name in CLEANERS if all(checks[name].values())]
    if len(passed) < 2:
        return passed[0] if passed else None
    gain = separation(shares["newer_digits"]) - separation(shares["newer"])
    return "newer_digits" if gain > CLEARLY_BETTER else "newer"


def _shares(results: dict[str, dict]) -> Shares:
    return {source: values["share"] for source, values in results.items()}


def compare(old: dict[str, Messages], newer: pd.DataFrame, current: dict) -> tuple[dict, dict]:
    """Return the report, and the final model of each variant."""
    messages = training_messages(newer)
    extra_train, extra_val = split_newer(messages)
    adverts = newer[(newer["group"] == "english") & (newer["label"] == "ads")]
    held_out_results = {"current": by_source(current, messages)}
    models, final, checks = {}, {}, {}
    for name, clean in CLEANERS.items():
        held_out_results[name] = held_out(old["train"], old["val"], extra_train, extra_val, clean)
        models[name] = fit(old["train"], old["val"], extra_train, extra_val, clean)
        final[name] = {
            "old_validation": evaluate(
                old["val"].labels,
                spam_scores(models[name]["pipeline"], old["val"].texts),
                models[name]["threshold"],
            ),
            **by_source(models[name], adverts),
        }
        new, now = _shares(held_out_results[name]), _shares(held_out_results["current"])
        checks[name] = adoption_checks(new, now, final[name]["old_validation"])
    shares = {name: _shares(results) for name, results in held_out_results.items()}
    report = {
        "messages": {
            "training": extra_train["source"].value_counts().to_dict(),
            "validation": extra_val["source"].value_counts().to_dict(),
        },
        "held_out_origins": held_out_results,
        "separation": {name: separation(values) for name, values in shares.items()},
        "final_models": final,
        "checks": checks,
        "adopted": choose_variant(shares, checks),
    }
    return report, models


def main() -> None:
    old = {
        name: Messages.from_frame(load_split(config.PROCESSED_DIR / f"{name}.csv"))
        for name in ("train", "val")
    }
    report, _ = compare(old, load_newer(), load_model(config.MODEL_PATH))
    write_json(report, config.REPORTS_DIR / "retraining_results.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
