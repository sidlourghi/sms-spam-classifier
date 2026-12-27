"""Compare the English model with ones that also learnt from newer messages.

Usage: python -m smsspam.retrain   (after smsspam.download)

The plan and the rule for adopting a new model are in docs/retraining.md. They were
written before the first of these models was trained. The old test set is not read.
second_look() was added after the result, to explain it. It takes no part in the choice.
"""

import json
from collections.abc import Iterator
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from smsspam import config
from smsspam.charts import plot_seen_and_unseen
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
SPAM_ORIGINS, HAM_ORIGINS = ("inbox", "gateway"), ("exais", "authors")
RANDOM_PARTS = 4  # as many as there are origins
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
    for left_out, model in _without_each("origin", train, val, extra_train, extra_val, clean):
        results |= by_source(model, left_out)
    return results


def _without_each(
    column: str,
    train: Messages,
    val: Messages,
    extra_train: pd.DataFrame,
    extra_val: pd.DataFrame,
    clean: TextCleaner,
) -> Iterator[tuple[pd.DataFrame, dict]]:
    """Leave out each value of the column in turn: its messages, and a model without them."""
    for value in sorted(set(extra_train[column])):
        others_train, others_val = (p[p[column] != value] for p in (extra_train, extra_val))
        left_out = pd.concat([p[p[column] == value] for p in (extra_train, extra_val)])
        yield left_out, fit(train, val, others_train, others_val, clean)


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


def with_random_parts(data: pd.DataFrame) -> pd.DataFrame:
    """Add a column of random parts, each with its share of every source."""
    folds = StratifiedKFold(RANDOM_PARTS, shuffle=True, random_state=config.SEED)
    parts = np.empty(len(data), dtype=int)
    for number, (_, inside) in enumerate(folds.split(data, data["source"])):
        parts[inside] = number
    return data.assign(random_part=parts)


def ordinary_split(
    train: Messages, val: Messages, extra_train: pd.DataFrame, extra_val: pd.DataFrame
) -> dict[str, dict]:
    """Like held_out, but leaving out random messages: their sources were seen in training."""
    parts_train, parts_val = with_random_parts(extra_train), with_random_parts(extra_val)
    clean = CLEANERS["newer"]
    rounds = _without_each("random_part", train, val, parts_train, parts_val, clean)
    scored = [
        left_out.assign(flag=flagged(model, left_out["text"].tolist()))
        for left_out, model in rounds
    ]
    return {
        str(source): share_flagged(part["flag"].to_numpy())
        for source, part in pd.concat(scored).groupby("source")
    }


def _auc(model: dict, spam: pd.DataFrame, ham: pd.DataFrame) -> float:
    texts = [rejoin(text) for text in [*spam["text"], *ham["text"]]]
    labels = [1] * len(spam) + [0] * len(ham)
    return float(roc_auc_score(labels, spam_scores(model["pipeline"], texts)))


def unseen_pairs(
    train: Messages,
    val: Messages,
    extra_train: pd.DataFrame,
    extra_val: pd.DataFrame,
    current: dict,
) -> list[dict]:
    """ROC AUC between a spam and a ham origin, both unseen. It does not depend on a threshold."""
    everything = pd.concat([extra_train, extra_val])
    pairs = []
    for spam_origin, ham_origin in product(SPAM_ORIGINS, HAM_ORIGINS):
        both = [spam_origin, ham_origin]
        others_train, others_val = (
            part[~part["origin"].isin(both)] for part in (extra_train, extra_val)
        )
        model = fit(train, val, others_train, others_val, CLEANERS["newer"])
        spam = everything[(everything["origin"] == spam_origin) & (everything["label"] == "spam")]
        for source, ham in everything[everything["origin"] == ham_origin].groupby("source"):
            aucs = {"current": _auc(current, spam, ham), "newer": _auc(model, spam, ham)}
            pairs.append({"spam": spam_origin, "ham": str(source), **aucs})
    return pairs


def second_look(
    train: Messages,
    val: Messages,
    extra_train: pd.DataFrame,
    extra_val: pd.DataFrame,
    current: dict,
) -> dict:
    return {
        "ordinary_split": ordinary_split(train, val, extra_train, extra_val),
        "auc_of_unseen_pairs": unseen_pairs(train, val, extra_train, extra_val, current),
    }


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
        "second_look": second_look(old["train"], old["val"], extra_train, extra_val, current),
    }
    return report, models


def main() -> None:
    old = {
        name: Messages.from_frame(load_split(config.PROCESSED_DIR / f"{name}.csv"))
        for name in ("train", "val")
    }
    report, _ = compare(old, load_newer(), load_model(config.MODEL_PATH))
    write_json(report, config.REPORTS_DIR / "retraining_results.json")
    plot_seen_and_unseen(report, config.REPORTS_DIR / "figures" / "seen_and_unseen.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
