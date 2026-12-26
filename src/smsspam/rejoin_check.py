"""Measure what rejoining split words changes, on training and validation messages.

Usage: python -m smsspam.rejoin_check   (after training the English model)

The test messages are only counted, never scored: if none is altered, the published
test results also hold with the rule in place.
"""

import json
from collections.abc import Callable

from smsspam import config
from smsspam.load import load_split, write_json
from smsspam.model import load_model
from smsspam.pipelines import spam_scores
from smsspam.rejoin import rejoin
from smsspam.robustness import PERTURBATIONS, TRIGGER_WORDS, perturb


def _halves(word: str) -> str:
    middle = len(word) // 2
    return f"{word[:middle]}.{word[middle:]}"


def _uneven(word: str) -> str:
    """Two kinds of gap in turn: "f.r e.e"."""
    return "".join(c + (" " if i % 2 else ".") for i, c in enumerate(word))[:-1]


# Disguises that the rule was not written for.
HARDER: dict[str, Callable[[str], str]] = {"split_in_half": _halves, "uneven_gaps": _uneven}


def altered(model: dict, texts: list[str]) -> dict:
    """How many messages the rule touches, and how many results that changes."""
    pairs = [(text, rejoin(text)) for text in texts if rejoin(text) != text]
    changed = 0
    if pairs:
        before, after = (
            spam_scores(model["pipeline"], list(side)) >= model["threshold"]
            for side in zip(*pairs, strict=True)
        )
        changed = int((before != after).sum())
    return {"messages": len(texts), "altered": len(pairs), "results_changed": changed}


def disguised(model: dict, spam: list[str]) -> dict:
    """Spam caught with and without the rule, for each disguise."""

    def caught(texts: list[str]) -> int:
        return int((spam_scores(model["pipeline"], texts) >= model["threshold"]).sum())

    def compare(texts: list[str]) -> dict:
        return {"before": caught(texts), "after": caught([rejoin(text) for text in texts])}

    return {
        "spam_messages": len(spam),
        "not_disguised": compare(spam),
        **{
            name: {
                scope: compare([perturb(text, change, words) for text in spam])
                for scope, words in (("trigger_words", TRIGGER_WORDS), ("all_words", None))
            }
            for name, change in {**PERTURBATIONS, **HARDER}.items()
        },
    }


def main() -> None:
    model = load_model(config.MODEL_PATH)
    train, val, test = (
        load_split(config.PROCESSED_DIR / f"{name}.csv") for name in ("train", "val", "test")
    )
    test_altered = sum(rejoin(text) != text for text in test["text"])
    report = {
        "training": altered(model, train["text"].tolist()),
        "validation": altered(model, val["text"].tolist()),
        "test": {"messages": len(test), "altered": test_altered},
        "validation_spam_caught": disguised(
            model, val.loc[val["label"] == "spam", "text"].tolist()
        ),
    }
    write_json(report, config.REPORTS_DIR / "rejoin_results.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
