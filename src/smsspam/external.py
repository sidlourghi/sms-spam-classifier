"""Score the finished English model on messages from other collections.

Usage: python -m smsspam.external   (after smsspam.download)

The plan in docs/new_data_test.md was written before any of these messages was scored.
Nothing here trains, tunes or chooses anything.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from smsspam import config
from smsspam.baselines import DigitOrLinkRule, KeywordRule
from smsspam.calibrate import CALIBRATION_FILE, calibration_check
from smsspam.check_file import share_flagged
from smsspam.dedup import best_similarity, deduplicate
from smsspam.external_sources import load_compilation, load_inbox
from smsspam.extras import load_extras
from smsspam.load import load_messages, write_json
from smsspam.model import load_model, spam_chance
from smsspam.pipelines import spam_scores
from smsspam.rejoin import rejoin
from smsspam.rejoin_check import disguised

# Common English words that are rare in Spanish, French, Italian, German, Dutch and Filipino.
ENGLISH_WORDS = frozenset(
    {"the", "your", "you", "this", "our", "please", "and", "have", "with", "are", "my"}
    | {"that", "from", "what", "when", "been", "not", "if", "it", "how", "there", "here"}
    | {"they", "about", "where", "who", "would", "could", "should", "just", "get", "any"}
)
# "at" and "may" are left out because they are English too, and "para" because it is Spanish.
FILIPINO_WORDS = frozenset(
    {"ang", "ng", "mga", "sa", "na", "po", "ay", "ka", "mo", "ko", "ako", "ito", "kung"}
    | {"hindi", "lang", "din", "rin", "nang", "inyong", "iyong", "ikaw", "kayo", "namin"}
    | {"natin", "siya", "sila", "wala", "mag", "ba", "pa"}
)
_WORD = re.compile(r"[a-z]+")
# Each disguise means scoring every message again, so a sample is enough.
DISGUISE_SAMPLE = 1000


def language_group(text: str) -> str:
    """ "english", "filipino" or "other", by the number of different common short words.

    "other" also holds English messages without any of these words.
    """
    words = set(_WORD.findall(text.lower()))
    filipino, english = len(words & FILIPINO_WORDS), len(words & ENGLISH_WORDS)
    if english == filipino == 0:
        return "other"
    return "english" if english >= filipino else "filipino"


def without_known_messages(data: pd.DataFrame, known: list[str]) -> pd.DataFrame:
    """Drop repeats, and anything close to a message this project already used."""
    numbered = data.assign(id=range(len(data)))
    kept, _ = deduplicate(numbered, config.NEAR_DUPLICATE_THRESHOLD)
    is_new = best_similarity(kept["text"], known) < config.NEAR_DUPLICATE_THRESHOLD
    return kept[is_new].drop(columns="id").reset_index(drop=True)


def prepare(raw_dir: Path, known: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    """Return the messages to score, and how many each source had before and after."""
    collections = [load(raw_dir) for load in (load_inbox, load_compilation)]
    data = pd.concat([without_known_messages(part, known) for part in collections])
    data["group"] = data["text"].map(language_group)
    before = pd.concat(collections)["source"].value_counts()
    counts = pd.crosstab(data["source"], data["group"])
    steps = []
    for source, groups in counts.iterrows():
        sizes = {"messages": int(before[source]), "distinct": int(groups.sum())}
        steps.append({"source": source, **sizes, **{name: int(n) for name, n in groups.items()}})
    return data.reset_index(drop=True), steps


def _flags(model: dict, texts: list[str]) -> dict[str, np.ndarray]:
    """Which messages each method marks as spam."""
    pipeline, threshold = model["pipeline"], model["threshold"]
    return {
        "model": spam_scores(pipeline, texts) >= threshold,
        "model_with_rejoin": spam_scores(pipeline, [rejoin(text) for text in texts]) >= threshold,
        "keyword_rule": KeywordRule().decision_function(texts) >= KeywordRule.threshold,
        "digit_or_link_rule": DigitOrLinkRule().decision_function(texts)
        >= DigitOrLinkRule.threshold,
    }


def _rows(model: dict, data: pd.DataFrame) -> list[dict]:
    rows = []
    for names, part in data.groupby(["source", "group", "label"]):
        described = dict(zip(("source", "group", "label"), names, strict=True))
        for method, flags in _flags(model, part["text"].tolist()).items():
            rows.append({**described, "method": method, **share_flagged(flags)})
    return rows


def _chances(model: dict, data: pd.DataFrame) -> dict:
    labels = (data["label"] == "spam").astype(int).to_numpy()
    scores = spam_scores(model["pipeline"], [rejoin(text) for text in data["text"]])
    chances = spam_chance(scores, model["calibration"])
    return calibration_check(labels, chances, float(labels.mean()))


def report(model: dict, data: pd.DataFrame) -> dict:
    """data has the columns text, label (spam, ham or ads), collection, source and group.

    A source can hold a single class. Chances are therefore checked by collection.
    """
    english = data[(data["group"] == "english") & data["label"].isin(["spam", "ham"])]
    spam = english[english["label"] == "spam"]
    samples = {
        source: part.sample(min(len(part), DISGUISE_SAMPLE), random_state=config.SEED)[
            "text"
        ].tolist()
        for source, part in spam.groupby("source")
    }
    return {
        "rows": _rows(model, data),
        "disguised_spam": {source: disguised(model, texts) for source, texts in samples.items()},
        "chances": {name: _chances(model, part) for name, part in english.groupby("collection")},
    }


def main() -> None:
    known = load_messages(config.RAW_FILE)["text"].tolist()
    data, steps = prepare(config.EXTERNAL_DIR, known)
    calibration = load_extras(config.MODELS_DIR, CALIBRATION_FILE)["en"]
    model = {**load_model(config.MODEL_PATH), "calibration": calibration}
    results = {"preparation": steps, **report(model, data)}
    write_json(results, config.REPORTS_DIR / "external_results.json")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
