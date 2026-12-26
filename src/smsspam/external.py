"""Score the finished English model on messages from other collections.

The plan in docs/new_data_test.md was written before any of these messages was scored.
Nothing here trains, tunes or chooses anything.
"""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from smsspam.baselines import DigitOrLinkRule, KeywordRule
from smsspam.calibrate import calibration_check
from smsspam.check_file import share_flagged
from smsspam.config import NEAR_DUPLICATE_THRESHOLD, SEED
from smsspam.dedup import best_similarity, deduplicate
from smsspam.model import spam_chance
from smsspam.pipelines import spam_scores
from smsspam.rejoin import rejoin
from smsspam.rejoin_check import disguised

# Common Filipino function words. "at" and "may" are left out: they are English too.
FILIPINO_WORDS = frozenset(
    {"ang", "ng", "mga", "sa", "na", "po", "ay", "ka", "mo", "ko", "ako", "ito", "kung"}
    | {"hindi", "lang", "din", "rin", "nang", "inyong", "iyong", "ikaw", "kayo", "namin"}
    | {"natin", "siya", "sila", "wala", "mag", "ba", "pa", "para"}
)
_WORD = re.compile(r"[a-z]+")
# Each disguise means scoring every message again, so a sample is enough.
DISGUISE_SAMPLE = 1000


def language_group(text: str) -> str:
    """English, Filipino or unclear, by the number of different function words."""
    words = set(_WORD.findall(text.lower()))
    filipino = len(words & FILIPINO_WORDS)
    english = len((words - FILIPINO_WORDS) & ENGLISH_STOP_WORDS)
    if english == filipino == 0:
        return "unclear"
    return "english" if english >= filipino else "filipino"


def without_known_messages(data: pd.DataFrame, known: list[str]) -> pd.DataFrame:
    """Drop repeats, and anything close to a message this project already used."""
    numbered = data.assign(id=range(len(data)))
    kept, _ = deduplicate(numbered, NEAR_DUPLICATE_THRESHOLD)
    is_new = best_similarity(kept["text"], known) < NEAR_DUPLICATE_THRESHOLD
    return kept[is_new].drop(columns="id").reset_index(drop=True)


def _flags(model: dict, texts: list[str]) -> dict[str, np.ndarray]:
    """Which messages each method marks as spam."""
    pipeline, threshold = model["pipeline"], model["threshold"]
    return {
        "model": spam_scores(pipeline, texts) >= threshold,
        "app": spam_scores(pipeline, [rejoin(text) for text in texts]) >= threshold,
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
    """data has the columns text, label (spam, ham or ads), source and group."""
    english = data[(data["group"] == "english") & data["label"].isin(["spam", "ham"])]
    spam = english[english["label"] == "spam"]
    samples = {
        source: part.sample(min(len(part), DISGUISE_SAMPLE), random_state=SEED)["text"].tolist()
        for source, part in spam.groupby("source")
    }
    return {
        "rows": _rows(model, data),
        "disguised_spam": {source: disguised(model, texts) for source, texts in samples.items()},
        "chances": {source: _chances(model, part) for source, part in english.groupby("source")},
    }
