"""Learn from the user's votes, in a personal copy of a model.

The tested model is never changed, so its published results stay true. The copy
is fitted again on the training data plus the votes, with the same settings and
the same threshold. A vote counts as much as one training message.
"""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone

from smsspam import config
from smsspam.languages import LANGUAGES
from smsspam.load import Messages, load_split
from smsspam.metrics import evaluate
from smsspam.model import fingerprint, load_model, predict
from smsspam.pipelines import spam_scores
from smsspam.review import code_of
from smsspam.unsure import load_margins


@dataclass(frozen=True)
class Learnt:
    result: str
    votes: int
    # Validation results of the tested model and of the personal copy.
    before: dict
    after: dict


def votes_for(code: str) -> Messages:
    """The votes for one model, as that model will read them."""
    votes = load_split(config.LABELLED_FILE)
    votes = votes[votes["language"].map(code_of) == code]
    return Messages.from_frame(votes.assign(text=votes["text"].map(LANGUAGES[code].repair)))


def refit(code: str) -> tuple[dict, dict]:
    """Fit the personal copy with every vote so far. Return the tested model and the copy.

    Without votes there is nothing personal left, so the copy is removed.
    """
    language = LANGUAGES[code]
    base_path = config.MODELS_DIR / language.model_path.name
    base, votes = load_model(base_path), votes_for(code)
    if not votes.texts:
        (config.PERSONAL_DIR / base_path.name).unlink(missing_ok=True)
        return base, base
    train = Messages.from_frame(load_split(language.processed_dir / "train.csv"))
    pipeline = clone(base["pipeline"]).fit(
        train.texts + votes.texts, np.concatenate([train.labels, votes.labels])
    )
    model = {**base, "pipeline": pipeline, "learnt_from": fingerprint(base_path)}
    _save(model, config.PERSONAL_DIR / base_path.name)
    return base, model


def learn(code: str, text: str) -> Learnt:
    """Learn from the saved votes, and review the text again."""
    base, model = refit(code)
    val = Messages.from_frame(load_split(LANGUAGES[code].processed_dir / "val.csv"))
    before, after = (
        evaluate(val.labels, spam_scores(m["pipeline"], val.texts), m["threshold"])
        for m in (base, model)
    )
    margin = load_margins(config.MODELS_DIR).get(code, 0.0)
    result = predict({**model, "margin": margin}, LANGUAGES[code].repair(text)).label
    return Learnt(result, len(votes_for(code).texts), before, after)


def _save(model: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(model, temporary)
    temporary.replace(path)
