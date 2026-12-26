"""Send each message to the model of its language, one at a time or in bulk."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from smsspam.calibrate import CALIBRATION_FILE
from smsspam.extras import load_extras
from smsspam.languages import LANGUAGES
from smsspam.model import (
    Prediction,
    fingerprint,
    load_model,
    predict,
    scores_or_nan,
    spam_chance,
)
from smsspam.rejoin import rejoin
from smsspam.router import ROUTER_FILE, is_arabic, route
from smsspam.unsure import load_margins

AUTO = "auto"
# The counts come from service_check.py (reports/fr/service_check.json) and, for English,
# from external.py (reports/external_results.json).
NOTICES = {
    "en": (
        "The English model learnt from messages sent in 2011 or earlier. In a test on newer "
        "spam it caught only 55%, and it often gives genuine bank, shop and operator messages "
        "a high chance of spam."
    ),
    "fr": (
        "Check French results yourself: genuine bank, delivery and code messages are often "
        "marked as spam (8 of 10 invented examples were), because the training data had "
        "almost none. Spam was learnt from scams, not adverts."
    ),
    "ar": (
        "The Arabic model learnt from Egyptian messages, with almost no genuine bank, "
        "delivery or code messages. Real ones may be wrongly marked as spam."
    ),
    "darija": (
        "Experimental: this has not been tested on Darija. No public set of labelled "
        "Darija SMS was found, so the Arabic or French model is used, depending on the script."
    ),
}


@dataclass(frozen=True)
class Reviewer:
    models: dict[str, dict]
    router: Pipeline

    def language_of(self, text: str) -> str:
        return self._detect([text])[0]

    def _detect(self, texts: list[str]) -> list[str]:
        """Split words are put back together first: single letters look like no language."""
        return route(self.router, [rejoin(text) for text in texts])

    def _model_codes(self, texts: list[str], choice: str) -> list[str]:
        if choice == AUTO:
            return self._detect(texts)
        if choice == "darija" and "darija" not in self.models:
            return ["ar" if is_arabic(text) else "fr" for text in texts]
        return [choice] * len(texts)

    def explain(self, text: str, choice: str = AUTO) -> tuple[str, Prediction]:
        """Review one message and say which words mattered."""
        code = self._model_codes([text], choice)[0]
        return _language_name(code, choice), predict(
            self.models[code], LANGUAGES[code].repair(text)
        )

    def review(self, texts: list[str], choice: str = AUTO) -> pd.DataFrame:
        """One row per message, in the order given."""
        table = pd.DataFrame({"message": texts}, dtype=object)
        codes = pd.Series(self._model_codes(texts, choice), index=table.index, dtype=object)
        table["language"] = [_language_name(code, choice) for code in codes]
        table["result"] = "unreadable"
        table["score"] = float("nan")
        table["threshold"] = float("nan")
        table["chance"] = float("nan")
        margins = pd.Series(0.0, index=table.index)
        for code in codes.unique():
            rows = codes.index[codes == code]
            model = self.models[code]
            readable = [LANGUAGES[code].repair(text) for text in table.loc[rows, "message"]]
            scores = scores_or_nan(model["pipeline"], readable)
            table.loc[rows, "score"] = scores
            table.loc[rows, "threshold"] = model["threshold"]
            margins[rows] = model.get("margin", 0.0)
            if "calibration" in model:
                table.loc[rows, "chance"] = spam_chance(scores, model["calibration"])
        is_empty = table["message"].str.strip() == ""
        table.loc[table["score"] >= table["threshold"], "result"] = "spam"
        table.loc[table["score"] < table["threshold"], "result"] = "ham"
        is_unsure = (table["score"] - table["threshold"]).abs() <= margins
        table.loc[is_unsure, "result"] = "unsure"
        table.loc[is_empty, "result"] = "empty"
        table.loc[is_empty, ["score", "threshold", "chance"]] = float("nan")
        table.loc[is_empty, "language"] = ""
        return table


def notices(languages: set[str]) -> list[str]:
    """Known limits of the models that were used, given the names in the results."""
    if any(name.startswith("Darija (") for name in languages):
        return [NOTICES["darija"]]
    return [NOTICES[code] for code in ("en", "fr", "ar") if LANGUAGES[code].name in languages]


def _language_name(code: str, choice: str) -> str:
    name = LANGUAGES[code].name
    return f"Darija ({name} model)" if choice == "darija" and code != "darija" else name


def code_of(language: str) -> str:
    """The model behind a name written by _language_name."""
    name = language.removeprefix("Darija (").removesuffix(" model)")
    return next(code for code, known in LANGUAGES.items() if known.name == name)


def _load(path: Path, code: str, personal_dir: Path | None) -> dict:
    """The tested model, or the personal copy that was made from it."""
    if not path.exists():
        command = f"python -m smsspam.train --language {code}"
        raise FileNotFoundError(f"No model at {path}. Run: {command}")
    if personal_dir is not None and (personal_dir / path.name).exists():
        personal = load_model(personal_dir / path.name)
        if personal["learnt_from"] == fingerprint(path):
            return personal
    return load_model(path)


def load_reviewer(models_dir: Path, personal_dir: Path | None = None) -> Reviewer:
    paths = {code: models_dir / language.model_path.name for code, language in LANGUAGES.items()}
    if not paths["darija"].exists():
        del paths["darija"]
    margins = load_margins(models_dir)
    models = {
        code: {**_load(path, code, personal_dir), "margin": margins.get(code, 0.0)}
        for code, path in paths.items()
    }
    for code, calibration in load_extras(models_dir, CALIBRATION_FILE).items():
        # A personal copy scores differently, and its chances were never checked.
        if "learnt_from" not in models[code]:
            models[code]["calibration"] = calibration
    router_path = models_dir / ROUTER_FILE
    if not router_path.exists():
        raise FileNotFoundError(f"No router at {router_path}. Run: python -m smsspam.router")
    return Reviewer(models, joblib.load(router_path))
