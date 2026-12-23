"""Decide which language model should read a message.

Usage: python -m smsspam.router   (after preparing English and French)

Arabic script goes to the Arabic model. For Latin script, a small Naive Bayes
model separates English from French. Darija is not detected: the user selects it.
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from smsspam import config
from smsspam.languages import ARABIC, ENGLISH, FRENCH, Language
from smsspam.load import load_split, write_json
from smsspam.normalise import arabic_texts, french_texts

ROUTER_FILE = "router.joblib"
# Adverts in Arabic often contain Latin brand names, so a third is enough.
ARABIC_SHARE = 1 / 3


def is_arabic(text: str) -> bool:
    """Compare letters after links are removed."""
    arabic, latin = (len(clean([text])[0]) for clean in (arabic_texts, french_texts))
    return arabic > 0 and arabic / (arabic + latin) >= ARABIC_SHARE


def train_router(english: list[str], french: list[str]) -> Pipeline:
    router = Pipeline(
        [
            ("clean", FunctionTransformer(french_texts)),
            ("features", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))),
            ("model", MultinomialNB(fit_prior=False)),
        ]
    )
    return router.fit(english + french, ["en"] * len(english) + ["fr"] * len(french))


def route(router: Pipeline, texts: list[str]) -> list[str]:
    if not texts:
        return []
    latin = router.predict(texts)
    return ["ar" if is_arabic(t) else str(code) for t, code in zip(texts, latin, strict=True)]


def _texts(language: Language, split: str) -> list[str]:
    return load_split(language.processed_dir / f"{split}.csv")["text"].tolist()


def validation_report(router: Pipeline) -> dict:
    """How many validation messages of each language are sent to each model."""
    report = {}
    for language in (ENGLISH, FRENCH, ARABIC):
        routed = np.array(route(router, _texts(language, "val")))
        counts = {code: int((routed == code).sum()) for code in ("en", "fr", "ar")}
        report[language.code] = {"messages": len(routed), "sent_to": counts}
    return report


def main(models_dir: Path = config.MODELS_DIR, reports_dir: Path = config.REPORTS_DIR) -> None:
    router = train_router(_texts(ENGLISH, "train"), _texts(FRENCH, "train"))
    report = validation_report(router)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(router, models_dir / ROUTER_FILE)
    write_json(report, reports_dir / "router_results.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
