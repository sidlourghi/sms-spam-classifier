"""What differs between languages. Everything else in the pipeline is shared."""

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from smsspam import config
from smsspam.baselines import DigitOrLinkRule, KeywordRule
from smsspam.clean import dedup_key
from smsspam.features import SIMPLE_FEATURES, model_texts
from smsspam.load import load_messages
from smsspam.normalise import arabic_texts, darija_texts, french_texts
from smsspam.rejoin import rejoin
from smsspam.sources import load_arabic, load_darija, load_french

TextCleaner = Callable[[Iterable[str]], list[str]]


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    load: Callable[[Path], pd.DataFrame]
    clean: TextCleaner
    # Applied to a message before the trained model reads it; str() changes nothing.
    repair: Callable[[str], str] = str
    # Defaults for the languages added after English. Only character n-grams are
    # tried, and no length, digit or link features: see normalise.py.
    near_duplicate_threshold: float = 0.65
    residual_levels: tuple[float, ...] = (0.5, 0.6)
    representations: tuple[str, ...] = ("char",)
    feature_sets: tuple[tuple[str, ...], ...] = ((),)
    rule_name: str = "digit_or_link_rule"
    rule: type[KeywordRule] | type[DigitOrLinkRule] = DigitOrLinkRule
    # None: the rule in selection.py decides, with no slack in recall.
    final_model: str | None = None
    final_model_reason: str | None = None

    def key(self, text: str) -> str:
        """Form used to match duplicates: exactly what the model would see."""
        return self.clean([text])[0]

    @property
    def raw_dir(self) -> Path:
        return config.RAW_DIR / self.code

    @property
    def processed_dir(self) -> Path:
        return config.PROCESSED_DIR / self.code

    @property
    def reports_dir(self) -> Path:
        return config.REPORTS_DIR / self.code

    @property
    def model_path(self) -> Path:
        return config.MODELS_DIR / f"{self.code}.joblib"


class English(Language):
    """The original project; its files stay at the top of each folder."""

    def key(self, text: str) -> str:
        return dedup_key(text)

    @property
    def raw_dir(self) -> Path:
        return config.RAW_DIR

    @property
    def processed_dir(self) -> Path:
        return config.PROCESSED_DIR

    @property
    def reports_dir(self) -> Path:
        return config.REPORTS_DIR

    @property
    def model_path(self) -> Path:
        return config.MODEL_PATH


ENGLISH = English(
    code="en",
    name="English",
    load=lambda raw_dir: load_messages(raw_dir / config.RAW_FILE.name),
    clean=model_texts,
    repair=rejoin,
    near_duplicate_threshold=config.NEAR_DUPLICATE_THRESHOLD,
    residual_levels=config.RESIDUAL_LEVELS,
    representations=("word", "char", "both"),
    feature_sets=((), tuple(SIMPLE_FEATURES)),
    rule_name="keyword_rule",
    rule=KeywordRule,
    final_model=config.FINAL_MODEL,
    final_model_reason=config.FINAL_MODEL_REASON,
)
ARABIC = Language("ar", "Arabic", load_arabic, arabic_texts)
FRENCH = Language("fr", "French", load_french, french_texts)
DARIJA = Language("darija", "Darija", load_darija, darija_texts)
LANGUAGES = {language.code: language for language in (ENGLISH, ARABIC, FRENCH, DARIJA)}


def language_from_command_line(description: str, arguments: Sequence[str] | None) -> Language:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--language", choices=list(LANGUAGES), default="en")
    return LANGUAGES[parser.parse_args(arguments).language]
