import json
from dataclasses import replace

import joblib
import pandas as pd
import pytest

from smsspam import evaluate, prepare, train
from smsspam.baselines import DigitOrLinkRule
from smsspam.languages import ARABIC, ENGLISH, LANGUAGES

HAM = ["انا في البيت", "نتقابل بكره", "ازيك عامل ايه", "تصبح علي خير", "فين المفتاح"]
SPAM = ["اربح هدية 100", "خصم 50% اليوم", "عرض مجاني http://x.ly/a", "كلم 123 ببلاش", "كاش باك 10"]
NAMES = "سمك بحر قمر شجر كتاب قلم باب ورد جبل نهر"


def arabic_frame() -> pd.DataFrame:
    suffixes = [f"{a} {b}" for a in NAMES.split() for b in NAMES.split()]
    rows = [
        (label, f"{texts[n % 5]} {suffix}")
        for label, texts in (("ham", HAM), ("spam", SPAM))
        for n, suffix in enumerate(suffixes)
    ]
    rows.append(("ham", "123 :)"))
    frame = pd.DataFrame(rows, columns=["label", "text"])
    frame.insert(0, "id", range(len(frame)))
    return frame


def test_every_language_has_its_own_files():
    paths = [(la.processed_dir, la.reports_dir, la.model_path) for la in LANGUAGES.values()]
    assert set(LANGUAGES) == {"en", "ar", "fr", "darija"}
    assert all(len(set(column)) == 4 for column in zip(*paths, strict=True))


def test_digit_or_link_rule_reads_the_raw_message():
    rule = DigitOrLinkRule()
    scores = rule.decision_function(["كلم 123", "كلم ١٢٣", "voir bit.ly/abc", "a demain"])
    assert (scores >= rule.threshold).tolist() == [True, True, True, False]


def test_arabic_goes_through_prepare_train_and_evaluate(tmp_path):
    language = replace(ARABIC, load=lambda _: arabic_frame(), near_duplicate_threshold=0.98)
    reports, model_path = tmp_path / "reports", tmp_path / "ar.joblib"

    prepared = prepare.run(language, tmp_path, tmp_path, reports)
    trained = train.run(tmp_path, reports, model_path, language, n_jobs=1)
    tested = evaluate.run(tmp_path, reports, model_path, language)

    assert prepared["removed_without_words"] == {"ham": 1, "spam": 0}
    assert trained["chosen"]["features"] is False
    assert set(trained["cleaning_comparison"]) == {"words_only", "raw_text"}
    assert "digit_or_link_rule" in tested["models"]
    assert joblib.load(model_path)["pipeline"].predict(["اربح هدية"]).shape == (1,)
    assert json.loads((reports / "validation_results.json").read_text("utf-8"))


def test_unknown_language_is_refused():
    with pytest.raises(SystemExit):
        prepare.main(["--language", "xx"])


def test_english_keeps_its_documented_choice():
    assert ENGLISH.final_model == "linear_svm"
    assert ARABIC.final_model is None
