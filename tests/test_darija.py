"""The user's own Darija file, from raw data to a reviewed message."""

from dataclasses import replace

import joblib
import pytest
from conftest import HAM, SPAM

from smsspam import evaluate, prepare, train
from smsspam.languages import DARIJA
from smsspam.review import NOTICES, load_reviewer, notices
from smsspam.router import ROUTER_FILE, train_router

NAMES = ["samir", "lina", "yacine", "amel", "karim", "nadia", "walid", "meriem", "sofiane", "imane"]
PLACES = ["oran", "setif", "bejaia", "annaba", "tlemcen", "batna", "blida", "jijel"]


def write_own_file(raw_dir):
    """Placeholder sentences: only the plumbing is tested, not Darija."""
    pairs = [f"{name} {place}" for name in NAMES for place in PLACES]
    lines = ["text;label"]
    lines += [f"wach rak {pair};ham" for pair in pairs]
    lines += [f"rba7t cadeau مبروك {pair};spam" for pair in pairs]
    (raw_dir / "darija.csv").write_text("\n".join(lines), encoding="cp1256")


def test_own_file_becomes_a_model_that_the_app_uses(tmp_path, artifact):
    for name in ("final", "fr", "ar"):
        joblib.dump(artifact, tmp_path / f"{name}.joblib")
    joblib.dump(train_router(SPAM + HAM, ["votre colis"]), tmp_path / ROUTER_FILE)
    write_own_file(tmp_path)
    reports, model_path = tmp_path / "reports", tmp_path / "darija.joblib"

    # A high threshold keeps these near-identical placeholder sentences.
    language = replace(DARIJA, near_duplicate_threshold=0.999)
    prepare.run(language, tmp_path, tmp_path, reports)
    train.run(tmp_path, reports, model_path, language, n_jobs=1)
    evaluate.run(tmp_path, reports, model_path, language)

    reviewer = load_reviewer(tmp_path)
    name, result = reviewer.explain("rba7t cadeau", "darija")
    assert (name, result.label) == ("Darija", "spam")
    assert result.words
    assert reviewer.review(["wach rak samir"], "darija")["result"].tolist() == ["ham"]


def test_untested_notice_is_shown_only_when_another_model_stands_in():
    assert notices({"Darija (French model)"}) == [NOTICES["darija"]]
    assert notices({"Darija"}) == []
    assert notices({"French", "Arabic", ""}) == [NOTICES["fr"], NOTICES["ar"]]
    assert notices({"English"}) == [NOTICES["en"]]


def test_missing_language_model_names_the_right_command(tmp_path, artifact):
    for name in ("final", "ar"):
        joblib.dump(artifact, tmp_path / f"{name}.joblib")
    with pytest.raises(FileNotFoundError, match="smsspam.train --language fr"):
        load_reviewer(tmp_path)
