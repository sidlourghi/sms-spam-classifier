import joblib
import numpy as np
import pytest
from conftest import HAM, SPAM

from smsspam.calibrate import (
    CALIBRATION_FILE,
    calibration_check,
    fit_calibration,
    save_calibration,
)
from smsspam.extras import load_extras
from smsspam.model import fingerprint, predict, spam_chance
from smsspam.review import load_reviewer
from smsspam.router import ROUTER_FILE, train_router


def test_fitted_chance_matches_the_share_of_spam_at_each_score():
    rng = np.random.default_rng(0)
    scores = rng.uniform(-2, 2, 20_000)
    labels = (rng.random(20_000) < 1 / (1 + np.exp(-(3 * scores - 1)))).astype(int)
    calibration = fit_calibration(labels, scores)
    assert spam_chance(np.array([1 / 3]), calibration)[0] == pytest.approx(0.5, abs=0.03)
    assert spam_chance(np.array([0.7]), calibration)[0] == pytest.approx(0.75, abs=0.03)


def test_chance_rises_with_the_score_and_never_claims_certainty():
    chances = spam_chance(np.array([-50.0, -0.5, 0.5, 50.0]), {"slope": 6.0, "intercept": 1.0})
    assert chances[0] == 0.01
    assert chances[-1] == 0.99
    assert (np.diff(chances) > 0).all()


def test_chance_of_an_unreadable_message_stays_unknown():
    assert np.isnan(spam_chance(np.array([np.nan]), {"slope": 6.0, "intercept": 1.0})[0])


def test_check_compares_the_chance_with_what_happened():
    labels = np.array([0, 0, 0, 1])
    report = calibration_check(labels, np.array([0.05, 0.05, 0.05, 0.95]), spam_share=0.25)
    assert report["brier_score"] == pytest.approx(0.0025)
    assert report["brier_score_if_always_the_average"] == pytest.approx(0.1875)
    assert [(g["messages"], g["spam"]) for g in report["groups"] if g["messages"]] == [
        (3, 0),
        (1, 1),
    ]


@pytest.fixture
def models_dir(tmp_path, artifact):
    for name in ("final", "fr", "ar"):
        joblib.dump(artifact, tmp_path / f"{name}.joblib")
    joblib.dump(train_router(SPAM + HAM, ["bonjour"]), tmp_path / ROUTER_FILE)
    save_calibration(tmp_path, {"slope": 2.0, "intercept": 0.5})
    return tmp_path


def test_only_english_results_have_a_chance(models_dir, artifact):
    reviewer = load_reviewer(models_dir)
    text = "claim your free prize"
    expected = spam_chance(
        np.array([predict(artifact, text).score]), {"slope": 2.0, "intercept": 0.5}
    )[0]
    assert reviewer.explain(text, "en")[1].chance == pytest.approx(expected)
    assert reviewer.review([text], "en")["chance"].tolist() == pytest.approx([expected])
    assert reviewer.explain(text, "fr")[1].chance is None
    assert reviewer.review([text, ""], "fr")["chance"].isna().all()


def test_chance_is_dropped_once_the_model_was_retrained(models_dir, artifact):
    joblib.dump({**artifact, "config": {}}, models_dir / "final.joblib")
    assert load_extras(models_dir, CALIBRATION_FILE) == {}
    assert load_reviewer(models_dir).explain("free prize", "en")[1].chance is None


def test_personal_copy_has_no_chance_because_it_was_never_checked(models_dir, artifact, tmp_path):
    personal = tmp_path / "personal"
    personal.mkdir()
    learnt_from = fingerprint(models_dir / "final.joblib")
    joblib.dump({**artifact, "learnt_from": learnt_from}, personal / "final.joblib")
    assert load_reviewer(models_dir, personal).explain("free prize", "en")[1].chance is None
