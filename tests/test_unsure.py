import joblib
import numpy as np
import pytest
from conftest import HAM, SPAM

from smsspam.model import predict
from smsspam.review import Reviewer, load_reviewer
from smsspam.router import ROUTER_FILE, train_router
from smsspam.unsure import MARGINS_FILE, choose_margin, load_margins, range_check, save_margin


def test_margin_covers_the_chosen_share_of_messages_nearest_the_threshold():
    scores = np.linspace(-1, 1, 101)
    margin = choose_margin(scores, threshold=0.0, share=0.05)
    assert (np.abs(scores) <= margin).mean() == pytest.approx(0.05, abs=0.02)


def test_check_counts_unsure_messages_and_the_mistakes_among_them():
    labels, scores = np.array([1, 0, 1, 0]), np.array([-0.1, 0.1, 2.0, 3.0])
    assert range_check(labels, scores, threshold=0.0, margin=0.5) == {
        "messages": 4,
        "unsure": 2,
        "mistakes": 3,
        "mistakes_unsure": 2,
    }


def test_message_near_the_threshold_is_unsure_in_single_and_bulk_review(artifact):
    text = "free lunch today"
    score = predict(artifact, text).score
    close = {**artifact, "threshold": score - 0.05, "margin": 0.1}
    far = {**artifact, "threshold": score - 0.5, "margin": 0.1}
    router = train_router(SPAM + HAM, ["bonjour"])
    for model, expected in ((close, "unsure"), (far, "spam")):
        reviewer = Reviewer({"en": model}, router)
        assert reviewer.explain(text, "en")[1].label == expected
        assert reviewer.review([text], "en")["result"].tolist() == [expected]


def test_margin_is_ignored_once_its_model_was_retrained(tmp_path, artifact):
    for name in ("final", "fr", "ar"):
        joblib.dump(artifact, tmp_path / f"{name}.joblib")
    joblib.dump(train_router(SPAM + HAM, ["bonjour"]), tmp_path / ROUTER_FILE)
    save_margin(tmp_path, "en", 0.3)
    save_margin(tmp_path, "fr", 0.2)
    assert load_margins(tmp_path) == {"en": 0.3, "fr": 0.2}
    joblib.dump({**artifact, "config": {}}, tmp_path / "fr.joblib")
    assert load_margins(tmp_path) == {"en": 0.3}
    models = load_reviewer(tmp_path).models
    assert (models["en"]["margin"], models["fr"]["margin"]) == (0.3, 0.0)
    assert (tmp_path / MARGINS_FILE).exists()
