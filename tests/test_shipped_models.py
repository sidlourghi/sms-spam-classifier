"""The models kept in Git, as the online demo loads them. The other tests use small ones."""

import pytest

from smsspam import config
from smsspam.review import load_reviewer


@pytest.fixture(scope="module")
def reviewer():
    return load_reviewer(config.MODELS_DIR)


def test_shipped_models_load_with_their_margins_and_chances(reviewer):
    assert {"en", "fr", "ar"} <= set(reviewer.models)
    assert all(reviewer.models[code]["margin"] > 0 for code in ("en", "fr", "ar"))


def test_shipped_english_model_gives_a_label_and_a_chance(reviewer):
    language, spam = reviewer.explain("WINNER! Claim your free prize now, call 07700 900123")
    assert (language, spam.label, spam.chance) == ("English", "spam", 0.99)
    assert reviewer.explain("See you at lunch tomorrow?")[1].label == "ham"
