import pytest
from conftest import HAM, SPAM

from smsspam.languages import ARABIC, FRENCH
from smsspam.pipelines import build_pipeline
from smsspam.review import Reviewer, load_reviewer
from smsspam.router import train_router

FRENCH_TEXTS = ["votre colis est bloque", "je suis a la maison", "gagnez un cadeau", "a demain"]
ARABIC_TEXTS = ["اربح هدية الان", "انا في البيت", "خصم كبير اليوم", "نتقابل بكره"]


def fitted(language, texts):
    pipeline = build_pipeline("char", (), "linear_svm", language.clean)
    return {"pipeline": pipeline.fit(texts * 3, [1, 0, 1, 0] * 3), "threshold": 0.0}


@pytest.fixture(scope="module")
def reviewer(artifact):
    models = {
        "en": artifact,
        "fr": fitted(FRENCH, FRENCH_TEXTS),
        "ar": fitted(ARABIC, ARABIC_TEXTS),
    }
    return Reviewer(models, train_router(SPAM + HAM, FRENCH_TEXTS))


def test_each_message_goes_to_the_model_of_its_language(reviewer):
    result = reviewer.review(["claim your free prize", "votre colis est bloque", "اربح هدية الان"])
    assert result["language"].tolist() == ["English", "French", "Arabic"]
    assert result["result"].tolist() == ["spam", "spam", "spam"]


def test_order_and_every_row_are_kept(reviewer):
    texts = ["انا في البيت", "", "see you at lunch today", "  ", "a demain"]
    result = reviewer.review(texts)
    assert result["message"].tolist() == texts
    assert result["result"].tolist() == ["ham", "empty", "ham", "empty", "ham"]
    assert result.loc[result["result"] == "empty", "language"].tolist() == ["", ""]


def test_arabic_message_with_a_long_link_is_still_arabic(reviewer):
    assert reviewer.language_of("اربح هدية https://example.com/a-very-long-link") == "ar"


def test_message_the_model_cannot_read_is_not_labelled(reviewer):
    result = reviewer.review(["123 456", "你好"], choice="ar")
    assert result["result"].tolist() == ["unreadable", "unreadable"]
    assert result["score"].isna().all()


def test_darija_uses_the_model_of_its_script_until_it_has_its_own(reviewer, artifact):
    texts = ["اربح هدية", "rba7t cadeau"]
    assert reviewer.review(texts, choice="darija")["language"].tolist() == [
        "Darija (Arabic model)",
        "Darija (French model)",
    ]
    own = Reviewer({**reviewer.models, "darija": artifact}, reviewer.router)
    assert own.review(texts, choice="darija")["language"].tolist() == ["Darija", "Darija"]


def test_bulk_and_single_review_agree(reviewer):
    texts = [*SPAM, *HAM, *FRENCH_TEXTS, *ARABIC_TEXTS]
    together = reviewer.review(texts)["score"].tolist()
    assert together == pytest.approx([reviewer.review([t])["score"][0] for t in texts])


def test_missing_models_name_the_command_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="smsspam.train"):
        load_reviewer(tmp_path)
