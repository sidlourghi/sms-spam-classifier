import pytest
from conftest import HAM, SPAM

from smsspam.languages import FRENCH
from smsspam.model import predict
from smsspam.pipelines import build_pipeline
from smsspam.rejoin import rejoin
from smsspam.rejoin_check import HARDER
from smsspam.review import Reviewer
from smsspam.router import train_router

DISGUISED = "c.l.a.i.m your F R E E prize"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Get a F.R.E.E prize", "Get a FREE prize"),
        ("W I N now", "WIN now"),
        ("c-a-s-h or p_r_i_z_e", "cash or prize"),
        ("f  r  e  e entry", "free entry"),
    ],
)
def test_split_words_are_put_back_together(text, expected):
    assert rejoin(text) == expected


@pytest.mark.parametrize(
    "text",
    ["e.g. at 5 p.m.", "love you x x x", "1.2.3 and 4 5 6", "plan b or c", "F.RE.E", "see you"],
)
def test_ordinary_text_is_left_alone(text):
    assert rejoin(text) == text


def test_harder_disguises_are_not_undone():
    """They are reported so that the rule is not judged only on what it was written for."""
    assert all(rejoin(change("claim")) != "claim" for change in HARDER.values())


@pytest.fixture(scope="module")
def reviewer(artifact):
    french = build_pipeline("char", (), "linear_svm", FRENCH.clean)
    texts = ["votre colis est bloque", "je suis a la maison", "gagnez un cadeau", "a demain"]
    models = {"en": artifact, "fr": {"pipeline": french.fit(texts, [1, 0, 1, 0]), "threshold": 0.0}}
    return Reviewer(models, train_router(SPAM + HAM, texts))


def test_disguised_english_message_scores_like_the_plain_one(reviewer, artifact):
    plain = predict(artifact, "claim your FREE prize")
    table = reviewer.review([DISGUISED])
    assert table.loc[0, ["message", "language"]].tolist() == [DISGUISED, "English"]
    assert table.loc[0, "score"] == pytest.approx(plain.score)
    language, single = reviewer.explain(DISGUISED)
    assert (language, single) == ("English", plain)


def test_french_model_still_reads_the_message_as_written(reviewer):
    text = "a d e m a i n colis"
    as_written = predict(reviewer.models["fr"], text).score
    assert reviewer.review([text], "fr")["score"].tolist() == [as_written]
    assert reviewer.explain(text, "fr")[1].score == as_written
