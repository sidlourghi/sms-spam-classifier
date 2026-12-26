import joblib
import pytest
from conftest import HAM, SPAM, write_split

from smsspam import config
from smsspam.corrections import load_votes, replace_votes, save_label
from smsspam.learning import learn, refit
from smsspam.review import code_of, load_reviewer
from smsspam.router import ROUTER_FILE, train_router

TEXT = "meet samir at noon for the parcel"


@pytest.fixture
def project(tmp_path, artifact, monkeypatch):
    for name in ("final", "fr", "ar"):
        joblib.dump(artifact, tmp_path / f"{name}.joblib")
    joblib.dump(train_router(SPAM + HAM, ["bonjour ca va"]), tmp_path / ROUTER_FILE)
    write_split(tmp_path, "train", 6)
    write_split(tmp_path, "val", 2)
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "final.joblib")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(config, "LABELLED_FILE", tmp_path / "labelled.csv")
    monkeypatch.setattr(config, "PERSONAL_DIR", tmp_path / "personal")
    return tmp_path


def result_of(project, text, personal):
    reviewer = load_reviewer(project, config.PERSONAL_DIR if personal else None)
    return reviewer.explain(text, "en")[1].label


def test_a_vote_corrects_the_message_and_leaves_the_tested_model_alone(project):
    before = (project / "final.joblib").read_bytes()
    first = result_of(project, TEXT, personal=True)
    right = "spam" if first == "ham" else "ham"
    save_label(config.LABELLED_FILE, TEXT, right, first, "English")

    outcome = learn("en", TEXT)

    assert outcome.result == right
    assert outcome.votes == 1
    assert result_of(project, TEXT, personal=True) == right
    assert result_of(project, TEXT, personal=False) == first
    assert (project / "final.joblib").read_bytes() == before


def test_a_vote_on_a_message_with_split_words_is_learnt(project):
    text = "m.e.e.t s.a.m.i.r a.t.n.o.o.n for the p a r c e l"
    first = result_of(project, text, personal=True)
    right = "spam" if first == "ham" else "ham"
    save_label(config.LABELLED_FILE, text, right, first, "English")
    assert learn("en", text).result == right
    assert result_of(project, "meet samir atnoon for the parcel", personal=True) == right


def test_only_votes_for_the_same_model_are_used(project):
    save_label(config.LABELLED_FILE, "bonjour", "ham", "spam", "French")
    save_label(config.LABELLED_FILE, "rba7t", "spam", "ham", "Darija (French model)")
    save_label(config.LABELLED_FILE, TEXT, "spam", "ham", "English")
    assert learn("en", TEXT).votes == 1


def test_validation_check_compares_the_tested_and_the_personal_model(project):
    save_label(config.LABELLED_FILE, TEXT, "spam", "ham", "English")
    outcome = learn("en", TEXT)
    assert (outcome.before["tp"], outcome.before["fp"]) == (4, 0)
    assert outcome.after["tp"] + outcome.after["fn"] == 4


def test_personal_model_is_ignored_once_the_tested_model_was_retrained(project, artifact):
    first = result_of(project, TEXT, personal=True)
    save_label(config.LABELLED_FILE, TEXT, "spam" if first == "ham" else "ham", first, "English")
    learn("en", TEXT)
    joblib.dump({**artifact, "config": {"model": "retrained"}}, project / "final.joblib")
    assert result_of(project, TEXT, personal=True) == first


@pytest.mark.parametrize(
    ("name", "code"),
    [("English", "en"), ("Darija (French model)", "fr"), ("Darija", "darija"), ("Arabic", "ar")],
)
def test_result_names_lead_back_to_the_model_that_was_used(name, code):
    assert code_of(name) == code


def test_deleting_every_vote_removes_the_personal_model(project):
    save_label(config.LABELLED_FILE, TEXT, "spam", "ham", "English")
    learn("en", TEXT)
    personal = config.PERSONAL_DIR / "final.joblib"
    assert personal.exists()
    replace_votes(config.LABELLED_FILE, load_votes(config.LABELLED_FILE).iloc[:0])
    refit("en")
    assert not personal.exists()
