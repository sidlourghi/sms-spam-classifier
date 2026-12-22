import pytest

from smsspam.explain import word_contributions
from smsspam.predict import load_model, predict


def test_labels_spam_and_ham_with_a_score_against_the_threshold(artifact):
    spam, ham = predict(artifact, "claim your free prize"), predict(artifact, "see you at home")
    assert (spam.label, ham.label) == ("spam", "ham")
    assert spam.score >= spam.threshold > ham.score


def test_word_contributions_add_up_to_the_model_score(artifact):
    text = "FREE prize!! see you, free £100 xyzzy"
    pipeline = artifact["pipeline"]
    contributions = word_contributions(pipeline, text)
    total = sum(value for _, value in contributions) + pipeline.named_steps["model"].intercept_[0]
    assert total == pytest.approx(pipeline.decision_function([text])[0])
    assert [word for word, _ in contributions].count("free") == 1


def test_empty_message_is_rejected(artifact):
    with pytest.raises(ValueError, match="empty"):
        predict(artifact, "   ")


def test_missing_model_names_the_command_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="smsspam.train"):
        load_model(tmp_path / "absent.joblib")


def test_saved_model_predicts_the_same_after_loading(model_path, artifact):
    loaded = load_model(model_path)
    assert predict(loaded, "win a prize").score == predict(artifact, "win a prize").score
