import pytest
from streamlit.testing.v1 import AppTest

from smsspam import config

APP = str(config.ROOT / "src" / "smsspam" / "app.py")


def analyse(message: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.text_area[0].input(message).run()
    return app


@pytest.fixture(autouse=True)
def use_test_model(model_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", model_path)


def test_spam_message_is_flagged_with_score_and_words():
    app = analyse("claim your free prize")
    assert "Spam" in app.error[0].value
    assert app.metric[0].label == "Spam score"
    assert "prize" in app.dataframe[0].value["word"].tolist()


def test_ham_message_is_accepted():
    assert "Ham" in analyse("see you at home").success[0].value


def test_missing_model_shows_the_command_to_run(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "absent.joblib")
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert "smsspam.train" in app.error[0].value
