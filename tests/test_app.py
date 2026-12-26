import joblib
import pytest
from conftest import HAM, SPAM, write_split
from streamlit.testing.v1 import AppTest

from smsspam import config
from smsspam.calibrate import save_calibration
from smsspam.load import load_split
from smsspam.model import predict
from smsspam.router import ROUTER_FILE, train_router
from smsspam.unsure import save_margin

WRONG_SPAM = "👎 Wrong, it is spam"
WRONG_NOT_SPAM = "👎 Wrong, it is not spam"
APP = str(config.ROOT / "src" / "smsspam" / "app.py")
ONLINE_APP = str(config.ROOT / "online" / "streamlit_app.py")


def analyse(message: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.text_area[0].input(message).run()
    return app


def upload(name: str, content: bytes, mime: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.file_uploader[0].upload(name, content, mime).run()
    return app


@pytest.fixture(autouse=True)
def use_test_models(tmp_path, artifact, monkeypatch):
    """The same small model stands in for every language."""
    for name in ("final", "fr", "ar"):
        joblib.dump(artifact, tmp_path / f"{name}.joblib")
    joblib.dump(train_router(SPAM + HAM, ["bonjour ca va", "votre colis"]), tmp_path / ROUTER_FILE)
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "LABELLED_FILE", tmp_path / "labelled.csv")
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "final.joblib")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(config, "PERSONAL_DIR", tmp_path / "personal")
    write_split(tmp_path, "train", 6)
    write_split(tmp_path, "val", 2)


def test_spam_message_is_flagged_with_score_and_words():
    app = analyse("claim your free prize")
    assert "Spam" in app.error[0].value
    assert app.metric[0].label == "Spam score"
    assert "prize" in app.dataframe[0].value["word"].tolist()


def test_ham_message_is_accepted():
    assert "Ham" in analyse("see you at home").success[0].value


def test_every_message_of_an_uploaded_file_is_reviewed():
    app = upload("sms.txt", b"claim your free prize\nsee you at home\n\n", "text/plain")
    assert not app.exception
    table = app.dataframe[0].value
    assert table["result"].tolist() == ["spam", "ham", "empty"]
    assert [m.value for m in app.metric][:2] == ["1", "1"]


def test_csv_column_can_be_chosen():
    content = b"message,note\nsee you at home,claim your free prize\n"
    app = upload("sms.csv", content, "text/csv")
    assert app.dataframe[0].value["result"].tolist() == ["ham"]
    chooser = next(box for box in app.selectbox if box.label.startswith("Column"))
    chooser.select("note").run()
    assert app.dataframe[0].value["result"].tolist() == ["spam"]


def test_file_without_messages_shows_an_error_instead_of_crashing():
    app = upload("sms.txt", b"\n", "text/plain")
    assert not app.exception
    assert "no messages" in app.error[0].value


def test_darija_shows_that_it_is_untested():
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.selectbox[0].select("Darija (experimental)").run()
    app.text_area[0].input("rba7t cadeau").run()
    assert any("not been tested" in warning.value for warning in app.warning)


def test_missing_model_shows_the_command_to_run(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "absent")
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert "smsspam.train" in app.error[0].value


def button(app: AppTest, label: str):
    return next(item for item in app.button if item.label == label)


def select_row(app: AppTest, row: int) -> AppTest:
    app.session_state[app.dataframe[0].key] = {"selection": {"rows": [row], "columns": []}}
    return app.run()


def test_nothing_is_saved_until_a_button_is_pressed():
    app = analyse("claim your free prize")
    assert not config.LABELLED_FILE.exists()
    button(app, WRONG_NOT_SPAM).click().run()
    assert not app.exception
    saved = load_split(config.LABELLED_FILE)
    assert saved.loc[0, ["text", "label", "model_result"]].tolist() == [
        "claim your free prize",
        "ham",
        "spam",
    ]


def test_selected_row_is_explained_and_can_be_labelled():
    app = upload("sms.txt", b"claim your free prize\nsee you at home\n\n", "text/plain")
    app = select_row(app, 1)
    assert not app.exception
    assert "home" in app.dataframe[1].value["word"].tolist()
    button(app, WRONG_SPAM).click().run()
    assert load_split(config.LABELLED_FILE)["text"].tolist() == ["see you at home"]


def test_row_is_taken_from_the_filtered_table():
    app = upload("sms.txt", b"claim your free prize\nsee you at home\n", "text/plain")
    next(box for box in app.selectbox if box.label == "Show").select("ham").run()
    assert "home" in select_row(app, 0).dataframe[1].value["word"].tolist()


def test_selecting_an_empty_row_does_not_crash():
    app = select_row(upload("sms.txt", b"\nsee you at home\n", "text/plain"), 0)
    assert not app.exception
    assert not app.button


def test_file_open_in_another_program_shows_an_error(monkeypatch):
    app = analyse("claim your free prize")
    monkeypatch.setattr(config, "LABELLED_FILE", config.MODELS_DIR)
    button(app, "👍 Right, it is spam").click().run()
    assert not app.exception
    assert any("could not be saved" in error.value for error in app.error)


def test_missed_spam_is_learnt_from_one_vote_and_can_be_switched_off():
    app = analyse("see you at home")
    assert "Ham" in app.success[0].value
    button(app, WRONG_SPAM).click().run()
    assert not app.exception
    assert "Spam" in app.error[0].value
    assert any("learnt" in message.value for message in app.success)
    app.checkbox[0].uncheck().run()
    assert "Ham" in app.success[0].value


def test_vote_is_kept_when_the_training_data_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "absent")
    app = analyse("see you at home")
    button(app, WRONG_SPAM).click().run()
    assert not app.exception
    assert any("smsspam.prepare" in warning.value for warning in app.warning)
    assert len(load_split(config.LABELLED_FILE)) == 1


def test_unsure_message_says_so_and_can_be_voted_on():
    score = predict(joblib.load(config.MODEL_PATH), "see you at home").score
    save_margin(config.MODELS_DIR, "en", abs(score) + 0.01)
    app = analyse("see you at home")
    assert "Unsure" in app.warning[0].value
    assert "not spam" in app.warning[0].value
    button(app, "It is spam").click().run()
    assert not app.exception
    assert len(load_split(config.LABELLED_FILE)) == 1


def edit_votes(app: AppTest, changes: dict) -> AppTest:
    app.session_state[app.data_editor[0].key] = {
        "edited_rows": changes,
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    button(app, "Save changes").click().run()
    assert not app.exception
    return app


def test_votes_can_be_corrected_and_deleted_on_their_page():
    app = analyse("see you at home")
    button(app, WRONG_SPAM).click().run()
    app = edit_votes(app, {0: {"label": "ham"}})
    assert load_split(config.LABELLED_FILE)["label"].tolist() == ["ham"]
    assert "Ham" in next(m.value for m in app.success if "Ham" in m.value)
    edit_votes(app, {0: {"delete": True}})
    assert load_split(config.LABELLED_FILE).empty
    assert not list(config.PERSONAL_DIR.glob("*.joblib"))


def test_votes_page_starts_empty():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.data_editor
    assert any("no votes yet" in info.value for info in app.info)


def test_saved_changes_are_reported_when_the_app_cannot_learn_again(monkeypatch, tmp_path):
    app = analyse("see you at home")
    button(app, WRONG_SPAM).click().run()
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "absent")
    app = edit_votes(app, {0: {"label": "ham"}})
    assert load_split(config.LABELLED_FILE)["label"].tolist() == ["ham"]
    assert any("Your changes are saved" in warning.value for warning in app.warning)


def tabs_position(app: AppTest) -> int:
    return next(i for i, block in app.main.children.items() if "tab" in block.type)


def test_tabs_stay_in_place_when_a_notice_comes_and_goes():
    """Streamlit goes back to the first tab whenever the tabs move on the page."""
    app = analyse("see you at home")
    positions = [tabs_position(app)]
    button(app, WRONG_SPAM).click().run()
    positions.append(tabs_position(app))
    positions.append(tabs_position(app.run()))
    assert len(set(positions)) == 1


def test_editing_votes_waits_for_the_save_button():
    app = analyse("see you at home")
    button(app, WRONG_SPAM).click().run()
    assert button(app, "Save changes").form_id


def test_calibrated_model_shows_the_chance_of_spam():
    save_calibration(config.MODELS_DIR, {"slope": 2.0, "intercept": 0.0})
    app = analyse("claim your free prize")
    assert app.metric[0].label == "Chance of spam"
    assert app.metric[0].value.endswith("%")
    assert any("Spam from 50%" in caption.value for caption in app.caption)


def run_online(message: str) -> AppTest:
    app = AppTest.from_file(ONLINE_APP, default_timeout=30).run()
    app.text_area[0].input(message).run()
    assert not app.exception
    return app


def test_online_version_reviews_but_cannot_save_anything():
    app = run_online("claim your free prize")
    assert "Spam" in app.error[0].value
    assert not app.button
    assert [tab.label for tab in app.tabs] == ["One message", "Upload a file"]
    assert not config.LABELLED_FILE.exists()


def test_online_version_warns_about_private_messages():
    assert any("private" in info.value for info in run_online("see you at home").info)


def test_online_version_ignores_what_was_learnt_on_this_computer():
    app = analyse("see you at home")
    button(app, WRONG_SPAM).click().run()
    online = run_online("see you at home")
    assert "Ham" in online.success[0].value
    assert not online.checkbox
