"""Web page for checking one message or a whole file.

Usage: streamlit run src/smsspam/app.py

The online version (online/streamlit_app.py) uses the same page without votes: a server
would mix the votes and messages of all its visitors.
"""

import zlib
from pathlib import Path

import pandas as pd
import streamlit as st

from smsspam import config
from smsspam.calibrate import describe_cutoffs
from smsspam.corrections import count_votes, load_votes, replace_votes, save_label
from smsspam.learning import learn, refit
from smsspam.model import Prediction
from smsspam.review import AUTO, Reviewer, code_of, load_reviewer, notices
from smsspam.upload import read_table, results_csv, suggest_column

TOP_WORDS = 10
CHOICES = {
    "Detect automatically": AUTO,
    "English": "en",
    "French": "fr",
    "Arabic": "ar",
    "Darija (experimental)": "darija",
}
DECIMALS = {"score": 3, "threshold": 3, "chance": 2}
RESULTS = ("spam", "ham", "unsure", "unreadable", "empty")
RESULT_HELP = (
    "Ham means not spam. Unsure means too close to call: check these yourself. "
    "Unreadable means that no words were left that the model for that language can read. "
    "Each language has its own score scale and threshold, so do not compare scores between them. "
    "The chance of spam is given for English only. The downloaded file also has the thresholds."
)
ONLINE_NOTICE = (
    "Online demo. Messages are sent to a server to be reviewed, and this app does not save "
    "them. Please do not enter private messages. Voting, which teaches the app, works only "
    "when you run it on your own computer."
)


def personal_version() -> tuple[int, ...]:
    """Changes whenever the app has learnt something, so that caches are renewed."""
    return tuple(p.stat().st_mtime_ns for p in sorted(config.PERSONAL_DIR.glob("*.joblib")))


@st.cache_resource(max_entries=2)
def cached_reviewer(models_dir: str, personal_dir: str | None, version: tuple) -> Reviewer:
    return load_reviewer(Path(models_dir), Path(personal_dir) if personal_dir else None)


@st.cache_data(max_entries=1, show_spinner="Reviewing messages", scope="session")
def cached_review(source: tuple, messages: list[str], choice: str) -> pd.DataFrame:
    """Kept in memory, for this visitor only, so that selecting a row stays fast."""
    return cached_reviewer(*source).review(messages, choice)


def show_notices(languages: set[str]) -> None:
    for notice in notices(languages):
        st.warning(notice)


def vote(message: str, label: str, language: str, result: str) -> tuple[str, str]:
    """Save the vote and learn from it. Return the kind of notice to show, and its text."""
    try:
        save_label(config.LABELLED_FILE, message, label, result, language)
    except OSError as error:
        return "error", f"The vote could not be saved. Is the file open elsewhere? {error}"
    try:
        learnt = learn(code_of(language), message)
    except FileNotFoundError as error:
        return "warning", (
            "The vote is saved, but the app could not learn from it, because its training "
            f"data is missing. Run python -m smsspam.prepare. {error}"
        )
    except OSError as error:
        return "error", f"The vote is saved, but the app could not learn from it. {error}"
    before, after = learnt.before, learnt.after
    check = (
        f"On {sum(after[k] for k in ('tp', 'fp', 'fn', 'tn')):,} other labelled messages, spam "
        f"caught went from {before['tp']} to {after['tp']} and false alarms from "
        f"{before['fp']} to {after['fp']}, compared with the tested model."
    )
    if learnt.result == "unsure":
        return "warning", (
            f"The app learnt from your vote, but is still unsure about this message. {check}"
        )
    if learnt.result != label:
        return "warning", (
            f"The app learnt from your vote but still says {learnt.result}: this message "
            f"looks too much like others it was taught. More votes on similar ones help. {check}"
        )
    return "success", f"The app has learnt from your vote. {check}"


def ask_for_vote(message: str, language: str, result: str, key: str) -> None:
    st.subheader("Is this right?")
    st.caption(
        "Your vote and this message are saved on this computer only, and the app learns "
        "from them. The tested model is kept, so you can switch the learning off."
    )
    for column, label in zip(st.columns(2), ("spam", "ham"), strict=True):
        name = "it is spam" if label == "spam" else "it is not spam"
        if result in RESULTS[:2]:
            name = f"👍 Right, {name}" if label == result else f"👎 Wrong, {name}"
        else:
            name = name.capitalize()
        if column.button(name, key=f"{key}_{label}"):
            with st.spinner("Learning from your vote"):
                st.session_state["vote_notice"] = vote(message, label, language, result)
            st.rerun()


def show_vote_notice() -> None:
    if "vote_notice" in st.session_state:
        kind, text = st.session_state.pop("vote_notice")
        {"success": st.success, "warning": st.warning, "error": st.error}[kind](text)


def show_score(reviewer: Reviewer, language: str, result: Prediction) -> None:
    if result.chance is None:
        st.metric("Spam score", f"{result.score:.3f}")
        st.caption(
            f"Language: {language}. Spam if the score is at least {result.threshold:.3f}. "
            "Each language has its own scale."
        )
        return
    st.metric("Chance of spam", f"{result.chance:.0%}")
    st.caption(
        f"Language: {language}. {describe_cutoffs(reviewer.models[code_of(language)])} "
        "The chance is an estimate for old messages like those the model was trained on."
    )


def show_message(reviewer: Reviewer, message: str, choice: str, key: str | None) -> None:
    """Show the result and its reasons, then ask for a vote unless key is None."""
    language, result = reviewer.explain(message, choice)
    if result.label == "unreadable":
        st.info("Unreadable: no words in this message could be read by the model.")
    else:
        show_result(reviewer, language, result)
    if key is not None:
        ask_for_vote(message, language, result.label, key)


def show_result(reviewer: Reviewer, language: str, result: Prediction) -> None:
    if result.label == "unsure":
        leaning = "spam" if result.score >= result.threshold else "not spam"
        st.warning(f"Unsure: check this one yourself. It leans towards {leaning}.")
    elif result.label == "spam":
        st.error("Spam")
    else:
        st.success("Ham (not spam)")
    show_score(reviewer, language, result)
    show_notices({language})
    st.subheader("Words that influenced the score")
    st.caption("Compare the words with each other: they do not add up to the score above.")
    words = pd.DataFrame(result.words[:TOP_WORDS], columns=["word", "contribution"])
    words["contribution"] = words["contribution"].round(3)
    words["pushes towards"] = ["spam" if value > 0 else "ham" for value in words["contribution"]]
    st.dataframe(words, hide_index=True)


def choose_messages() -> list[str] | None:
    file = st.file_uploader(
        "Upload messages",
        type=["txt", "csv"],
        help="A .txt file with one message per line, or a .csv file with a message column.",
    )
    if file is None:
        return None
    is_csv = file.name.lower().endswith(".csv")
    has_header = st.checkbox("The first row contains column names", value=True) if is_csv else False
    try:
        table = read_table(file.name, file.getvalue(), has_header)
    except ValueError as error:
        st.error(str(error))
        return None
    column = suggest_column(table)
    if len(table.columns) > 1:
        names = table.columns.tolist()
        column = st.selectbox("Column with the messages", names, index=names.index(column))
    return table[column].tolist()


def show_file(source: tuple, messages: list[str], choice: str, can_vote: bool) -> None:
    results = cached_review(source, messages, choice)
    counts = results["result"].value_counts()
    for column, name in zip(st.columns(len(RESULTS)), RESULTS, strict=True):
        column.metric(name.capitalize(), f"{counts.get(name, 0):,}")
    st.caption(RESULT_HELP)
    show_notices(set(results["language"]))
    shown = st.selectbox("Show", ["all", *RESULTS])
    visible = results if shown == "all" else results[results["result"] == shown]
    # The key changes with the content, so an old selection cannot point at a new row.
    content = zlib.crc32(repr((source, messages, choice, shown)).encode("utf-8", "surrogatepass"))
    table = st.dataframe(
        visible.round(DECIMALS),
        hide_index=True,
        column_order=["message", "language", "result", "chance", "score"],
        placeholder="",
        column_config={"chance": st.column_config.NumberColumn(format="percent")},
        key=f"results_{content}",
        on_select="rerun",
        selection_mode="single-row",
    )
    st.download_button(
        "Download all results (CSV)",
        results_csv(results.round(DECIMALS)),
        "sms_review.csv",
        "text/csv",
    )
    selected = table["selection"]["rows"]
    if not selected:
        st.caption("Select a row in the table to see why it got its result.")
        return
    message = visible["message"].iloc[selected[0]]
    st.divider()
    st.text(message)
    if message.strip():
        key = f"file_{content}" if can_vote else None
        show_message(cached_reviewer(*source), message, choice, key)


def save_changes(votes: pd.DataFrame, edited: pd.DataFrame) -> tuple[str, str]:
    """Store the edited votes, then let the affected models learn again."""
    kept = edited[~edited["delete"]].drop(columns="delete")
    changed = edited["delete"] | (edited["label"] != votes["label"])
    try:
        replace_votes(config.LABELLED_FILE, kept)
    except (OSError, ValueError) as error:
        return "error", f"The changes could not be saved. {error}"
    try:
        for code in {code_of(name) for name in votes.loc[changed, "language"]}:
            refit(code)
    except OSError as error:
        return "warning", (
            "Your changes are saved, but the app could not learn again, so it still uses "
            f"the old votes. If data is missing, run python -m smsspam.prepare. {error}"
        )
    return "success", f"Changes saved: {int(changed.sum()):,}. The app has learnt again."


def show_votes() -> None:
    try:
        votes = load_votes(config.LABELLED_FILE)
    except (OSError, ValueError) as error:
        st.error(f"Your votes could not be read. Is the file open elsewhere? {error}")
        return
    if votes.empty:
        st.info("There are no votes yet. Vote under any result to teach the app.")
        return
    st.dataframe(count_votes(votes), hide_index=True)
    st.caption(
        "To test the app on Algerian messages, do not vote on them: it would learn from them. "
        "See docs/collecting_messages.md."
    )
    version = config.LABELLED_FILE.stat().st_mtime_ns
    with st.form(f"votes_form_{version}", border=False):
        edited = st.data_editor(
            votes.assign(delete=False),
            hide_index=True,
            disabled=["text", "model_result", "language"],
            column_config={
                "label": st.column_config.SelectboxColumn(
                    "your vote (ham = not spam)", options=["spam", "ham"], required=True
                ),
                "model_result": "app said",
            },
            key=f"votes_{version}",
        )
        saved = st.form_submit_button("Save changes")
    if saved:
        with st.spinner("Learning again"):
            st.session_state["vote_notice"] = save_changes(votes, edited)
        st.rerun()


def main(online: bool = False) -> None:
    st.title("SMS spam classifier")
    if online:
        st.info(ONLINE_NOTICE)
    version = () if online else personal_version()
    # Always present, even when empty: tabs that move on the page jump back to the first one.
    with st.container():
        use_votes = bool(version) and st.checkbox(
            "Use what the app learnt from my votes", value=True
        )
    source = (str(config.MODELS_DIR), str(config.PERSONAL_DIR) if use_votes else None, version)
    try:
        reviewer = cached_reviewer(*source)
    except FileNotFoundError as error:
        st.error(str(error))
        return
    with st.container():
        show_vote_notice()
    choice = CHOICES[st.selectbox("Language", list(CHOICES))]
    names = ["One message", "Upload a file"]
    one, many, *mine = st.tabs(names if online else [*names, "My votes"])
    with one:
        message = st.text_area("Paste a message")
        if message.strip():
            show_message(reviewer, message, choice, key=None if online else "one")
    with many:
        messages = choose_messages()
        if messages is not None:
            show_file(source, messages, choice, can_vote=not online)
    if not online:
        with mine[0]:
            show_votes()


if __name__ == "__main__":
    main()
