"""Local web page for trying the model.

Usage: streamlit run src/smsspam/app.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from smsspam import config
from smsspam.predict import load_model, predict

TOP_WORDS = 10


@st.cache_resource
def cached_model(path: str) -> dict:
    return load_model(Path(path))


def show(model: dict, message: str) -> None:
    result = predict(model, message)
    if result.label == "spam":
        st.error("Spam")
    else:
        st.success("Ham (not spam)")
    st.metric("Spam score", f"{result.score:.3f}")
    st.caption(
        f"Spam if the score is at least {result.threshold:.3f}. "
        "The score is a margin from the model, not a probability."
    )
    st.subheader("Words that influenced the score")
    words = pd.DataFrame(result.words[:TOP_WORDS], columns=["word", "contribution"])
    words["pushes towards"] = ["spam" if value > 0 else "ham" for value in words["contribution"]]
    st.dataframe(words, hide_index=True)


def main() -> None:
    st.title("SMS spam classifier")
    try:
        model = cached_model(str(config.MODEL_PATH))
    except FileNotFoundError as error:
        st.error(str(error))
        return
    message = st.text_area("Paste a message")
    if message.strip():
        show(model, message)


main()
