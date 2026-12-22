"""Rule-based baseline. The majority-class baseline is sklearn's DummyClassifier."""

import re

import numpy as np

from smsspam.features import model_texts

# From training counts: in at least 25 spam messages and at least 80% of the
# messages containing the word are spam. The single letter "p" is left out.
KEYWORDS = ("txt", "mobile", "www", "uk", "win", "service", "claim")


class KeywordRule:
    """Score a message by the number of distinct keywords; spam if at least one."""

    threshold = 1

    def decision_function(self, texts) -> np.ndarray:
        words = (set(re.findall(r"[a-z]+", text.lower())) for text in model_texts(texts))
        return np.array([len(found.intersection(KEYWORDS)) for found in words])
