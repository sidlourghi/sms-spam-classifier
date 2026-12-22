"""Remove exact and near-duplicate messages before splitting."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from smsspam.clean import dedup_key


def vectorise(keys: list[str]) -> sparse.csr_matrix:
    """Unit-length character n-gram counts; no statistics learnt from the corpus."""
    vectoriser = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), use_idf=False)
    return vectoriser.fit_transform([f" {key} " for key in keys]).tocsr()


def deduplicate(data: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (kept rows, removal log). The first occurrence is always kept."""
    keys = data["text"].map(dedup_key)
    exact = _match_identical(data, data["text"], "exact")
    rest = data[~data["id"].isin(exact["id"])]
    normalised = _match_identical(rest, keys[rest.index], "normalised")
    rest = rest[~rest["id"].isin(normalised["id"])]
    fuzzy = _match_similar(rest, keys[rest.index], threshold)
    removed = pd.concat([exact, normalised, fuzzy], ignore_index=True)
    return data[~data["id"].isin(removed["id"])], removed


def _match_identical(data: pd.DataFrame, keys: pd.Series, stage: str) -> pd.DataFrame:
    first_id = data.groupby(keys, sort=False)["id"].transform("first")
    repeated = data["id"] != first_id
    return pd.DataFrame(
        {"id": data.loc[repeated, "id"], "kept_id": first_id[repeated], "stage": stage,
         "similarity": 1.0}
    )


def _match_similar(data: pd.DataFrame, keys: pd.Series, threshold: float) -> pd.DataFrame:
    """Drop a message only if it is close to a message that is itself kept.

    This avoids chaining, where A~B and B~C would discard C although C is
    not similar to A.
    """
    vectors = vectorise(keys.tolist())
    similarity = (vectors @ vectors.T).tocsr()
    ids = data["id"].to_numpy()
    is_kept = np.ones(len(ids), dtype=bool)
    removed = []
    for row in range(len(ids)):
        start, end = similarity.indptr[row], similarity.indptr[row + 1]
        others, scores = similarity.indices[start:end], similarity.data[start:end]
        match = (others < row) & (scores >= threshold)
        match[match] = is_kept[others[match]]
        if match.any():
            best = np.argmax(np.where(match, scores, -1.0))
            is_kept[row] = False
            removed.append((ids[row], ids[others[best]], "fuzzy", float(scores[best])))
    return pd.DataFrame(removed, columns=["id", "kept_id", "stage", "similarity"])
