"""Remove exact and near-duplicate messages before splitting."""

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from smsspam.clean import dedup_key

# Similarities are computed in blocks of rows: all pairs at once would not fit
# in memory for the Arabic data.
BLOCK_ROWS = 500


def vectorise(keys: list[str]) -> sparse.csr_matrix:
    """Unit-length character n-gram counts; no statistics learnt from the corpus."""
    vectoriser = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), use_idf=False)
    return vectoriser.fit_transform([f" {key} " for key in keys]).tocsr()


def closest(vectors: sparse.csr_matrix, reference: sparse.csr_matrix) -> np.ndarray:
    """Highest similarity of each row to any reference row."""
    blocks = [
        (vectors[start : start + BLOCK_ROWS] @ reference.T).max(axis=1).toarray().ravel()
        for start in range(0, vectors.shape[0], BLOCK_ROWS)
    ]
    return np.concatenate(blocks)


def best_similarity(
    texts: Iterable[str], reference: Iterable[str], key: Callable[[str], str] = dedup_key
) -> np.ndarray:
    """Similarity of each text to its closest reference message."""
    reference_keys = [key(text) for text in reference]
    vectors = vectorise(reference_keys + [key(text) for text in texts])
    size = len(reference_keys)
    return closest(vectors[size:], vectors[:size])


def deduplicate(
    data: pd.DataFrame, threshold: float, key: Callable[[str], str] = dedup_key
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (kept rows, removal log). The first occurrence is always kept."""
    keys = data["text"].map(key)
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
        {
            "id": data.loc[repeated, "id"],
            "kept_id": first_id[repeated],
            "stage": stage,
            "similarity": 1.0,
        }
    )


def _match_similar(data: pd.DataFrame, keys: pd.Series, threshold: float) -> pd.DataFrame:
    """Drop a message only if it is close to a message that is itself kept.

    This avoids chaining, where A~B and B~C would discard C although C is
    not similar to A.
    """
    vectors = vectorise(keys.tolist())
    ids = data["id"].to_numpy()
    is_kept = np.ones(len(ids), dtype=bool)
    removed = []
    for row in range(len(ids)):
        offset = row % BLOCK_ROWS
        if offset == 0:
            similarity = (vectors[row : row + BLOCK_ROWS] @ vectors.T).tocsr()
        start, end = similarity.indptr[offset], similarity.indptr[offset + 1]
        others, scores = similarity.indices[start:end], similarity.data[start:end]
        match = (others < row) & (scores >= threshold)
        match[match] = is_kept[others[match]]
        if match.any():
            best = np.argmax(np.where(match, scores, -1.0))
            is_kept[row] = False
            removed.append((ids[row], ids[others[best]], "fuzzy", float(scores[best])))
    return pd.DataFrame(removed, columns=["id", "kept_id", "stage", "similarity"])
