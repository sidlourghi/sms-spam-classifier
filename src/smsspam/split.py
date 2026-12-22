"""Stratified 70/15/15 train, validation and test split."""

import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(data: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    train, rest = train_test_split(
        data, test_size=0.30, stratify=data["label"], random_state=seed
    )
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=seed)
    return {"train": train, "val": val, "test": test}
