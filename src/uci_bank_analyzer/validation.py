from itertools import combinations

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype

from uci_bank_analyzer.data_types import Dataset, Split


def _validate_frame(X: pd.DataFrame, y: pd.Series) -> None:
    if X.empty or not X.columns.is_unique:
        raise ValueError("Expected a non-empty feature matrix with unique columns")
    if not X.index.equals(y.index):
        raise ValueError("X and y indices mismatch")
    if {"duration", "y"}.intersection(X.columns):
        raise ValueError("Features must exclude duration and y")
    if X.isna().any().any():
        raise ValueError("Missing feature values")
    numeric = X.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values")


def validate_split(split: Split) -> None:
    if not split.y.index.is_unique:
        raise ValueError("Duplicate sample indices")
    if not split.y.isin([0, 1]).all():
        raise ValueError("Target values must be 0 or 1")

    native, processed = split.X.native, split.X.processed
    _validate_frame(native, split.y)
    _validate_frame(processed, split.y)

    for name in native:
        if not (is_numeric_dtype(native[name]) or is_string_dtype(native[name])):
            raise ValueError(f"Unsupported native feature type for {name}")
    if not all(is_numeric_dtype(dtype) for dtype in processed.dtypes):
        raise ValueError("Processed features must be numeric")


def validate_splits(data: Dataset) -> None:
    splits = data.train, data.val, data.test
    for split in splits:
        validate_split(split)
        for name in ("native", "processed"):
            reference = getattr(data.train.X, name)
            frame = getattr(split.X, name)
            if not frame.columns.equals(reference.columns):
                raise ValueError(f"Different {name} columns across splits")

    for first, second in combinations(splits, 2):
        if not first.y.index.intersection(second.y.index).empty:
            raise ValueError("Overlapping indices across splits")
