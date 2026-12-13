import pandas as pd
import numpy as np
from itertools import combinations

from pandas.api.types import is_numeric_dtype

def validate_dataset(X : pd.DataFrame, y : pd.Series) -> None:

    assert not X.empty, "Dataset is empty"
    assert X.columns.is_unique, "Duplicated columns detected inside X"
    assert not X.isna().any().any(), "Missing value detected inside X"

    for feature in X:
        assert is_numeric_dtype(X[feature]), \
        f"Feature {feature} is not numerical"

    assert X.index.equals(y.index), "X and y indices mismatch"
    assert y.isin([0,1]).all(), "Target values must be 0 or 1"
    assert np.isfinite(X.to_numpy(dtype=float)).all(), "Non-finite values detected in X"
    assert X.index.is_unique, "Duplicate indices in X"



def validate_splits(X_train : pd.DataFrame, X_val : pd.DataFrame, X_test : pd.DataFrame,
                    y_train : pd.Series, y_val : pd.Series, y_test : pd.Series) -> None:

    Xs = (X_train, X_val, X_test)
    ys = (y_train, y_val, y_test)
    for X, y in zip(Xs, ys):
        validate_dataset(X, y)

    for first, second in combinations(Xs, 2):
        assert first.index.intersection(second.index).empty, \
            "Overlapping indices detected"

        assert first.columns.equals(second.columns), \
            "Columns in splits don't match"

    
    