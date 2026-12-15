import pytest
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler, RobustScaler
from uci_bank_analyzer.data_processing import process_numerical_features


@pytest.fixture
def numerical_splits():
    train = pd.DataFrame({
        "age": [20, 30, 40, 50],
        "balance": [-100, 200, 400, 5000],
        "previous": [0, 1, 2, 5],
        "campaign": [1, 2, 4, 10],
        "day": [1, 10, 20, 30],
        "pdays": [0, 10, 50, 100],
        "had_previous_contact": [0, 1, 1, 1]
    })

    val = pd.DataFrame({
        "age": [60, 70],
        "balance": [1000, 2000],
        "previous": [3, 10],
        "campaign": [5, 15],
        "day": [15, 25],
        "pdays": [30, 200],
        "had_previous_contact": [1, 1]
    }, index=[4, 5])

    test = pd.DataFrame({
        "age": [80, 90],
        "balance": [3000, 4000],
        "previous": [5, 20],
        "campaign": [10, 30],
        "day": [5, 28],
        "pdays": [0, 300],
        "had_previous_contact": [0, 1]
    }, index=[6, 7])

    return train, val, test


@pytest.fixture
def processed_splits(numerical_splits):
    return process_numerical_features(
        *(df.copy() for df in numerical_splits)
    )


def test_shape_preserved(numerical_splits, processed_splits):
    for original, processed in zip(numerical_splits, processed_splits):
        assert original.shape == processed.shape


def test_columns_preserved(numerical_splits, processed_splits):
    for original, processed in zip(numerical_splits, processed_splits):
        assert original.columns.equals(processed.columns)


def test_index_preserved(numerical_splits, processed_splits):
    for original, processed in zip(numerical_splits, processed_splits):
        assert original.index.equals(processed.index)


def test_no_missing_values(processed_splits):
    for df in processed_splits:
        assert not df.isna().any().any()


def test_no_infinite_values(processed_splits):
    for df in processed_splits:
        assert np.isfinite(df.to_numpy()).all()


def test_binary_feature_unchanged(numerical_splits, processed_splits):
    for original, processed in zip(numerical_splits, processed_splits):
        pd.testing.assert_series_equal(
            original["had_previous_contact"],
            processed["had_previous_contact"]
        )