from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from uci_bank_analyzer.data_import import import_data
from uci_bank_analyzer.data_processing import data_pipeline, prepare_features, process_features
from uci_bank_analyzer.validation import validate_split, validate_splits


@pytest.fixture(scope="module")
def data():
    return data_pipeline("data/bank.csv")


def test_both_views_use_the_same_samples(data):
    validate_splits(data)
    X, y = import_data("data/bank.csv")
    expected = prepare_features(X)

    for split in (data.train, data.val, data.test):
        pd.testing.assert_series_equal(split.y, y.loc[split.y.index])
        pd.testing.assert_frame_equal(split.X.native, expected.loc[split.y.index])
        assert split.X.processed.index.equals(split.y.index)
        assert "job" in split.X.native
        assert "job" not in split.X.processed
        assert "duration" not in split.X.processed
        assert "y" not in split.X.processed
        assert split.X.native["had_previous_contact"].equals(
            split.X.processed["had_previous_contact"]
        )


def test_processing_uses_only_training_statistics_and_categories(data):
    train = data.train.X.native
    val = data.val.X.native.assign(job="unseen", age=100)
    _, processed, _ = process_features(train, val, data.test.X.native)
    expected_age = (100 - train.age.mean()) / train.age.std(ddof=0)
    np.testing.assert_allclose(processed.age, expected_age)
    assert processed.filter(regex="^job_").eq(0).all().all()
    assert processed.columns.equals(data.train.X.processed.columns)


@pytest.mark.parametrize("view", ["native", "processed"])
def test_rejects_misaligned_rows(data, view):
    X = data.val.X
    shuffled = getattr(X, view).iloc[::-1]
    with pytest.raises(ValueError, match="indices mismatch"):
        validate_split(replace(data.val, X=replace(X, **{view: shuffled})))


@pytest.mark.parametrize("view", ["native", "processed"])
def test_rejects_infinite_values(data, view):
    X = data.val.X
    invalid = getattr(X, view).assign(age=np.inf)
    with pytest.raises(ValueError, match="Non-finite"):
        validate_split(replace(data.val, X=replace(X, **{view: invalid})))


@pytest.mark.parametrize("view", ["native", "processed"])
def test_rejects_different_columns(data, view):
    X = data.val.X
    missing = getattr(X, view).drop(columns="age")
    val = replace(data.val, X=replace(X, **{view: missing}))
    with pytest.raises(ValueError, match=f"Different {view} columns"):
        validate_splits(replace(data, val=val))


def test_rejects_strings_in_processed_data(data):
    X = data.train.X
    invalid = replace(X, processed=X.processed.assign(job=X.native.job))
    with pytest.raises(ValueError, match="must be numeric"):
        validate_split(replace(data.train, X=invalid))


def test_rejects_overlapping_splits(data):
    with pytest.raises(ValueError, match="Overlapping"):
        validate_splits(replace(data, test=data.val))
