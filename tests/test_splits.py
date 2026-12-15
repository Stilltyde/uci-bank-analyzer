import pytest
from itertools import combinations

from uci_bank_analyzer.data_processing import train_test_division


@pytest.fixture
def splits(dataset):
    X_cat, X_num, y = dataset

    return train_test_division(
        X_cat.copy(),
        X_num.copy(),
        y.copy()
    )


def test_split_no_overlap(splits):
    y_train, y_val, y_test = splits[6:9]

    indices = [
        set(y_train.index),
        set(y_val.index),
        set(y_test.index)
    ]

    for first, second in combinations(indices, 2):
        assert first.isdisjoint(second)


def test_no_samples_lost(dataset, splits):
    _, _, y = dataset
    y_train, y_val, y_test = splits[6:9]

    assert len(y_train) + len(y_val) + len(y_test) == len(y)

    assert (
        set(y_train.index)
        | set(y_val.index)
        | set(y_test.index)
    ) == set(y.index)


def test_split_ratios(dataset, splits):
    _, _, y = dataset
    y_train, y_val, y_test = splits[6:9]

    assert len(y_train) / len(y) == pytest.approx(0.70, abs=0.01)
    assert len(y_val) / len(y) == pytest.approx(0.15, abs=0.01)
    assert len(y_test) / len(y) == pytest.approx(0.15, abs=0.01)


def test_stratification(dataset, splits):
    _, _, y = dataset

    for target in splits[6:9]:
        assert set(target.unique()) == {0, 1}
        assert target.mean() == pytest.approx(y.mean(), abs=0.02)


def test_split_index_alignment(splits):
    for i in range(3):
        X_cat = splits[i]
        X_num = splits[i + 3]
        y = splits[i + 6]

        assert X_cat.index.equals(X_num.index)
        assert X_num.index.equals(y.index)


def test_unique_indices(splits):
    for data in splits:
        assert data.index.is_unique