from itertools import combinations

import pytest

from uci_bank_analyzer.data_processing import train_test_division


@pytest.fixture(scope="module")
def splits(raw_data):
    return train_test_division(*raw_data)


def test_split_no_overlap(splits):
    for (_, first), (_, second) in combinations(splits, 2):
        assert first.index.intersection(second.index).empty


def test_no_samples_lost(raw_data, splits):
    _, y = raw_data
    assert sum(len(target) for _, target in splits) == len(y)
    assert set().union(*(target.index for _, target in splits)) == set(y.index)


def test_split_ratios(raw_data, splits):
    _, y = raw_data
    for (_, target), ratio in zip(splits, (0.70, 0.15, 0.15), strict=True):
        assert len(target) / len(y) == pytest.approx(ratio, abs=0.01)


def test_stratification(raw_data, splits):
    _, y = raw_data
    for _, target in splits:
        assert set(target.unique()) == {0, 1}
        assert target.mean() == pytest.approx(y.mean(), abs=0.02)


def test_split_index_alignment(splits):
    for X, y in splits:
        assert X.index.equals(y.index)


def test_unique_indices(splits):
    for X, y in splits:
        assert X.index.is_unique
        assert y.index.is_unique
