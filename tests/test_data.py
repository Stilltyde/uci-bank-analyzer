import pandas as pd

from uci_bank_analyzer.data_processing import prepare_features


def test_binary_target(raw_data):
    _, y = raw_data
    assert set(y.unique()) == {0, 1}


def test_index_alignment(raw_data):
    X, y = raw_data
    assert X.index.equals(y.index)


def test_target_no_missing(raw_data):
    _, y = raw_data
    assert not y.isna().any()


def test_no_target_leakage(raw_data):
    X, _ = raw_data
    assert "y" not in X


def test_prepare_features_preserves_input():
    raw = pd.DataFrame({"duration": [20, 45, 70], "pdays": [-1, 0, 23]})
    original = raw.copy()
    X = prepare_features(raw)

    assert "duration" not in X
    assert X["pdays"].tolist() == [0, 0, 23]
    assert X["had_previous_contact"].tolist() == [0, 1, 1]
    pd.testing.assert_frame_equal(raw, original)
