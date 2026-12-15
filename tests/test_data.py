def test_binary_target(dataset):
    X_cat, X_num, y = dataset
    assert set(y.unique()) == {0, 1}


def test_binary_target(dataset):
    _, _, y = dataset
    assert set(y.unique()) == {0, 1}


def test_data_length(dataset):
    X_cat, X_num, y = dataset
    assert len(X_cat) == len(X_num) == len(y)


def test_index_alignment(dataset):
    X_cat, X_num, y = dataset
    assert X_cat.index.equals(X_num.index)
    assert X_num.index.equals(y.index)


def test_target_no_missing(dataset):
    _, _, y = dataset

    assert not y.isna().any()


def test_feature_separation(dataset):
    X_cat, X_num, _ = dataset

    assert set(X_cat.columns).isdisjoint(X_num.columns)


def test_no_target_leakage(dataset):
    X_cat, X_num, _ = dataset

    assert "y" not in X_cat.columns
    assert "y" not in X_num.columns