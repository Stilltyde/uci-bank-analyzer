import pytest
import numpy as np
import torch

from uci_bank_analyzer.data_import import import_data
from uci_bank_analyzer.data_processing import data_pipeline
from uci_bank_analyzer.models.training import train_models
from uci_bank_analyzer.evaluation import get_probabilities


@pytest.fixture(scope="session")
def raw_data():
    return import_data()


@pytest.fixture(scope="session")
def validation_predictions():
    np.random.seed(42)
    torch.manual_seed(42)

    X_train, X_val, _, y_train, y_val, _ = data_pipeline(
        "data/bank.csv"
    )

    models = train_models(X_train, y_train, X_val, y_val)

    predictions = {
        name: get_probabilities(model, X_val)
        for name, model in models.items()
    }

    return y_val, predictions
