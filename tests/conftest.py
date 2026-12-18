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

    data = data_pipeline("data/bank.csv")
    models = train_models(data.train, data.val)
    predictions = {
        name: get_probabilities(model, data.val.X.processed)
        for name, model in models.items()
    }
    return data.val.y, predictions
