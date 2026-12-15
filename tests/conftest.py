import pytest   
from uci_bank_analyzer.data_import import import_data_and_split
import numpy as np
import torch

from uci_bank_analyzer.data_processing import data_pipeline
from uci_bank_analyzer.models.dummy import train_dummy_classifier
from uci_bank_analyzer.models.linear_regression import train_logistic_regression
from uci_bank_analyzer.models.mlp.mlp import train_model
from uci_bank_analyzer.models.mlp import predict_mlp


@pytest.fixture(scope="session")
def validation_predictions():
    np.random.seed(42)
    torch.manual_seed(42)

    X_train, X_val, _, y_train, y_val, _ = data_pipeline(
        "data/bank.csv"
    )

    models = {
        "dummy": train_dummy_classifier(X_train, y_train),

        "logistic_regression": train_logistic_regression(
            X_train, y_train, None
        ),

        "balanced_logistic_regression": train_logistic_regression(
            X_train, y_train, "balanced"
        )
    }

    predictions = {}

    for name, model in models.items():
        predictions[name] = model.predict_proba(X_val)[:, 1]

    mlp, _ = train_model(
        X_train,
        y_train,
        X_val,
        y_val,
        input_dim=X_train.shape[1],
        epochs=50,
        batch_size=64,
        lr=0.001,
        patience=5,
        balanced=True
    )

    predictions["balanced_mlp"] = np.asarray(
        predict_mlp(mlp, X_val)
    ).reshape(-1)

    return y_val, predictions

@pytest.fixture(scope="session")
def dataset():
    return import_data_and_split()

