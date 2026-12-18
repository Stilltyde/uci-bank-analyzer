import numpy as np
import pandas as pd
import pytest

from uci_bank_analyzer.data_types import Features
from uci_bank_analyzer.evaluation import evaluate_model, evaluate_threshold
from uci_bank_analyzer.models.training import TrainedModel


MODELS = [
    "dummy",
    "logistic_regression",
    "balanced_logistic_regression",
    "mlp",
    "catboost_processed",
    "catboost_native",
]


@pytest.mark.parametrize("model_name", MODELS)
def test_prediction_shape(validation_predictions, model_name):
    y_val, predictions = validation_predictions

    assert predictions[model_name].shape == (len(y_val),)


@pytest.mark.parametrize("model_name", MODELS)
def test_prediction_range(validation_predictions, model_name):
    _, predictions = validation_predictions
    y_proba = predictions[model_name]

    assert np.all((y_proba >= 0) & (y_proba <= 1))


@pytest.mark.parametrize("model_name", MODELS)
def test_prediction_finite(validation_predictions, model_name):
    _, predictions = validation_predictions

    assert np.isfinite(predictions[model_name]).all()


@pytest.mark.parametrize("view", ["native", "processed"])
def test_model_uses_its_training_features(view):
    X = Features(
        native=pd.DataFrame({"job": ["student", "admin."]}),
        processed=pd.DataFrame({"job_student": [1, 0]}),
    )

    class StubClassifier:
        def predict_proba(self, frame):
            assert frame is getattr(X, view)
            return np.array([[0.8, 0.2], [0.1, 0.9]])

    model = TrainedModel(StubClassifier(), view)
    np.testing.assert_array_equal(model.predict_proba(X), [0.2, 0.9])
    assert evaluate_model(model, X, [0, 1])["accuracy"] == 1
    assert evaluate_threshold(model, X, [0, 1])["f1"].max() == 1
