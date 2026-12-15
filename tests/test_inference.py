import numpy as np
import pytest


MODELS = [
    "dummy",
    "logistic_regression",
    "balanced_logistic_regression",
    "mlp",
    # catboost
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