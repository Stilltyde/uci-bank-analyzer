import pytest
from uci_bank_analyzer.evaluation import publish_metrics
from uci_bank_analyzer.evaluation import evaluate_predictions


MODELS = [
    "logistic_regression",
    "balanced_logistic_regression",
    "mlp",
    "catboost_processed",
    "catboost_native",
]


@pytest.fixture(scope="session")
def validation_metrics(validation_predictions):
    y_val, predictions = validation_predictions

    metrics = {
        name: evaluate_predictions(y_val, y_proba)
        for name, y_proba in predictions.items()
    }

    publish_metrics(metrics)

    return metrics


@pytest.mark.parametrize("model_name", MODELS)
def test_above_dummy_baseline(validation_metrics, model_name):
    actual = validation_metrics[model_name]["average_precision"]
    baseline = validation_metrics["dummy"]["average_precision"]

    assert actual > baseline, (
        f"{model_name}: AP={actual:.4f}, "
        f"Dummy AP={baseline:.4f}"
    )


@pytest.mark.parametrize("model_name", MODELS)
def test_roc_auc_above_random(validation_metrics, model_name):
    roc_auc = validation_metrics[model_name]["roc_auc"]

    assert roc_auc > 0.5, (
        f"{model_name}: ROC-AUC={roc_auc:.4f}"
    )


@pytest.mark.parametrize("model_name", MODELS)
def test_average_precision_above_prevalence(
    validation_predictions, validation_metrics, model_name
):
    y_val, _ = validation_predictions

    ap = validation_metrics[model_name]["average_precision"]
    prevalence = y_val.mean()

    assert ap > prevalence, (
        f"{model_name}: AP={ap:.4f}, "
        f"Prevalence={prevalence:.4f}"
    )
