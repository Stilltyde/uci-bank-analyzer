import numpy as np
import pytest

from uci_bank_analyzer.evaluation import evaluate_predictions


def test_perfect_predictions():
    y = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = evaluate_predictions(
        y, y_proba, threshold=0.5
    )

    assert all(value == 1.0 for value in metrics.values())


def test_metrics_correctness():
    y = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.6, 0.4, 0.9])

    metrics = evaluate_predictions(
        y, y_proba, threshold=0.5
    )

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["average_precision"] == pytest.approx(5 / 6)


def test_no_positive_predictions():
    y = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.4])

    metrics = evaluate_predictions(
        y, y_proba, threshold=0.5
    )

    assert metrics["precision"] == 0
    assert metrics["recall"] == 0
    assert metrics["f1"] == 0


def test_threshold_effect():
    y = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.6, 0.4, 0.9])

    low = evaluate_predictions(y, y_proba, threshold=0.3)
    high = evaluate_predictions(y, y_proba, threshold=0.7)

    assert low["recall"] > high["recall"]
    assert low["precision"] < high["precision"]

    assert low["roc_auc"] == high["roc_auc"]
    assert low["average_precision"] == high["average_precision"]


def test_threshold_boundary():
    y = np.array([0, 1])
    y_proba = np.array([0.4, 0.5])

    metrics = evaluate_predictions(y, y_proba, threshold=0.5)

    assert metrics["accuracy"] == 1.0