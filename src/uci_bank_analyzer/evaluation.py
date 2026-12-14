import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)   

from sklearn.utils.multiclass import type_of_target


def evaluate_predictions(y, y_proba,
    threshold: float = 0.5) -> dict[str, float]:

    y_pred = (y_proba >= threshold).astype(int)

    metrics = {}
    metrics["accuracy"] = accuracy_score(y, y_pred)
    metrics["precision"] = precision_score(y, y_pred, zero_division=0)
    metrics["recall"] = recall_score(y, y_pred, zero_division=0)
    metrics["f1"] = f1_score(y, y_pred, zero_division=0)
    metrics["roc_auc"] = roc_auc_score(y, y_proba)
    metrics["average_precision"] = average_precision_score(y, y_proba)

    return metrics



def evaluate_threshold(model, X, y):
    y_proba = model.predict_proba(X)[:, 1]
    thresholds = np.linspace(0.05, 0.95, 19)

    results = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        metrics = {
            "threshold": threshold,
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall":recall_score(y, y_pred, zero_division=0),
            "f1":f1_score(y, y_pred, zero_division=0)
        }

        results.append(metrics)
    return pd.DataFrame(results)


def evaluate_model(model, X, y, threshold : float = 0.5) -> dict[str : float]:
    y_proba = model.predict_proba(X)[: , 1]
    return evaluate_predictions(y, y_proba, threshold)