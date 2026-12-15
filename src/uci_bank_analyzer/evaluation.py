import numpy as np
import pandas as pd
import os
from sklearn.metrics import fbeta_score

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)   

from sklearn.metrics import precision_recall_curve
from pathlib import Path


def save_predictions(model_name, y, y_proba, split="validation"):
    directory = Path("artifacts") / model_name
    directory.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame({
        "sample_id": y.index,
        "y_true": np.asarray(y),
        "y_proba": np.asarray(y_proba).reshape(-1)
    })

    predictions.to_csv(
        directory / f"{split}_predictions.csv",
        index=False
    )

def evaluate_predictions(y, y_proba,
    threshold: float = 0.1066) -> dict[str, float]:

    y = np.asarray(y)
    y_proba = np.asarray(y_proba)

    y_pred = (y_proba >= threshold).astype(int)

    metrics = {}
    metrics["accuracy"] = accuracy_score(y, y_pred)
    metrics["precision"] = precision_score(y, y_pred, zero_division=0)
    metrics["recall"] = recall_score(y, y_pred, zero_division=0)
    metrics["f1"] = f1_score(y, y_pred, zero_division=0)
    metrics["roc_auc"] = roc_auc_score(y, y_proba)
    metrics["average_precision"] = average_precision_score(y, y_proba)
    metrics["f_beta"] = fbeta_score(y, y_pred, beta=2, zero_division=0)

    return metrics


def get_probabilities(model, X) -> np.ndarray:
    y_proba = np.asarray(model.predict_proba(X))

    if y_proba.ndim == 2 and y_proba.shape[1] == 2:
        return y_proba[:, 1]

    if y_proba.ndim == 1:
        return y_proba

    raise ValueError(
        f"Unexpected probability shape: {y_proba.shape}"
    )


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
            "f1":f1_score(y, y_pred, zero_division=0),
            "f1_beta":fbeta_score(y, y_pred, beta=2, zero_division=0)
        }

        results.append(metrics)
    return pd.DataFrame(results)


def evaluate_model(model, X, y, threshold : float = 0.5) -> dict[str : float]:
    y_proba = model.predict_proba(X)[: , 1]
    return evaluate_predictions(y, y_proba, threshold)


def find_recall_threshold(
    y,
    y_proba,
    min_precision: float = 0.25
):
    precision, recall, thresholds = precision_recall_curve(
        y, y_proba
    )

    results = pd.DataFrame({
        "threshold": thresholds,
        "precision": precision[:-1],
        "recall": recall[:-1]
    })

    candidates = results[
        results["precision"] >= min_precision
    ]

    if candidates.empty:
        raise ValueError("No suitable threshold found")

    return candidates.sort_values(
        ["recall", "precision"],
        ascending=False
    ).iloc[0]



def publish_metrics(metrics: dict):
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")

    if summary_path is None:
        return

    columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "f1_beta"
    ]

    lines = [
        "## Model Validation Report",
        "",
        "| Model | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns)
    ]

    for name, scores in metrics.items():
        values = " | ".join(
            f"{scores[column]:.4f}"
            for column in columns
        )

        lines.append(f"| {name} | {values} |")

    with Path(summary_path).open("a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")