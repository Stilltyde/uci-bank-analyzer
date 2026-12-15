from uci_bank_analyzer.data_processing import data_pipeline
from uci_bank_analyzer.validation import validate_splits
from uci_bank_analyzer.models.dummy import train_dummy_classifier
from uci_bank_analyzer.evaluation import evaluate_model, evaluate_predictions, save_predictions
from uci_bank_analyzer.models.linear_regression import train_logistic_regression
from uci_bank_analyzer.visualization import plot_model_curves,plot_learning_curves
from uci_bank_analyzer.models.mlp.mlp import train_mlp

import numpy as np


def train_models(X_train, y_train, X_val, y_val):
    models = {
            "dummy":train_dummy_classifier(
                X_train, y_train
            ),
    
            "logistic_regression":train_logistic_regression(
                X_train, y_train, None
            ),
    
            "balanced_logistic_regression": train_logistic_regression(
                X_train, y_train, "balanced"
            ),
    
            "mlp":train_mlp(
                X_train, y_train, X_val, y_val, input_dim=X_train.shape[1], epochs=20
            )[0]
        }
    return models

def main():
    X_train, X_val, X_test, \
    y_train, y_val, y_test = data_pipeline("data/bank.csv")

    validate_splits(X_train, X_val, X_test, y_train, y_val, y_test)

    models = train_models(X_train, y_train, X_val, y_val)


    for name, model in models.items():
        y_proba = np.asarray(model.predict_proba(X_val))

        if y_proba.ndim == 2:
            y_proba = y_proba[:, 1]

        print(name, type(model).__name__, y_proba.shape)

        metrics = evaluate_predictions(y_val, y_proba)
        save_predictions(name, y_val, y_proba)

        print(f"\n=== {name} ===")

        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
    








