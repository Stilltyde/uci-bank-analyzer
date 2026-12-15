from uci_bank_analyzer.data_processing import data_pipeline
from uci_bank_analyzer.validation import validate_splits
from uci_bank_analyzer.evaluation import evaluate_model, evaluate_predictions, save_predictions
from uci_bank_analyzer.evaluation import get_probabilities, find_recall_threshold
from uci_bank_analyzer.visualization import plot_model_curves,plot_learning_curves

from uci_bank_analyzer.models.training import train_models
import numpy as np



def main():
    X_train, X_val, X_test, \
    y_train, y_val, y_test = data_pipeline()

    validate_splits(X_train, X_val, X_test, y_train, y_val, y_test)

    models = train_models(X_train, y_train, X_val, y_val)


    for name, model in models.items():
        y_proba = get_probabilities(model, X_val)

        metrics = evaluate_predictions(y_val, y_proba)
        save_predictions(name, y_val, y_proba)

        print(f"\n=== {name} ===")

        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
    








