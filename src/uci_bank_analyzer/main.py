from uci_bank_analyzer.data_processing import data_pipeline
from uci_bank_analyzer.evaluation import evaluate_predictions, get_probabilities, save_predictions
from uci_bank_analyzer.models.training import train_models
from uci_bank_analyzer.validation import validate_splits


def main():
    data = data_pipeline()
    validate_splits(data)
    models = train_models(data.train, data.val)

    for name, model in models.items():
        y_proba = get_probabilities(model, data.val.X.processed)
        metrics = evaluate_predictions(data.val.y, y_proba)
        save_predictions(name, data.val.y, y_proba)

        print(f"\n=== {name} ===")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
