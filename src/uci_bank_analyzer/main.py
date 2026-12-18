from uci_bank_analyzer.data_processing import data_pipeline
from uci_bank_analyzer.evaluation import evaluate_predictions, save_predictions
from uci_bank_analyzer.models.training import train_models
from uci_bank_analyzer.validation import validate_splits


def main():
    data = data_pipeline()
    validate_splits(data)
    models = train_models(data.train, data.val)

    for name, model in models.items():
        y_proba = model.predict_proba(data.val.X)
        metrics = evaluate_predictions(data.val.y, y_proba)
        save_predictions(name, data.val.y, y_proba)

        print(f"\n=== {name} ===")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
