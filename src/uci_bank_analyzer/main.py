from uci_bank_analyzer.data_processing import data_pipeline
from uci_bank_analyzer.validation import validate_splits
from uci_bank_analyzer.models.dummy import train_dummy_classifier
from uci_bank_analyzer.evaluation import evaluate_model, evaluate_threshold, evaluate_predictions
from uci_bank_analyzer.models.linear_regression import train_logistic_regression
from uci_bank_analyzer.visualization import plot_model_curves,plot_learning_curves
from uci_bank_analyzer.models.mlp.mlp import train_model
from uci_bank_analyzer.models.mlp.inference import predict_mlp


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = data_pipeline("data/bank.csv")
    validate_splits(X_train, X_val, X_test, y_train, y_val, y_test)

    models = {}
    
    dummy_model = train_dummy_classifier(X_train, y_train)
    dummy_metrics = evaluate_model(dummy_model, X_val, y_val)

    models["dummy"] = dummy_model

    print("===Dummy model===")
    for key, value in dummy_metrics.items():
        print(f"{key}: {value}")
    print("\n")


    logistic_regression = train_logistic_regression(X_train, y_train, None)
    LR_metrics = evaluate_model(logistic_regression, X_val, y_val)

    models["logistic_regression"] = logistic_regression


    print("===Logistic regression===")
    for key, value in LR_metrics.items():
            print(f"{key}: {value}")
    print('\n')


    balanced_LR = train_logistic_regression(X_train, y_train, "balanced")
    balanced_LR_metrics = evaluate_model(balanced_LR, X_val, y_val)

    models["balanced LR"] = balanced_LR


    print("===Logistic regression===")
    for key, value in balanced_LR_metrics.items():
            print(f"{key}: {value}")
    print('\n')

    model, history = train_model(
        X_train,
        y_train,
        X_val,
        y_val,
        input_dim=X_train.shape[1],
        epochs=50,
        batch_size=64,
        lr=0.001,
        patience=5, balanced=True
    )

    y_proba = predict_mlp(model, X_val)

    metrics = evaluate_predictions(y_val, y_proba)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")









