from uci_bank_analyzer.data_processing import data_pipeline
from uci_bank_analyzer.validation import validate_splits
from uci_bank_analyzer.models.dummy import train_dummy_classifier
from uci_bank_analyzer.evaluation import evaluate_model
from uci_bank_analyzer.models.linear_regression import train_logistic_regression


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = data_pipeline("data/bank.csv")
    validate_splits(X_train, X_val, X_test, y_train, y_val, y_test)
    
    dummy_model = train_dummy_classifier(X_train, y_train)
    dummy_metrics = evaluate_model(dummy_model, X_val, y_val)

    print("===Dummy model===")
    for key, value in dummy_metrics.items():
        print(f"{key}: {value}")
    print("\n")
    

    logistic_model = train_logistic_regression(X_train, y_train, "balanced")
    logistic_metrics = evaluate_model(logistic_model, X_val, y_val)


    print("===Logistic regression===")
    for key, value in logistic_metrics.items():
            print(f"{key}: {value}")
    print('\n')







