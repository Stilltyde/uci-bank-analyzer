from uci_bank_analyzer.data_processing import data_pipeline
from uci_bank_analyzer.validation import validate_splits



def main():
    X_train, X_val, X_test, y_train, y_val, y_test = data_pipeline("data/bank.csv")
    validate_splits(X_train, X_val, X_test, y_train, y_val, y_test)

