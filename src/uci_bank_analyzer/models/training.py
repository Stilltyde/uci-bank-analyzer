from uci_bank_analyzer.data_types import Split
from uci_bank_analyzer.models.dummy import train_dummy_classifier
from uci_bank_analyzer.models.logistic_regression import train_logistic_regression
from uci_bank_analyzer.models.mlp import train_mlp


def train_models(train: Split, val: Split):
    X_train = train.X.processed
    mlp, _ = train_mlp(
        X_train, train.y, val.X.processed, val.y,
        input_dim=X_train.shape[1], epochs=20,
    )
    return {
        "dummy": train_dummy_classifier(X_train, train.y),
        "logistic_regression": train_logistic_regression(X_train, train.y),
        "balanced_logistic_regression": train_logistic_regression(
            X_train, train.y, class_weight="balanced"
        ),
        "mlp": mlp,
    }
