from uci_bank_analyzer.models.dummy import train_dummy_classifier
from uci_bank_analyzer.models.logistic_regression import train_logistic_regression
from uci_bank_analyzer.models.mlp import train_mlp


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

            # "catboost no preprocessing":(
            # X_train, y_train, X_val, y_val
            # )


            # "catboost with preprocessing":(
            # X_train, y_train, X_val, y_val
            # )


            # catboost must implement predict_proba(X)
        }
    return models