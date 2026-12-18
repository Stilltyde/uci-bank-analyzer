from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import pandas as pd

from uci_bank_analyzer.data_types import Features, Split
from uci_bank_analyzer.evaluation import get_probabilities
from uci_bank_analyzer.models.catboost import train_catboost
from uci_bank_analyzer.models.dummy import train_dummy_classifier
from uci_bank_analyzer.models.logistic_regression import train_logistic_regression
from uci_bank_analyzer.models.mlp import train_mlp


class Classifier(Protocol):
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class TrainedModel:
    model: Classifier
    feature_type: Literal["native", "processed"]

    def predict_proba(self, X: Features) -> np.ndarray:
        return get_probabilities(self.model, getattr(X, self.feature_type))


def train_models(train: Split, val: Split) -> dict[str, TrainedModel]:
    X_train = train.X.processed
    dummy = train_dummy_classifier(X_train, train.y)
    logistic = train_logistic_regression(X_train, train.y)
    balanced = train_logistic_regression(X_train, train.y, class_weight="balanced")
    mlp, _ = train_mlp(
        X_train, train.y, val.X.processed, val.y,
        input_dim=X_train.shape[1], epochs=20,
    )
    catboost_processed = train_catboost(
        X_train, train.y, val.X.processed, val.y,
        cat_features=[],
    )
    catboost_native = train_catboost(
        train.X.native, train.y, val.X.native, val.y,
        cat_features=train.X.native.select_dtypes(exclude="number").columns.tolist(),
    )

    return {
        "dummy": TrainedModel(dummy, "processed"),
        "logistic_regression": TrainedModel(logistic, "processed"),
        "balanced_logistic_regression": TrainedModel(balanced, "processed"),
        "mlp": TrainedModel(mlp, "processed"),
        "catboost_processed": TrainedModel(catboost_processed, "processed"),
        "catboost_native": TrainedModel(catboost_native, "native"),
    }
