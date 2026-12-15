from sklearn.linear_model import LogisticRegression
from pandas import DataFrame, Series

def train_logistic_regression(X : DataFrame, y: Series, class_weight: str | dict | None = None):
    model = LogisticRegression(
        max_iter=1000,
        class_weight=class_weight
    )
    model.fit(X,y)

    return model