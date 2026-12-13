import pandas as pd

from sklearn.dummy import DummyClassifier



def train_dummy_classifier(X_train : pd.DataFrame, y_train : pd.Series) -> DummyClassifier:
    model = DummyClassifier(strategy="prior")
    model.fit(X_train, y_train)
    
    return model


