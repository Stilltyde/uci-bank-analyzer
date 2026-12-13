from pandas.api.types import is_numeric_dtype
import pandas as pd

def import_data_and_split(data_directory="data/bank.csv"):
    data = pd.read_csv(data_directory, sep=";")
    y = data["y"]
    X = data.drop("y", axis=1)

    y = y.replace("yes", 1).replace("no", 0).astype(int)
    X_numerical, X_categorical = pd.DataFrame(), pd.DataFrame()

    for feature in X.columns:
        if is_numeric_dtype(X[feature]):
            X_numerical[feature] = X[feature]
        else:
            X_categorical[feature] = X[feature]

    return X_categorical, X_numerical, y


