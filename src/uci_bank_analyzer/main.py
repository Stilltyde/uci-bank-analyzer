import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split
from uci_bank_analyzer.data_processing import one_hot_encode, normalize, train_test_division, process_categorical_features
import matplotlib.pyplot as plt


def import_data_and_split(data_directory="data/bank.csv"):
    data = pd.read_csv(data_directory, sep=";")
    y = data["y"]
    X = data.drop("y", axis=1)

    y = y.replace("yes", 1).replace("no", 0)
    X_numerical, X_categorical = pd.DataFrame(), pd.DataFrame()

    for feature in X.columns:
        if is_numeric_dtype(X[feature]):
            X_numerical[feature] = X[feature]
        else:
            X_categorical[feature] = X[feature]

    return X_categorical, X_numerical, y




def merge_features(X_categorical : pd.DataFrame, X_numerical : pd.DataFrame):
    return X_categorical


def train_test_division(X_categorical : pd.DataFrame, X_numerical : pd.DataFrame, y : pd.DataFrame):
    X_cat_train, x_cat_temp, X_num_train, X_num_temp, y_train, y_temp = train_test_split(
        X_categorical, X_numerical, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    X_cat_val, X_cat_test, X_num_val, X_num_test, y_val, y_test = train_test_split(
        x_cat_temp, X_num_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp
    )


    return X_cat_train, X_cat_val, X_cat_test, \
           X_num_train, X_num_val, X_num_test, \
           y_train, y_val, y_test


def main():
    X_categorical, X_numerical, y = import_data_and_split()

    X_numerical = one_hot_encode(X_numerical)
    X_categorical = process_categorical_features(X_categorical)

    X_cat_train, X_cat_val, X_cat_test, \
    X_num_train, X_num_val, X_num_test, \
    y_train, y_val, y_test = train_test_division(X_categorical, X_numerical, y)




    X_num_train, X_num_val, X_num_test = normalize(X_num_train, X_num_val, X_num_test)


    import matplotlib.pyplot as plt

    X_num_train[
        ["campaign", "previous", "pdays", "day"]
    ].hist(bins=30, figsize=(12, 8))

    plt.tight_layout()
    plt.show()

    print(X_num_train.value_counts())
