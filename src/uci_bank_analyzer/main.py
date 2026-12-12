import pandas as pd
from pandas.api.types import is_numeric_dtype
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler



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


def one_hot_encode(X_numerical, feature="pdays", value=-1, new_name="had_previous_contact"):
    X_numerical = X_numerical.drop("duration", axis=1)

    mask = X_numerical[feature] != value
    X_numerical[new_name] = mask.astype(int)
    X_numerical[feature] = X_numerical[feature].replace(value, 0)

    return X_numerical


def process_numerical_features(X_numerical):
    X_numerical = one_hot_encode(X_numerical)


    return X_numerical


def process_categorical_features(X_categorical):
    return X_categorical



def merge_features(X_categorical, X_numerical):
    return X_categorical


def train_test_division(X_categorical, X_numerical, y):
    X_cat_train, x_cat_temp, X_num_train, X_num_temp, y_train, y_temp = train_test_split(
        X_categorical, X_numerical, y,
        test_size=0.3,
        random_state=42,
        stratify=True
    )

    X_cat_val, X_cat_test, X_num_val, X_num_test, y_val, y_test = train_test_split(
        x_cat_temp, X_num_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=True
    )


    return X_cat_train, X_cat_val, X_cat_test, \
           X_num_train, X_num_val, X_num_test, \
           y_train, y_val, y_test


def main():
    X_categorical, X_numerical, y = import_data_and_split()

    X_numerical = process_numerical_features(X_numerical)
    X_categorical = process_categorical_features(X_categorical)

    X_cat_train, X_cat_val, X_cat_test, \
    X_num_train, X_num_val, X_num_test, \
    y_train, y_val, y_test = train_test_division(X_categorical, X_numerical, y)
