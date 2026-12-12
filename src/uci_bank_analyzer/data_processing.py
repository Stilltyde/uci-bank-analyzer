import pandas as pd
from pandas.api.types import is_numeric_dtype
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
import numpy as np

SCALERS = {
    "robust":RobustScaler,
    "standart":StandardScaler
}



def one_hot_encode(X_numerical, feature="pdays", value=-1, new_name="had_previous_contact"):
    X_numerical = X_numerical.drop("duration", axis=1)

    mask = X_numerical[feature] != value
    X_numerical[new_name] = mask.astype(int)
    X_numerical[feature] = X_numerical[feature].replace(value, 0)

    return X_numerical


def scaler_transform(scaler_type : str,feature : str, X_num_train, X_num_val, X_num_test):
    if scaler_type not in SCALERS:
        raise ValueError(f"Scaler named {scaler_type} not found")

    scaler = SCALERS[scaler_type]()
    scaler.fit_transform(X_num_train[[feature]])
    
    for df in (X_num_train, X_num_val, X_num_test):
            df[[feature]] = scaler.transform(df[[feature]])

    return X_num_train, X_num_val, X_num_test

def log1p_transform(feature : str, X_num_train, X_num_val, X_num_test):
    for df in (X_num_train, X_num_val, X_num_test):
        df[[feature]] = np.log1p(df[[feature]])
    





def normalize(X_num_train : pd.DataFrame, X_num_val : pd.DataFrame, X_num_test : pd.DataFrame):
    scaler_transform("standart", "age",X_num_train, X_num_val, X_num_test)
    scaler_transform("robust","balance" ,X_num_train, X_num_val, X_num_test)

    log1p_transform("previous" ,X_num_train, X_num_val, X_num_test)
    log1p_transform("campaign" ,X_num_train, X_num_val, X_num_test)


    scaler_transform("standart", "previous", X_num_train, X_num_val, X_num_test)
    scaler_transform("standart", "campaign", X_num_train, X_num_val, X_num_test)

    return X_num_train, X_num_val, X_num_test



def process_categorical_features(X_categorical : pd.DataFrame):
    return X_categorical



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