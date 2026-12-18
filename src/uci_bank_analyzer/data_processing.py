import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder

from uci_bank_analyzer.data_import import import_data
from uci_bank_analyzer.data_types import Dataset, Features, Split

SCALERS = {
    "robust":RobustScaler,
    "standard":StandardScaler
}


def prepare_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.drop(columns="duration")
    X["had_previous_contact"] = X["pdays"].ne(-1).astype(int)
    X["pdays"] = X["pdays"].replace(-1, 0)
    return X


def train_test_division(X: pd.DataFrame, y: pd.Series):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def scaler_transform(scaler_type : str,feature : str, X_num_train, X_num_val, X_num_test):
    if scaler_type not in SCALERS:
        raise ValueError(f"Scaler named {scaler_type} not found")

    scaler = SCALERS[scaler_type]()
    scaler.fit(X_num_train[[feature]])
    
    for df in (X_num_train, X_num_val, X_num_test):
            df[[feature]] = scaler.transform(df[[feature]])

    return X_num_train, X_num_val, X_num_test



def log1p_transform(feature : str, X_num_train, X_num_val, X_num_test):
    for df in (X_num_train, X_num_val, X_num_test):
        df[[feature]] = np.log1p(df[[feature]])



def binary_encode(feature : str | list[str], X_cat_train, X_cat_val, X_cat_test):
    for df in (X_cat_train, X_cat_val, X_cat_test):
        df[feature] = df[feature].replace({
            "yes":1, 
            "no":0
        }).astype(int)


def ordinal_encode(feature : str, mapping, new_name, X_cat_train, X_cat_val, X_cat_test):
    for df in (X_cat_train, X_cat_val, X_cat_test):
        mask = df[feature] != "unknown"
        df[new_name] = mask.astype(int)

        df[feature] = df[feature].replace(mapping).astype(int)



def one_hot_encode(features : str | list[str], X_train, X_val, X_test):
    if isinstance(features, str):
        features = [features]

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    encoder.set_output(transform="pandas")

    encoder.fit(X_train[features])
    results = []
    for df in (X_train, X_val, X_test):
        encoded_df = encoder.transform(df[features])
        results.append(pd.concat([df.drop(features, axis=1), encoded_df], axis=1))

    return results



def cyclical_encode(feature, feature_values, X_train, X_val, X_test):
    mapping = {
        feature: i for i, feature in enumerate(feature_values) 
    }

    results = []

    for df in (X_train, X_val, X_test):
        feature_num = df[feature].map(mapping)

        df[f"{feature}_sin"] = np.sin(2 * np.pi * feature_num / len(feature_values))
        df[f"{feature}_cos"] = np.cos(2 * np.pi * feature_num / len(feature_values))

        results.append(df.drop(columns=feature))

    return results
    





def process_numerical_features(X_num_train : pd.DataFrame, X_num_val : pd.DataFrame, X_num_test : pd.DataFrame):
    scaler_transform("standard", "age",X_num_train, X_num_val, X_num_test)
    scaler_transform("robust","balance" ,X_num_train, X_num_val, X_num_test)

    log1p_transform("previous" ,X_num_train, X_num_val, X_num_test)
    log1p_transform("campaign" ,X_num_train, X_num_val, X_num_test)
    log1p_transform("pdays" ,X_num_train, X_num_val, X_num_test)


    scaler_transform("standard", "previous", X_num_train, X_num_val, X_num_test)
    scaler_transform("standard", "campaign", X_num_train, X_num_val, X_num_test)
    scaler_transform("standard", "day", X_num_train, X_num_val, X_num_test)
    scaler_transform("standard", "pdays", X_num_train, X_num_val, X_num_test)

    return X_num_train, X_num_val, X_num_test



def process_categorical_features(X_cat_train : pd.DataFrame, X_cat_val : pd.DataFrame, X_cat_test : pd.DataFrame):
    binary_encode(["housing", "loan", "default"], X_cat_train, X_cat_val, X_cat_test)

    mapping_education = {
        "primary":0,
        "secondary":1,
        "tertiary":2,
        "unknown":0
    }
    ordinal_encode("education", mapping_education, "education_known", X_cat_train, X_cat_val, X_cat_test)

    X_cat_train, X_cat_val, X_cat_test = one_hot_encode(["marital", "job", "contact", "poutcome"], X_cat_train, X_cat_val, X_cat_test)

    months = [
        "jan", "feb", "mar", "apr",
        "may", "jun", "jul", "aug",
        "sep", "oct", "nov", "dec"
    ]   

    X_cat_train, X_cat_val, X_cat_test = cyclical_encode("month",months, X_cat_train, X_cat_val, X_cat_test)

    return X_cat_train, X_cat_val, X_cat_test


def process_features(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame):
    frames = X_train, X_val, X_test
    numerical = process_numerical_features(
        *(X.select_dtypes(include="number").copy() for X in frames)
    )
    categorical = process_categorical_features(
        *(X.select_dtypes(exclude="number").copy() for X in frames)
    )
    return tuple(
        pd.concat([num, cat], axis=1)
        for num, cat in zip(numerical, categorical, strict=True)
    )


def data_pipeline(path: str = "data/bank-full.csv") -> Dataset:
    X, y = import_data(path)
    splits = train_test_division(prepare_features(X), y)
    processed = process_features(*(native for native, _ in splits))

    train, val, test = (
        Split(X=Features(native=native, processed=frame), y=target)
        for (native, target), frame in zip(splits, processed, strict=True)
    )
    return Dataset(train=train, val=val, test=test)
