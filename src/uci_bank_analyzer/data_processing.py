import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder

from uci_bank_analyzer.data_import import import_data_and_split

SCALERS = {
    "robust":RobustScaler,
    "standart":StandardScaler
}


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



def encode_previous_contact(X_numerical : pd.DataFrame, feature="pdays", value=-1, new_name="had_previous_contact"):
    X_numerical = X_numerical.drop("duration", axis=1)

    mask = X_numerical[feature] != value
    X_numerical[new_name] = mask.astype(int)
    X_numerical[feature] = X_numerical[feature].replace(value, 0).astype(int)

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




def cyclical_encode(feature, feature_values, X_train, X_val, X_test):
    mapping = {
        feature: i for i, feature in enumerate(feature_values) 
    }

    for df in (X_train, X_val, X_test):
        feature_num = df[feature].map(mapping)

        df[f"{feature}_sin"] = np.sin(2 * np.pi * feature_num / len(feature_values))
        df[f"{feature}_cos"] = np.cos(2 * np.pi * feature_num / len(feature_values))

        df.drop(columns=feature, inplace=True)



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

    for df in (X_train, X_val, X_test):
        feature_num = df[feature].map(mapping)

        df[f"{feature}_sin"] = np.sin(2 * np.pi * feature_num / len(feature_values))
        df[f"{feature}_cos"] = np.cos(2 * np.pi * feature_num / len(feature_values))

        df.drop(columns=feature, inplace=True)
    





def process_numerical_features(X_num_train : pd.DataFrame, X_num_val : pd.DataFrame, X_num_test : pd.DataFrame):
    scaler_transform("standart", "age",X_num_train, X_num_val, X_num_test)
    scaler_transform("robust","balance" ,X_num_train, X_num_val, X_num_test)

    log1p_transform("previous" ,X_num_train, X_num_val, X_num_test)
    log1p_transform("campaign" ,X_num_train, X_num_val, X_num_test)
    log1p_transform("pdays" ,X_num_train, X_num_val, X_num_test)


    scaler_transform("standart", "previous", X_num_train, X_num_val, X_num_test)
    scaler_transform("standart", "campaign", X_num_train, X_num_val, X_num_test)
    scaler_transform("standart", "day", X_num_train, X_num_val, X_num_test)
    scaler_transform("standart", "pdays", X_num_train, X_num_val, X_num_test)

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

    cyclical_encode("month",months, X_cat_train, X_cat_val, X_cat_test)

    return X_cat_train, X_cat_val, X_cat_test




def merge_features(X_cat_train, X_cat_val, X_cat_test, X_num_train, X_num_val, X_num_test):
    numerical = (X_num_train, X_num_val, X_num_test)
    categorical = (X_cat_train, X_cat_val, X_cat_test)

    results = []

    for num, cat in zip(numerical, categorical):
        assert num.index.equals(cat.index)
        results.append(pd.concat([num, cat], axis=1))

    return results




def data_pipeline(path : str):
    X_categorical, X_numerical, y = import_data_and_split(path)
    
    X_numerical = encode_previous_contact(X_numerical)

    X_cat_train, X_cat_val, X_cat_test, \
    X_num_train, X_num_val, X_num_test, \
    y_train, y_val, y_test = train_test_division(X_categorical, X_numerical, y)

    X_num_train, X_num_val, X_num_test = process_numerical_features(X_num_train, X_num_val, X_num_test)
    X_cat_train, X_cat_val, X_cat_test = process_categorical_features(X_cat_train, X_cat_val, X_cat_test)

    X_train, X_val, X_test = merge_features(X_cat_train, X_cat_val, X_cat_test, X_num_train, X_num_val, X_num_test)

    return X_train, X_val, X_test, y_train, y_val, y_test