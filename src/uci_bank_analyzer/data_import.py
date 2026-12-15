from pandas.api.types import is_numeric_dtype
from uci_bank_analyzer.data_processing import one_hot_encode
import pandas as pd



def import_data(data_directory : str) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(data_directory, sep=";")
    y = data["y"]
    X = data.drop("y", axis=1)

    y = y.replace("yes", 1).replace("no", 0).astype(int)

    return X, y

def split_cat_num(X : pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_numerical = X.select_dtypes(include="number")
    X_categorical = X.select_dtypes(exclude="number")

    return X_categorical, X_numerical



def import_data_and_split(data_directory="data/bank.csv") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    X, y = import_data(data_directory)

    return *split_cat_num(X), y


