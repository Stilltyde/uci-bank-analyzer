import pandas as pd


def import_data(data_directory: str = "data/bank-full.csv") -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(data_directory, sep=";")
    y = data.pop("y").map({"yes": 1, "no": 0}).astype(int)
    return data, y
