from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Features:
    native: pd.DataFrame
    processed: pd.DataFrame


@dataclass(frozen=True)
class Split:
    X: Features
    y: pd.Series


@dataclass(frozen=True)
class Dataset:
    train: Split
    val: Split
    test: Split
