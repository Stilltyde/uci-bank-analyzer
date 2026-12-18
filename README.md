# UCI Bank Analyzer

This project implements binary classification for banks marketing.

The bank has a client base. Obviously, when the new offer for clients arrive they want to call and recommend it to people, who are most likely to agree on promotion conditions.

System i am building does exactly that, it can reliably predict whether or not particular person likely to agree on promotion based on person's parameters and history in this bank.

The main goal is to increase the conversion rate per call while reaching as many potential customers as possible.

## Dataset and preprocessing

The project uses the [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing).

`data_pipeline()` splits the rows into stratified training (70%), validation
(15%) and test (15%) sets. Each split stores one binary target `y` and two
feature frames with matching row indices.

Both feature frames exclude `duration` because call length is unknown before
the call. The pipeline also sets `had_previous_contact` from `pdays` before
replacing the sentinel -1 with 0.

- `X.native` keeps the original categories and numeric scales. CatBoost Native
  receives the names of all nine categorical columns.
- `X.processed` contains scaled numeric features and encoded categories.
  The dummy classifier, both logistic regression models, MLP and CatBoost
  Processed use this frame. Scalers and the one-hot encoder are fitted on
  training rows only.

```python
from uci_bank_analyzer.data_processing import data_pipeline
from uci_bank_analyzer.models.training import train_models
from uci_bank_analyzer.validation import validate_splits

data = data_pipeline()
validate_splits(data)
models = train_models(data.train, data.val)
scores = models["logistic_regression"].predict_proba(data.val.X)
```

Each trained model selects its own feature frame and returns one probability
per row for the positive class.

## Models

The project compares several classification models:

- Dummy Classifier as a baseline.
- Logistic Regression.
- Logistic Regression with balanced class weights.
- Multilayer Perceptron implemented with PyTorch.
- CatBoost Processed with fully numeric inputs.
- CatBoost Native with built-in categorical feature handling.

Both CatBoost models use the same hyperparameters. Training stops after
50 consecutive iterations without improvement in validation log loss or
after 1,000 iterations, whichever comes first.

## Validation results

For this table, each model's threshold was selected on the validation split
of `bank-full.csv` to maximize recall while keeping precision at or above 25%.
The command-line evaluation uses a fixed threshold of `0.1066` for all models,
so its precision and recall can differ from the values below.

| Model | Precision | Recall | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.2532 | 0.6222 | 0.7536 | 0.3753 |
| Balanced Logistic Regression | 0.2521 | 0.6360 | 0.7534 | 0.3706 |
| MLP | 0.2522 | 0.7217 | 0.7917 | 0.4315 |
| CatBoost Processed | 0.2512 | 0.7645 | 0.8109 | 0.4739 |
| CatBoost Native | 0.2527 | 0.7657 | 0.8105 | 0.4714 |

With the default project settings and `random_seed=42`, CatBoost Native
identified 608 of the 794 subscribers in the validation set. CatBoost
Processed identified 607. The selected thresholds were approximately
`0.08337` and `0.08626`, respectively.

## CI and Tests

I use pytest to check data integrity, preprocessing, dataset splitting, inference, metric calculations and model quality.
GitHub Actions runs the tests and creates a small .md model evaluation results in the workflow summary.

## Running locally

Install dependencies:

`uv sync`

Train and evaluate models:

`uv run uci-bank-analyzer`

Run tests:

`uv run pytest -v`

## Tech stack

Python, PyTorch, scikit-learn, CatBoost, Pandas, NumPy, pytest, GitHub Actions, uv.

## To be continued

- Hyperparameter optimization with Optuna.
- Model-specific classification thresholds.
- Interactive model comparison dashboard with Streamlit and Plotly.
