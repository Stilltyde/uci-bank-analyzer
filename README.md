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

- `X.native` keeps the original categories and numeric scales. The pipeline
  removes `duration` because call length is unknown before the call. It also
  sets `had_previous_contact` from `pdays` and replaces the sentinel -1 with 0.
- `X.processed` contains the numeric inputs used by the current models.
  Scalers and the one-hot encoder are fitted on training rows only.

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

## Validation results

The classification threshold is selected for each model to maximize recall while maintaining precision of at least 25%, but as MLP shows the best results in detecting clients it is chosen to be the main model. Therefore threshold is optimized to its liking and set to 0.1066, as price for losing a client is greater than for calling false one.

| Model | Precision | Recall | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.2532 | 0.6222 | 0.7536 | 0.3753 |
| Balanced Logistic Regression | 0.2521 | 0.6360 | 0.7534 | 0.3706 |
| MLP | 0.2522 | 0.7217 | 0.7917 | 0.4315 |

The MLP currently identifies 72.17% of potential deposit subscribers while maintaining 25.22% precision on the validation set. As recall stays the main business metric it is important to maximize it first, on par with, maybe f-beta score. In my implementation I use beta=2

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

Python, PyTorch, scikit-learn, Pandas, NumPy, pytest, GitHub Actions, uv.

## To be continued

- Optimizing MLP parameters with Optuna.
- CatBoost integration.
- Interactive model comparison dashboard with Streamlit and Plotly.
