import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

from uci_bank_analyzer.data_types import Split
from uci_bank_analyzer.models.training import TrainedModel


def plot_model_curves(models: dict[str, TrainedModel], split: Split) -> None:
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(12, 5))

    for name, model in models.items():
        scores = model.predict_proba(split.X)
        RocCurveDisplay.from_predictions(split.y, scores, ax=roc, name=name)
        PrecisionRecallDisplay.from_predictions(split.y, scores, ax=pr, name=name)

    roc.plot([0, 1], [0, 1], "--")
    pr.axhline(split.y.mean(), linestyle="--")
    fig.tight_layout()
    plt.show()


def plot_learning_curves(history: dict) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 5))

    plt.plot(epochs, history["train_loss"], label="Train")
    plt.plot(epochs, history["val_loss"], label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss")
    plt.title("MLP Learning Curves")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()
