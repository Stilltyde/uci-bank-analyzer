import matplotlib.pyplot as plt 

from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay



def plot_model_curves(models : dict, X, y):
    fig, axes = plt.subplots(1, 2, figsize=(12,5))

    for name, model in models.items():
        RocCurveDisplay.from_estimator(
            model, X, y, ax=axes[0], name=name
        )

        PrecisionRecallDisplay.from_estimator(
            model, X, y, ax=axes[0], name=name
        )

    axes[0].plot([0,1],[1,0], "--")
    axes[1].axhline(y.mean(), linestyle="--")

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