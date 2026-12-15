import pandas as pd
import torch

from torch import nn

from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from copy import deepcopy


import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

class MLP(nn.Module):
    def __init__(self, input_dim : int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64,256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512,64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x)


    @torch.no_grad()
    def predict_proba(model : nn.Module, X: pd.DataFrame):
        model.eval()

        X_tensor = torch.tensor(X.to_numpy(dtype="float32"))

        logits = model(X_tensor)

        return torch.sigmoid(logits).squeeze(1).cpu().numpy()


    



class EarlyStopping:
    def __init__(self, patience: int = 5):
        self.patience = patience
        self.counter = 0

        self.best_loss = float("inf")
        self.best_weights = None
        self.best_epoch = 0

    def step(
        self,
        model: nn.Module,
        val_loss: float,
        epoch: int
    ) -> bool:

        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_weights = deepcopy(model.state_dict())
            self.best_epoch = epoch

            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience

    def restore(self, model: nn.Module) -> None:
        if self.best_weights is None:
            raise RuntimeError("No best weights recorded")

        model.load_state_dict(self.best_weights)


def create_dataloader(X : pd.DataFrame, y : pd.Series, 
                      batch_size=64, shuffle=False):
    tensor_X = torch.tensor(X.to_numpy(), dtype=torch.float32)
    tensor_y = torch.tensor(y.to_numpy(), dtype=torch.float32).reshape(-1, 1)

    dataset = TensorDataset(tensor_X, tensor_y)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    X_batch, y_batch = next(iter(loader))

    print(X_batch.shape)
    print(y_batch.shape)

    return loader



@torch.no_grad()
def validate_model(
    model: nn.Module,
    val_loader: DataLoader,
    loss_fn: nn.Module
) -> float:

    model.eval()
    total_loss = 0.0

    for X_batch, y_batch in val_loader:
        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)

        total_loss += loss.item() * X_batch.size(0)

    return total_loss / len(val_loader.dataset)



def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer
) -> float:

    model.train()
    total_loss = 0.0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()

        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

    return total_loss / len(train_loader.dataset)


def create_loss_fn(
    y_train,
    balanced: bool = False,
    device: str = "cpu"
) -> nn.BCEWithLogitsLoss:

    if not balanced:
        return nn.BCEWithLogitsLoss()

    n_positive = (y_train == 1).sum()
    n_negative = (y_train == 0).sum()

    if n_positive == 0 or n_negative == 0:
        raise ValueError("Both classes must be present in y_train")

    pos_weight = torch.tensor(
        [n_negative / n_positive],
        dtype=torch.float32,
        device=device
    )

    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)



def train_mlp( X_train, y_train,
                X_val, y_val,
                input_dim: int, epochs: int = 50,
                batch_size: int = 64, lr: float = 0.001, 
                patience: int = 5) -> tuple[MLP, dict]:

    train_loader = create_dataloader(
        X_train, y_train, batch_size, True
    )
    val_loader = create_dataloader(
        X_val, y_val, batch_size, False
    )
    
    model = MLP(input_dim)

    loss_fn = create_loss_fn(y_train)
    optimizer = Adam(model.parameters(), lr=lr)

    early_stopping = EarlyStopping(patience)

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, loss_fn, optimizer
        )

        val_loss = validate_model(
            model, val_loader, loss_fn
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch [{epoch:02d}/{epochs}] | "
            f"Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f}"
        )

        if early_stopping.step(model, val_loss, epoch):
            print(f"Early stopping at epoch {epoch}")
            break

    early_stopping.restore(model)
    model.eval()

    print(f"Best epoch: {early_stopping.best_epoch}")
    print(f"Best val loss: {early_stopping.best_loss:.4f}")

    return model, history




