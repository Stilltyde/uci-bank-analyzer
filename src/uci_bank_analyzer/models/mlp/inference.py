from torch import nn
import torch
import pandas as pd

@torch.no_grad()
def predict_mlp(model : nn.Module, X: pd.DataFrame):
    model.eval()

    X_tensor = torch.tensor(X.to_numpy(dtype="float32"))

    logits = model(X_tensor)

    distribution = torch.sigmoid(logits)
    distrib = distribution.squeeze(1)

    return distrib.cpu().numpy()