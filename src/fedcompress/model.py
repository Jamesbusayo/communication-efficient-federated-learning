import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import DataLoader


class CNN(nn.Module):
    """No stateful buffers, so the parameter vector is the complete model state."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Flatten(), nn.Linear(32*7*7, 32), nn.ReLU(), nn.Linear(32, 10))
    def forward(self, x):
        return self.net(x)


def vector(model):
    return parameters_to_vector(model.parameters()).detach().cpu().numpy().copy()


def load_vector(model, values, device):
    values = torch.from_numpy(np.asarray(values, dtype=np.float32).copy()).to(device)
    if values.numel() != sum(p.numel() for p in model.parameters()):
        raise ValueError("Model vector size mismatch")
    with torch.no_grad():
        vector_to_parameters(values, model.parameters())


def evaluate(model, dataset, cfg):
    model.eval()
    loss, correct, total = 0., 0, 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for x, y in DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False):
            x, y = x.to(cfg.device), y.to(cfg.device)
            pred = model(x)
            loss += criterion(pred, y).item()
            correct += (pred.argmax(1) == y).sum().item()
            total += y.numel()
    return {"accuracy": correct/total, "loss": loss/total}
