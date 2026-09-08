from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class SmallCNN32(nn.Module):

    def __init__(self, n_classes: int = 10, feature_dim: int = 128):
        super().__init__()
        self.g = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16x16x16
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32x8x8
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, feature_dim), nn.ReLU(),
        )
        self.h = nn.Linear(feature_dim, n_classes)
        self.feature_dim = feature_dim

    def features(self, x):
        return self.g(x)

    def forward(self, x):
        return self.h(self.features(x))



from .bayesian_model import LastLayerLaplace  # noqa: E402


def load_svhn_source(models_dir: Path, device: str = "cpu") -> dict:

    ckpt = torch.load(models_dir / "model.pt", map_location="cpu", weights_only=False)
    lap_data = np.load(models_dir / "svhn_laplace.npz")
    mean, std = ckpt["source_mean"], ckpt["source_std"]

    model = SmallCNN32(n_classes=ckpt["n_classes"], feature_dim=ckpt["feature_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    laplace = LastLayerLaplace(theta_map=lap_data["theta_map"], cov=lap_data["cov"],
                               K=int(lap_data["K"]), Dp=int(lap_data["Dp"]))

    M_fixed = None
    mc_conv_path = models_dir / "mc_convergence.npz"
    if mc_conv_path.exists():
        M_fixed = int(np.load(mc_conv_path)["M_FIXED"])

    return dict(model=model, laplace=laplace, mean=mean, std=std, ckpt=ckpt, M_fixed=M_fixed)


def evaluate(model: nn.Module, loader) -> tuple:

    model.eval()
    criterion = nn.CrossEntropyLoss()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for X_b, y_b in loader:
            logits = model(X_b)
            loss_sum += criterion(logits, y_b).item() * X_b.shape[0]
            correct += (logits.argmax(dim=1) == y_b).sum().item()
            total += X_b.shape[0]
    return correct / total, loss_sum / total
