import numpy as np
import torch
import torch.nn.functional as F

from .bayesian_model import LastLayerLaplace


def _entropy(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return -(p * (p + eps).log()).sum(dim=-1)


def im_loss(logits: torch.Tensor, weights: torch.Tensor = None, gamma: float = 0.5):

    probs = F.softmax(logits, dim=-1)
    per_sample_ent = _entropy(probs)
    if weights is None:
        weights = torch.ones_like(per_sample_ent)
    ent_term = (weights * per_sample_ent).mean()
    p_hat = probs.mean(dim=0)
    div_term = -_entropy(p_hat)
    loss = (1 - gamma) * ent_term + gamma * div_term
    return loss, ent_term.detach(), div_term.detach()


def adapt_target(model, laplace: LastLayerLaplace, X_target: torch.Tensor,
                 weight_mode: str = "uncertainty", gamma: float = 0.5, temperature: float = 0.4,
                 lr: float = 1e-2, steps: int = 300, M: int = 100, seed: int = 0) -> dict:

    assert weight_mode in ("none", "uncertainty")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    for p in model.h.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(model.g.parameters(), lr=lr)

    history = {"loss": [], "ent": [], "div": [], "mean_weight": []}
    for _ in range(steps):
        opt.zero_grad()
        logits = model(X_target) / temperature
        if weight_mode == "uncertainty":
            with torch.no_grad():
                phi = model.features(X_target).cpu().numpy()
                phi_aug = np.concatenate([phi, np.ones((phi.shape[0], 1))], axis=1)

                pred = laplace.predictive(phi_aug, M=M, rng=rng)

                weights = torch.exp(-torch.from_numpy(pred["total"]).float()).to(logits.device)
        else:
            weights = None
        loss, ent, div = im_loss(logits, weights=weights, gamma=gamma)
        loss.backward()
        opt.step()
        history["loss"].append(loss.item())
        history["ent"].append(ent.item())
        history["div"].append(div.item())
        history["mean_weight"].append(1.0 if weights is None else weights.mean().item())

    for p in model.h.parameters():
        p.requires_grad_(True)
    return history
