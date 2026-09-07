from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .laplace_core import softmax, weight_space_hessian


# ======================================================================
# Feature extractor g (torch) + testa h
# ======================================================================

class SmallCNN(nn.Module):

    def __init__(self, n_classes: int = 10, feature_dim: int = 128):
        super().__init__()
        self.g = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16x14x14
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32x7x7
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, feature_dim), nn.ReLU(),
        )
        self.h = nn.Linear(feature_dim, n_classes)
        self.feature_dim = feature_dim

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.g(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.h(self.features(x))


class MLPClassifier(nn.Module):

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, feature_dim: int = 64):
        super().__init__()
        self.g = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, feature_dim), nn.ReLU(),
        )
        self.h = nn.Linear(feature_dim, n_classes)
        self.feature_dim = feature_dim

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.g(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.h(self.features(x))


def train_map(model, loader, epochs: int = 3, lr: float = 1e-3,
              weight_decay: float = 1e-3, device: str = "cpu", log_every: int = 200) -> float:

    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_train = len(loader.dataset)
    for ep in range(epochs):
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            if log_every and i % log_every == 0:
                print(f"  epoch {ep+1}/{epochs}  batch {i:4d}  loss={loss.item():.4f}")
    return weight_decay * n_train


@torch.no_grad()
def extract(model: SmallCNN, loader, device: str = "cpu"):

    model.to(device).eval()
    Phi, Y, L = [], [], []
    for x, y in loader:
        z = model.features(x.to(device))
        Phi.append(z.cpu().numpy())
        L.append(model.h(z).cpu().numpy())
        Y.append(np.asarray(y))
    return np.concatenate(Phi), np.concatenate(Y), np.concatenate(L)


def head_weights(model: SmallCNN) -> np.ndarray:

    W = model.h.weight.detach().cpu().numpy()      # (K, D)
    b = model.h.bias.detach().cpu().numpy()[:, None]  # (K, 1)
    return np.concatenate([W, b], axis=1)


def augment(Phi: np.ndarray) -> np.ndarray:
    """Aggiunge la colonna di 1 alle feature (per assorbire il bias nella testa)."""
    return np.concatenate([Phi, np.ones((Phi.shape[0], 1))], axis=1)


# ======================================================================
# Last-layer Laplace — weight_space_hessian from notebook 1
# ======================================================================

@dataclass
class LastLayerLaplace:
    theta_map: np.ndarray   
    cov: np.ndarray         
    K: int
    Dp: int                 

    @staticmethod
    def fit(W_aug: np.ndarray, Phi_aug: np.ndarray, tau_prior: float) -> "LastLayerLaplace":
        K, Dp = W_aug.shape
        H = weight_space_hessian(Phi_aug, W_aug, tau=tau_prior)   # (K*Dp, K*Dp)
        cov = np.linalg.inv(H)
        cov = 0.5 * (cov + cov.T)     # simmetrizza contro il rumore di inversione
        return LastLayerLaplace(theta_map=W_aug.reshape(-1), cov=cov, K=K, Dp=Dp)

    def sample_heads(self, M: int, rng: np.random.Generator) -> np.ndarray:

        L = getattr(self, "_chol", None)
        if L is None:
            L = np.linalg.cholesky(self.cov)
            self._chol = L
        eps = rng.standard_normal((M, self.K * self.Dp))
        return self.theta_map[None, :] + eps @ L.T

    def predictive(self, Phi_aug: np.ndarray, M: int = 200,
                   rng: np.random.Generator = None, device: str = None) -> dict:

        if rng is None:
            rng = np.random.default_rng(0)

        thetas = self.sample_heads(M, rng).reshape(M, self.K, self.Dp)  # (M,K,Dp)
        if resolve_predictive_device(device) == "cuda":
            return _predictive_cuda(thetas, Phi_aug)

        logits = np.einsum("mkd,nd->mnk", thetas, Phi_aug, optimize=True)  # (M,N,K)
        probs_m = softmax(logits)                                      # (M,N,K)
        p_mean = probs_m.mean(axis=0)                                  # (N,K)
        total = _entropy(p_mean)                                       # (N,)
        aleatoric = _entropy(probs_m).mean(axis=0)                     # (N,)
        epistemic = total - aleatoric
        return dict(probs=p_mean, total=total, aleatoric=aleatoric, epistemic=epistemic)

    def predictive_batched(self, Phi_aug: np.ndarray, M: int = 200,
                           rng: np.random.Generator = None, batch_size: int = None,
                           target_bytes: int = 300_000_000, device: str = None) -> dict:

        if rng is None:
            rng = np.random.default_rng(0)
        N = Phi_aug.shape[0]
        if batch_size is None:

            batch_size = max(1, int(target_bytes / (M * self.K * 8)))
        probs_parts, total_parts, ale_parts, epi_parts = [], [], [], []
        for start in range(0, N, batch_size):
            chunk = self.predictive(Phi_aug[start:start + batch_size], M=M, rng=rng,
                                    device=device)
            probs_parts.append(chunk["probs"])
            total_parts.append(chunk["total"])
            ale_parts.append(chunk["aleatoric"])
            epi_parts.append(chunk["epistemic"])
        return dict(probs=np.concatenate(probs_parts), total=np.concatenate(total_parts),
                    aleatoric=np.concatenate(ale_parts), epistemic=np.concatenate(epi_parts))


def _entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Entropia di Shannon lungo l'ultimo asse (nats)."""
    return -(p * np.log(p + eps)).sum(axis=-1)

_STAT_SHORT = {"epistemic": "epi", "aleatoric": "ale", "total": "total"}


def mc_convergence_sweep(laplace: "LastLayerLaplace", Phi_aug_eval: dict, M_values,
                         eval_domains: list = None, rng_seed: int = 123, batched: bool = True,
                         stats=("total", "aleatoric", "epistemic")) -> dict:

    if eval_domains is None:
        eval_domains = list(Phi_aug_eval.keys())
    predict = laplace.predictive_batched if batched else laplace.predictive
    convergence = {f"{d}_{_STAT_SHORT[s]}": [] for d in eval_domains for s in stats}
    convergence["M"] = []
    for M in M_values:
        convergence["M"].append(M)
        for domain in eval_domains:
            rng = np.random.default_rng(rng_seed)
            pred = predict(Phi_aug_eval[domain], M=M, rng=rng)
            for s in stats:
                convergence[f"{domain}_{_STAT_SHORT[s]}"].append(pred[s].mean())
    return convergence


def select_M_fixed(convergence: dict, ref_epi: dict, eval_domains: list,
                   relative_threshold: float = 0.01, absolute_threshold_frac: float = 0.02,
                   stability_window: int = 3, M_reference: int = 5000) -> int:

    epi_max = max(list(ref_epi.values()) +
                 sum([convergence[f"{d}_epi"] for d in eval_domains], []))
    absolute_threshold = absolute_threshold_frac * epi_max

    def check_point(i):
        return all(abs(convergence[f"{d}_epi"][i] - ref_epi[d]) / ref_epi[d] < relative_threshold
                   and abs(convergence[f"{d}_epi"][i] - ref_epi[d]) < absolute_threshold
                   for d in eval_domains)

    point_ok = [check_point(i) for i in range(len(convergence["M"]))]
    for i, M in enumerate(convergence["M"]):
        if i + stability_window <= len(convergence["M"]) and all(point_ok[i:i + stability_window]):
            return M
    return M_reference


def fit_laplace_and_check_convergence(model, Phi_aug_train: np.ndarray, tau_prior: float,
                                      Phi_aug_eval: dict, eval_domains: list = None,
                                      M_values=(50, 100, 250, 500, 1000, 2000, 3000, 4000),
                                      M_reference: int = 5000, relative_threshold: float = 0.01,
                                      absolute_threshold_frac: float = 0.02, stability_window: int = 3,
                                      rng_seed: int = 123, batched: bool = False) -> tuple:

    if eval_domains is None:
        eval_domains = list(Phi_aug_eval.keys())
    W_aug = head_weights(model)
    laplace = LastLayerLaplace.fit(W_aug, Phi_aug_train, tau_prior=tau_prior)

    convergence = mc_convergence_sweep(laplace, Phi_aug_eval, M_values, eval_domains,
                                       rng_seed=rng_seed, batched=batched, stats=("epistemic",))
    ref_conv = mc_convergence_sweep(laplace, Phi_aug_eval, [M_reference], eval_domains,
                                    rng_seed=rng_seed, batched=batched, stats=("epistemic",))
    ref_epi = {d: ref_conv[f"{d}_epi"][0] for d in eval_domains}

    M_fixed = select_M_fixed(convergence, ref_epi, eval_domains, relative_threshold,
                             absolute_threshold_frac, stability_window, M_reference)
    return laplace, M_fixed


def predict_domain(model, laplace: "LastLayerLaplace", X, y, device: str = "cpu",
                   M: int = 200, seed: int = 456) -> tuple:

    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, y), batch_size=256)
    Phi, y_np, _ = extract(model, loader, device=device)
    Phi_aug = augment(Phi)
    rng = np.random.default_rng(seed)
    pred = laplace.predictive_batched(Phi_aug, M=M, rng=rng)
    return pred, y_np


_PREDICTIVE_DEVICE_CACHE = {}


def resolve_predictive_device(device: str = None) -> str:

    if device is None:
        if "auto" not in _PREDICTIVE_DEVICE_CACHE:
            _PREDICTIVE_DEVICE_CACHE["auto"] = "cuda" if torch.cuda.is_available() else "numpy"
        return _PREDICTIVE_DEVICE_CACHE["auto"]
    d = device.lower()
    if d in ("cpu", "numpy"):
        return "numpy"
    if d == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' richiesto ma CUDA non è disponibile")
        return "cuda"
    raise ValueError(f"device non supportato: {device!r} (usa None, 'cuda', 'cpu')")


@torch.no_grad()
def _predictive_cuda(thetas: np.ndarray, Phi_aug: np.ndarray,
                     chunk_bytes: int = 200_000_000, eps: float = 1e-12) -> dict:

    M, K, Dp = thetas.shape
    N = Phi_aug.shape[0]
    th = torch.as_tensor(np.ascontiguousarray(thetas), dtype=torch.float32, device="cuda")

    rows = max(1, int(chunk_bytes / (M * K * 4)))
    probs, total, ale = [], [], []
    for s in range(0, N, rows):
        phi = torch.as_tensor(np.ascontiguousarray(Phi_aug[s:s + rows]),
                              dtype=torch.float32, device="cuda")
        logits = torch.einsum("mkd,nd->mnk", th, phi)          # (M, chunk, K)
        p_m = torch.softmax(logits, dim=-1)
        p_mean = p_m.mean(dim=0)                                # (chunk, K)
        h_mean = -(p_mean * (p_mean + eps).log()).sum(-1)       # (chunk,)
        h_each = -(p_m * (p_m + eps).log()).sum(-1).mean(0)     # (chunk,)
        probs.append(p_mean.double().cpu().numpy())
        total.append(h_mean.double().cpu().numpy())
        ale.append(h_each.double().cpu().numpy())
        del logits, p_m, p_mean, h_mean, h_each, phi
    probs = np.concatenate(probs); total = np.concatenate(total); ale = np.concatenate(ale)
    return dict(probs=probs, total=total, aleatoric=ale, epistemic=total - ale)


# ======================================================================
# Validazione: posterior vera via MCMC (Metropolis-Hastings) — notebook 3
# ======================================================================

def _log_posterior(w_flat, Phi, y, K, tau):

    N, Dp = Phi.shape
    W = w_flat.reshape(K, Dp)
    logits = Phi @ W.T
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    ll = log_p[np.arange(N), y].sum()
    lp = -0.5 * tau * (w_flat @ w_flat)
    return ll + lp


def mcmc_posterior(Phi, y, K, tau, n_samples=4000, burn_in=1000, step=0.05,
                   rng=None):

    if rng is None:
        rng = np.random.default_rng(0)
    Dp = Phi.shape[1]
    dim = K * Dp
    w = np.zeros(dim)
    lp = _log_posterior(w, Phi, y, K, tau)
    out, accepted = [], 0
    total = n_samples + burn_in
    for t in range(total):
        w_prop = w + step * rng.standard_normal(dim)
        lp_prop = _log_posterior(w_prop, Phi, y, K, tau)
        if np.log(rng.random()) < lp_prop - lp:
            w, lp = w_prop, lp_prop
            accepted += 1
        if t >= burn_in:
            out.append(w.copy())
    return np.array(out), accepted / total


# ======================================================================
# Controllo eseguibile: `python -m code_v2.src.bayesian_model`
# ======================================================================

def demo():

    rng = np.random.default_rng(0)
    N, Dp, K = 300, 33, 4
    Phi = augment(rng.standard_normal((N, Dp - 1)))
    W = rng.standard_normal((K, Dp)) * 0.5
    lap = LastLayerLaplace.fit(W, Phi, tau_prior=1.0)

    out = lap.predictive(Phi, M=400, rng=np.random.default_rng(1), device="cpu")
    assert np.allclose(out["total"], out["aleatoric"] + out["epistemic"]), \
        "identità BALD violata"
    assert (out["epistemic"] > -1e-9).all(), "epistemica negativa"
    print(f"identità BALD e non-negatività: OK  (epistemica media {out['epistemic'].mean():.6f})")

    if not torch.cuda.is_available():
        print("CUDA assente: confronto fra backend saltato")
        return
    ref = lap.predictive(Phi, M=400, rng=np.random.default_rng(1), device="cpu")
    gpu = lap.predictive(Phi, M=400, rng=np.random.default_rng(1), device="cuda")
    for key in ("total", "aleatoric", "epistemic"):
        d = np.abs(ref[key] - gpu[key]).max()
        # Soglia larga rispetto all'errore osservato (~1e-6) ma tre ordini di
        # grandezza sotto l'1% relativo usato dai controlli di convergenza MC.
        assert d < 1e-4, f"{key}: numpy e CUDA divergono di {d:.2e}"
        print(f"numpy vs CUDA, {key:10s}: max |diff| = {d:.2e}")
    d_p = np.abs(ref["probs"] - gpu["probs"]).max()
    assert d_p < 1e-5, f"probs: numpy e CUDA divergono di {d_p:.2e}"
    print(f"numpy vs CUDA, {'probs':10s}: max |diff| = {d_p:.2e}")
    print(f"backend attivo di default: {resolve_predictive_device()}")


if __name__ == "__main__":
    demo()
