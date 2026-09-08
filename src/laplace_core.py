from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


# ======================================================================
# 1-D (Notebook 0)
# ======================================================================

def gaussian_pdf(z, mean: float, precision: float):
    z = np.asarray(z, dtype=float)
    return np.sqrt(precision / (2.0 * np.pi)) * np.exp(-0.5 * precision * (z - mean) ** 2)


def numeric_second_derivative(g, x: float, h: float = 1e-5) -> float:
    return (g(x + h) - 2.0 * g(x) + g(x - h)) / (h * h)


def find_mode_1d(log_f, z_init: float, bounds=(1e-8, 1e3)) -> float:
    res = minimize_scalar(lambda z: -log_f(z), bounds=bounds, method="bounded")
    if not res.success:
        raise RuntimeError(f"ricerca del modo fallita: {res.message}")
    return float(res.x)


@dataclass
class Laplace1D:
    mode: float          # z0
    precision: float     # A = -d²/dz² log f (z0)

    @property
    def variance(self) -> float:
        return 1.0 / self.precision

    def pdf(self, z):
        return gaussian_pdf(z, self.mode, self.precision)

    def log_normalizer(self, log_f_at_mode: float) -> float:
        return log_f_at_mode + 0.5 * np.log(2.0 * np.pi) - 0.5 * np.log(self.precision)


def fit_laplace_1d(log_f, z_init: float, bounds=(1e-8, 1e3), h: float = 1e-5) -> Laplace1D:
    z0 = find_mode_1d(log_f, z_init, bounds=bounds)
    A = -numeric_second_derivative(log_f, z0, h=h)
    if A <= 0:
        raise ValueError("A <= 0: not maximum.")
    return Laplace1D(mode=z0, precision=A)


# ======================================================================
# Multiclass / softmax (Notebook 1)
# ======================================================================

def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def cross_entropy_sum(w_flat: np.ndarray, Phi: np.ndarray, y: np.ndarray, K: int) -> float:

    N, D = Phi.shape
    W = w_flat.reshape(K, D)
    logits = Phi @ W.T                       # (N, K)
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(N), y].sum())


def softmax_hessian_block(p: np.ndarray) -> np.ndarray:

    p = np.asarray(p, dtype=float)
    return np.diag(p) - np.outer(p, p)


def weight_space_hessian(Phi: np.ndarray, W: np.ndarray, tau: float = 0.0) -> np.ndarray:

    N, D = Phi.shape
    K = W.shape[0]
    P = softmax(Phi @ W.T)                               # (N, K)

    H = np.zeros((K * D, K * D))
    for k in range(K):
        pk = P[:, k]
        for l in range(K):
            lam = pk * ((1.0 if k == l else 0.0) - P[:, l])     # (N,)
            H[k*D:(k+1)*D, l*D:(l+1)*D] = Phi.T @ (lam[:, None] * Phi)
    if tau:
        H = H + tau * np.eye(K * D)
    return H


def numeric_hessian(fun, x: np.ndarray, h: float = 1e-4) -> np.ndarray:

    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            xpp = x.copy(); xpp[i] += h; xpp[j] += h
            xpm = x.copy(); xpm[i] += h; xpm[j] -= h
            xmp = x.copy(); xmp[i] -= h; xmp[j] += h
            xmm = x.copy(); xmm[i] -= h; xmm[j] -= h
            H[i, j] = (fun(xpp) - fun(xpm) - fun(xmp) + fun(xmm)) / (4.0 * h * h)
            H[j, i] = H[i, j]
    return H
