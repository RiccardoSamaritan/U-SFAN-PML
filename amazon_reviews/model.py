"""Reuses `MLPClassifier` from `code_v2/src/bayesian_model.py` (the only
one of the project's two copies -- `src/bayesian.py` doesn't expose it --
verified before choosing) for the sentiment source model. No new class:
same `.features(x)`/`.h`/`.g` interface already used by the whole
Bayesian pipeline (including last-layer Laplace)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from code_v2.src.bayesian_model import MLPClassifier  # noqa: E402

IN_DIM = 5000       # dimension of the TF-IDF vectors (data_utils.fit_tfidf, max_features=5000)
HIDDEN = 128
FEATURE_DIM = 64    # K*Dp = 2*(64+1) = 130: tiny Hessian, no scaling issues
N_CLASSES = 2


def build_model() -> MLPClassifier:
    return MLPClassifier(in_dim=IN_DIM, n_classes=N_CLASSES, hidden=HIDDEN, feature_dim=FEATURE_DIM)
