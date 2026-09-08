
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "digits"
DOMAINS = ["mnist", "usps", "svhn"]
IMG_SIZE = 32
N_CLASSES = 10


def _load_raw(domain: str, split: str) -> tuple:

    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}, must be one of {DOMAINS}")
    npz_path = DATA_DIR / f"{domain}_{split}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"{npz_path} not found -- run "
                                f"code_v2/notebooks/08_digits_data.ipynb first")
    npz = np.load(npz_path)
    return npz["X"], npz["y"]


def _preprocess_pipeline(domain: str) -> transforms.Compose:
    ops = []
    if domain == "svhn":
        ops.append(transforms.Grayscale(num_output_channels=1))
    ops.append(transforms.Resize((IMG_SIZE, IMG_SIZE)))
    ops.append(transforms.ToTensor())  # -> float32 in [0, 1], shape (1, IMG_SIZE, IMG_SIZE)
    return transforms.Compose(ops)


def _to_tensor_unnormalized(X_raw: np.ndarray, domain: str) -> torch.Tensor:

    pipeline = _preprocess_pipeline(domain)
    mode = "RGB" if domain == "svhn" else "L"
    out = torch.empty(len(X_raw), 1, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    for i, img in enumerate(X_raw):
        pil_img = Image.fromarray(img, mode=mode)
        out[i] = pipeline(pil_img)
    return out


def compute_source_stats(source_domain: str) -> tuple:

    X_raw, _ = _load_raw(source_domain, "train")
    X_tensor = _to_tensor_unnormalized(X_raw, source_domain)
    return X_tensor.mean().item(), X_tensor.std().item()


def load_domain(domain: str, split: str, mean: float, std: float) -> tuple:

    X_raw, y_raw = _load_raw(domain, split)
    X_tensor = _to_tensor_unnormalized(X_raw, domain)
    X_tensor = (X_tensor - mean) / std
    return X_tensor, torch.tensor(y_raw, dtype=torch.long)


if __name__ == "__main__":
    print("Image counts per domain/split (code_v2/data/digits/*.npz):")
    print("-" * 60)
    for domain in DOMAINS:
        for split in ["train", "test"]:
            X_raw, y_raw = _load_raw(domain, split)
            print(f"  {domain:6s} {split:5s}: {X_raw.shape[0]:6d} images, "
                  f"native shape {X_raw.shape[1:]}, "
                  f"labels {sorted(set(y_raw.tolist()))}")
