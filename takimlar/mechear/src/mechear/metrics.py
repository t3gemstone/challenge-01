"""Small metric helpers (NumPy only)."""
from __future__ import annotations

import numpy as np


def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    m = np.zeros((k, k), dtype=np.int64)
    np.add.at(m, (y, p), 1)
    return m


def f1_per_class(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    m = confusion(y, p, k).astype(np.float64)
    tp = np.diag(m)
    denom = m.sum(0) + m.sum(1)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), np.nan)


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Mean F1 over the classes that occur in y."""
    f = f1_per_class(y, p, k)
    present = np.bincount(y, minlength=k) > 0
    return float(np.nanmean(f[present]))
