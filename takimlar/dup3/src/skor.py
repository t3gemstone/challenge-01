"""Klip skoru = yama hatalarının ortalaması; metrikler (AUC, F1...) numpy/scipy ile."""
import numpy as np
from scipy.stats import rankdata

from ozellik import log_mel, yamalar


def klip_skoru(cikarim, x):
    return float(cikarim.yama_hatalari(yamalar(log_mel(x))).mean())


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def siniflandirma(y, s, esik):
    y = np.asarray(y)
    p = (np.asarray(s) > esik).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    pre = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
    return {"F1": f1, "precision": pre, "recall": rec, "accuracy": (tp + tn) / max(len(y), 1)}
