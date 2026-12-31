"""Arızalı + normal örneklerle eğitilmiş gözetimli başlık: YAMNet embedding'i üzerinde lojistik regresyon.
Skor = (karar değeri - normal ortalama) / (normal p99 - normal ortalama); 1.0 üstü = arıza. Birleşik skora max ile katılır."""
from pathlib import Path

import numpy as np


class ArizaBaslik:
    def __init__(self, w, b, mu, p99):
        self.w, self.b, self.mu, self.p99 = np.asarray(w, np.float32).reshape(-1), float(b), float(mu), float(p99)

    def oran(self, emb):
        e = emb.astype(np.float32).mean(0, keepdims=True)
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        s = float((e @ self.w).item() + self.b)
        return (s - self.mu) / (self.p99 - self.mu + 1e-9)

    def kaydet(self, klasor):
        klasor = Path(klasor); klasor.mkdir(parents=True, exist_ok=True)
        np.savez(klasor / "ariza.npz", w=self.w, b=self.b, mu=self.mu, p99=self.p99)

    @classmethod
    def yukle(cls, klasor):
        z = np.load(Path(klasor) / "ariza.npz")
        return cls(z["w"], float(z["b"]), float(z["mu"]), float(z["p99"]))
